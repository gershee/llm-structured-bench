"""Native Ollama `/api/chat` NDJSON streaming client."""

from __future__ import annotations

import json
import time
from typing import Any, Self

import httpx

from llm_bench.backends.base import (
    DEFAULT_OLLAMA_BASE_URL,
    AttemptMetrics,
    compute_decode_tps,
    make_http_client,
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class OllamaNativeClient:
    """Streaming client for native Ollama `POST /api/chat` NDJSON responses."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._owns_client = client is None
        self._client = client or make_http_client(self.base_url, timeout_seconds=timeout_seconds)

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def stream_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "structured_output",
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = 42,
        include_stream_usage: bool = True,
        attempt: int = 1,
    ) -> AttemptMetrics:
        """Execute a native Ollama streaming chat request and extract server timing metrics."""
        del schema_name, include_stream_usage  # Accepted for LLMClient protocol compatibility.

        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        if seed is not None:
            options["seed"] = seed

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": options,
        }
        if json_schema is not None:
            payload["format"] = json_schema

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/api/chat"
        return self._execute_stream(url=url, headers=headers, payload=payload, attempt=attempt)

    def _execute_stream(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        attempt: int,
    ) -> AttemptMetrics:
        t_start = time.perf_counter()
        t_first_token: float | None = None
        chunks: list[str] = []
        content_chunk_count = 0

        prompt_eval_count: int | None = None
        prompt_eval_duration: int | float | None = None
        eval_count: int | None = None
        eval_duration: int | float | None = None
        load_duration: int | float | None = None
        finish_reason: str | None = None
        http_status: int | None = None

        try:
            with self._client.stream("POST", url, headers=headers, json=payload) as response:
                http_status = response.status_code
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", errors="replace")[:500]
                    t_end = time.perf_counter()
                    return AttemptMetrics(
                        attempt=attempt,
                        ttft_ms=None,
                        total_latency_ms=(t_end - t_start) * 1000.0,
                        decode_seconds=0.0,
                        prompt_tokens=None,
                        completion_tokens=0,
                        token_count_source="none",
                        decode_tps=None,
                        raw_output="",
                        http_status=http_status,
                        transport_error=f"HTTP {http_status}: {body}",
                    )

                for raw_line in response.iter_lines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if not isinstance(event, dict):
                        continue

                    msg = event.get("message")
                    if isinstance(msg, dict):
                        content = msg.get("content")
                        if isinstance(content, str) and len(content) > 0:
                            if t_first_token is None:
                                t_first_token = time.perf_counter()
                            chunks.append(content)
                            content_chunk_count += 1

                    if event.get("done") is True:
                        done_reason = event.get("done_reason")
                        if isinstance(done_reason, str) and done_reason:
                            finish_reason = done_reason
                        p_cnt = event.get("prompt_eval_count")
                        if _is_strict_int(p_cnt):
                            prompt_eval_count = p_cnt
                        p_dur = event.get("prompt_eval_duration")
                        if _is_strict_num(p_dur):
                            prompt_eval_duration = p_dur
                        e_cnt = event.get("eval_count")
                        if _is_strict_int(e_cnt):
                            eval_count = e_cnt
                        e_dur = event.get("eval_duration")
                        if _is_strict_num(e_dur):
                            eval_duration = e_dur
                        l_dur = event.get("load_duration")
                        if _is_strict_num(l_dur):
                            load_duration = l_dur
                        break

        except httpx.HTTPError as exc:
            t_end = time.perf_counter()
            return AttemptMetrics(
                attempt=attempt,
                ttft_ms=(t_first_token - t_start) * 1000.0 if t_first_token is not None else None,
                total_latency_ms=(t_end - t_start) * 1000.0,
                decode_seconds=(t_end - t_first_token) if t_first_token is not None else 0.0,
                prompt_tokens=prompt_eval_count,
                completion_tokens=content_chunk_count,
                token_count_source="chunk_count" if content_chunk_count > 0 else "none",
                decode_tps=None,
                raw_output="".join(chunks),
                http_status=http_status,
                transport_error=f"{type(exc).__name__}: {exc}",
                finish_reason=finish_reason,
            )

        t_end = time.perf_counter()
        total_latency_ms = (t_end - t_start) * 1000.0
        ttft_ms = (t_first_token - t_start) * 1000.0 if t_first_token is not None else None
        decode_seconds = (t_end - t_first_token) if t_first_token is not None else 0.0

        if eval_count is not None and eval_count > 0:
            completion_tokens = eval_count
            token_count_source = "server"
        elif content_chunk_count > 0:
            completion_tokens = content_chunk_count
            token_count_source = "chunk_count"
        else:
            completion_tokens = 0
            token_count_source = "none"

        decode_tps = compute_decode_tps(completion_tokens, decode_seconds, total_latency_ms)

        server_decode_tps: float | None = None
        if (
            eval_count is not None
            and eval_count > 0
            and eval_duration is not None
            and eval_duration > 0
        ):
            server_decode_tps = eval_count / (eval_duration / 1e9)

        server_prompt_tps: float | None = None
        if (
            prompt_eval_count is not None
            and prompt_eval_count > 0
            and prompt_eval_duration is not None
            and prompt_eval_duration > 0
        ):
            server_prompt_tps = prompt_eval_count / (prompt_eval_duration / 1e9)

        server_load_ms = (load_duration / 1e6) if load_duration is not None else None

        return AttemptMetrics(
            attempt=attempt,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            decode_seconds=decode_seconds,
            prompt_tokens=prompt_eval_count,
            completion_tokens=completion_tokens,
            token_count_source=token_count_source,
            decode_tps=decode_tps,
            raw_output="".join(chunks),
            http_status=http_status,
            transport_error=None,
            server_decode_tps=server_decode_tps,
            server_prompt_tps=server_prompt_tps,
            server_load_ms=server_load_ms,
            finish_reason=finish_reason,
        )
