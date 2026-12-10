"""OpenAI-compatible SSE streaming client (vLLM, llama.cpp server, Ollama /v1, etc.)."""

from __future__ import annotations

import json
import time
from typing import Any, Self

import httpx

from llm_bench.backends.base import (
    DEFAULT_OPENAI_BASE_URL,
    AttemptMetrics,
    compute_decode_tps,
    make_http_client,
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _build_response_format(schema_name: str, json_schema: dict[str, Any]) -> dict[str, Any]:
    """Build an OpenAI-compatible strict json_schema response_format payload."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name,
            "strict": True,
            "schema": json_schema,
        },
    }


class OpenAICompatibleClient:
    """Minimal httpx SSE streaming client for OpenAI-compatible chat completions."""

    def __init__(
        self,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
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
        """Execute a streaming chat completion call and measure TTFT, latency, and throughput."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if seed is not None:
            payload["seed"] = seed
        if include_stream_usage:
            payload["stream_options"] = {"include_usage": True}
        if json_schema is not None:
            payload["response_format"] = _build_response_format(schema_name, json_schema)

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        metrics = self._execute_stream(url=url, headers=headers, payload=payload, attempt=attempt)

        # Graceful fallback if a server rejects stream_options with HTTP 400/422.
        if (
            include_stream_usage
            and metrics.http_status in (400, 422)
            and metrics.transport_error is not None
            and "stream_options" in metrics.transport_error.lower()
        ):
            fallback_payload = dict(payload)
            fallback_payload.pop("stream_options", None)
            return self._execute_stream(
                url=url,
                headers=headers,
                payload=fallback_payload,
                attempt=attempt,
            )

        return metrics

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
        usage_prompt_tokens: int | None = None
        usage_completion_tokens: int | None = None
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
                        finish_reason=None,
                    )

                for raw_line in response.iter_lines():
                    line = raw_line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if not isinstance(event, dict):
                        continue

                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        p_tok = usage.get("prompt_tokens")
                        c_tok = usage.get("completion_tokens")
                        if _is_strict_int(p_tok):
                            usage_prompt_tokens = p_tok
                        if _is_strict_int(c_tok):
                            usage_completion_tokens = c_tok

                    choices = event.get("choices")
                    if isinstance(choices, list) and choices:
                        first_choice = choices[0]
                        if isinstance(first_choice, dict):
                            fr = first_choice.get("finish_reason")
                            if isinstance(fr, str) and fr:
                                finish_reason = fr
                            delta = first_choice.get("delta")
                            if isinstance(delta, dict):
                                content = delta.get("content")
                                if isinstance(content, str) and len(content) > 0:
                                    if t_first_token is None:
                                        t_first_token = time.perf_counter()
                                    chunks.append(content)
                                    content_chunk_count += 1

        except httpx.HTTPError as exc:
            t_end = time.perf_counter()
            return AttemptMetrics(
                attempt=attempt,
                ttft_ms=(t_first_token - t_start) * 1000.0 if t_first_token is not None else None,
                total_latency_ms=(t_end - t_start) * 1000.0,
                decode_seconds=(t_end - t_first_token) if t_first_token is not None else 0.0,
                prompt_tokens=usage_prompt_tokens,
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

        if usage_completion_tokens is not None and usage_completion_tokens > 0:
            completion_tokens = usage_completion_tokens
            token_count_source = "usage"
        elif content_chunk_count > 0:
            completion_tokens = content_chunk_count
            token_count_source = "chunk_count"
        else:
            completion_tokens = 0
            token_count_source = "none"

        decode_tps = compute_decode_tps(completion_tokens, decode_seconds, total_latency_ms)

        return AttemptMetrics(
            attempt=attempt,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            decode_seconds=decode_seconds,
            prompt_tokens=usage_prompt_tokens,
            completion_tokens=completion_tokens,
            token_count_source=token_count_source,
            decode_tps=decode_tps,
            raw_output="".join(chunks),
            http_status=http_status,
            transport_error=None,
            server_decode_tps=None,
            server_prompt_tps=None,
            server_load_ms=None,
            finish_reason=finish_reason,
        )
