"""OpenAI-compatible SSE streaming client and structured-output benchmark runner."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from llm_bench.dataset import BENCHMARK_DATASET, DatasetExample
from llm_bench.schemas import (
    INCIDENT_JSON_SCHEMA,
    SCORED_FIELD_NAMES,
    ExtractionScore,
    score_extraction,
)

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"


class DecodingMode(StrEnum):
    """Structured-output decoding and reliability strategy."""

    PROMPT_ONLY = "prompt_only"
    JSON_SCHEMA = "json_schema"
    SCHEMA_RETRY = "schema_retry"


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    base_url: str = DEFAULT_BASE_URL
    api_key: str | None = None
    models: tuple[str, ...] = ("qwen2.5:0.5b",)
    modes: tuple[DecodingMode, ...] = (
        DecodingMode.PROMPT_ONLY,
        DecodingMode.JSON_SCHEMA,
        DecodingMode.SCHEMA_RETRY,
    )
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int | None = 42
    timeout_seconds: float = 120.0
    limit: int | None = None
    include_stream_usage: bool = True
    warmup: bool = False


@dataclass(frozen=True)
class AttemptMetrics:
    """Raw timing, token, and response metrics for a single LLM streaming call."""

    attempt: int
    ttft_ms: float | None
    total_latency_ms: float
    decode_seconds: float
    prompt_tokens: int | None
    completion_tokens: int
    token_count_source: str
    decode_tps: float | None
    raw_output: str
    http_status: int | None
    transport_error: str | None


@dataclass(frozen=True)
class RequestResult:
    """Complete per-example benchmark result across 1 or 2 attempts."""

    example_id: str
    source_format: str
    model: str
    mode: str
    ttft_ms: float | None
    total_latency_ms: float
    decode_seconds: float
    prompt_tokens: int | None
    completion_tokens: int
    token_count_source: str
    decode_tps: float | None
    retried: bool
    recovered: bool
    attempt_count: int
    initial_schema_valid: bool
    schema_valid: bool
    error_type: str | None
    error_messages: list[str]
    field_accuracy: float
    list_f1: float
    exact_record_match: bool
    per_field_scores: dict[str, float]
    raw_output: str
    attempts: list[dict[str, Any]]

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize this request result into a JSON-compatible dictionary."""
        return asdict(self)


SYSTEM_PROMPT = (
    "Extract the incident report into ONE valid minified single-line JSON object. "
    "No markdown code fences, no extra text, no extra keys.\n"
    "Required JSON shape (all keys required; use null when unknown/missing/ongoing):\n"
    '{"incident_id":string,'
    '"severity":"sev1"|"sev2"|"sev3"|"sev4",'
    '"status":"investigating"|"identified"|"mitigated"|"resolved",'
    '"region":string|null,'
    '"root_cause_category":"deployment"|"config_change"|"dependency_outage"|'
    '"capacity_exhaustion"|"database"|"network"|"security"|null,'
    '"impact":{"affected_services":[string],"customer_impact":bool,'
    '"duration_minutes":int|null,"error_rate_pct":number|null},'
    '"ownership":{"incident_commander":string|null,"escalation_team":string|null},'
    '"ticket_refs":[string]}\n'
    "Rules: convert durations like 1h 30m to integer minutes (90); "
    "error_rate_pct is 0..100 (e.g. 18.4 for 18.4%); "
    "affected_services uses exact lowercase service names; "
    "ticket_refs is [] if none."
)


def build_initial_messages(example: DatasetExample) -> list[dict[str, str]]:
    """Build the initial system + user messages for an extraction example."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Extract the structured incident JSON from the following report:\n\n"
                f"{example.raw_text}"
            ),
        },
    ]


def build_repair_messages(
    initial_messages: list[dict[str, str]],
    failed_output: str,
    error_messages: list[str],
) -> list[dict[str, str]]:
    """Build 1-shot validation repair messages for schema_retry mode."""
    error_block = "\n".join(f"- {msg}" for msg in error_messages)
    return [
        *initial_messages,
        {"role": "assistant", "content": failed_output},
        {
            "role": "user",
            "content": (
                "Your previous output failed JSON/schema validation with these errors:\n"
                f"{error_block}\n\n"
                "Return ONLY a corrected, single valid JSON object conforming strictly "
                "to the schema. No markdown fences or extra text."
            ),
        },
    ]


def _compute_decode_tps(
    completion_tokens: int,
    decode_seconds: float,
    total_latency_ms: float,
) -> float | None:
    """Compute decode throughput (tokens / second) honestly without division-by-zero."""
    if completion_tokens <= 0:
        return None
    if decode_seconds > 1e-6:
        return completion_tokens / decode_seconds
    total_seconds = total_latency_ms / 1000.0
    if total_seconds > 1e-6:
        return completion_tokens / total_seconds
    return None


def _build_response_format() -> dict[str, Any]:
    """Build the OpenAI-compatible strict json_schema response_format payload."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "incident_record",
            "strict": True,
            "schema": INCIDENT_JSON_SCHEMA,
        },
    }


class OpenAICompatibleClient:
    """Minimal httpx SSE streaming client for OpenAI-compatible chat completions."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._owns_client = client is None
        parsed_host = (urlparse(self.base_url).hostname or "").lower()
        is_loopback = parsed_host in {"127.0.0.1", "localhost", "::1"}
        self._client = client or httpx.Client(
            trust_env=not is_loopback,
            timeout=httpx.Timeout(
                connect=15.0,
                read=timeout_seconds,
                write=30.0,
                pool=15.0,
            ),
        )

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAICompatibleClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def stream_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        use_json_schema: bool,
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
        if use_json_schema:
            payload["response_format"] = _build_response_format()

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
                        if isinstance(p_tok, int):
                            usage_prompt_tokens = p_tok
                        if isinstance(c_tok, int):
                            usage_completion_tokens = c_tok

                    choices = event.get("choices")
                    if isinstance(choices, list) and choices:
                        first_choice = choices[0]
                        if isinstance(first_choice, dict):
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

        decode_tps = _compute_decode_tps(completion_tokens, decode_seconds, total_latency_ms)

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
        )


def _merge_token_sources(attempts: list[AttemptMetrics]) -> str:
    sources = {a.token_count_source for a in attempts if a.token_count_source != "none"}
    if not sources:
        return "none"
    if len(sources) == 1:
        return next(iter(sources))
    return "mixed"


def evaluate_example(
    client: OpenAICompatibleClient,
    example: DatasetExample,
    *,
    model: str,
    mode: DecodingMode,
    temperature: float = 0.0,
    max_tokens: int = 512,
    seed: int | None = 42,
    include_stream_usage: bool = True,
) -> RequestResult:
    """Evaluate one dataset example in a single decoding mode."""
    use_json_schema = mode in (DecodingMode.JSON_SCHEMA, DecodingMode.SCHEMA_RETRY)
    initial_messages = build_initial_messages(example)

    attempt1 = client.stream_chat_completion(
        model=model,
        messages=initial_messages,
        use_json_schema=use_json_schema,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        include_stream_usage=include_stream_usage,
        attempt=1,
    )
    attempts: list[AttemptMetrics] = [attempt1]

    if attempt1.transport_error is not None:
        score1 = ExtractionScore(
            schema_valid=False,
            error_type="transport_error",
            error_messages=[attempt1.transport_error],
            field_accuracy=0.0,
            list_f1=0.0,
            exact_record_match=False,
            per_field_scores={name: 0.0 for name in SCORED_FIELD_NAMES},
            parsed_output=None,
        )
    else:
        score1 = score_extraction(attempt1.raw_output, example.expected)

    final_score = score1
    retried = False
    recovered = False

    if (
        mode is DecodingMode.SCHEMA_RETRY
        and not score1.schema_valid
        and attempt1.transport_error is None
    ):
        retried = True
        repair_messages = build_repair_messages(
            initial_messages=initial_messages,
            failed_output=attempt1.raw_output,
            error_messages=score1.error_messages,
        )
        attempt2 = client.stream_chat_completion(
            model=model,
            messages=repair_messages,
            use_json_schema=True,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            include_stream_usage=include_stream_usage,
            attempt=2,
        )
        attempts.append(attempt2)
        if attempt2.transport_error is not None:
            final_score = ExtractionScore(
                schema_valid=False,
                error_type="transport_error",
                error_messages=[attempt2.transport_error],
                field_accuracy=0.0,
                list_f1=0.0,
                exact_record_match=False,
                per_field_scores={name: 0.0 for name in SCORED_FIELD_NAMES},
                parsed_output=None,
            )
        else:
            final_score = score_extraction(attempt2.raw_output, example.expected)
            recovered = final_score.schema_valid

    total_latency_ms = sum(a.total_latency_ms for a in attempts)
    total_decode_seconds = sum(a.decode_seconds for a in attempts)
    total_completion_tokens = sum(a.completion_tokens for a in attempts)
    prompt_vals = [a.prompt_tokens for a in attempts if a.prompt_tokens is not None]
    total_prompt_tokens = sum(prompt_vals) if len(prompt_vals) == len(attempts) else None

    return RequestResult(
        example_id=example.example_id,
        source_format=example.source_format,
        model=model,
        mode=mode.value,
        ttft_ms=attempt1.ttft_ms,
        total_latency_ms=total_latency_ms,
        decode_seconds=total_decode_seconds,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        token_count_source=_merge_token_sources(attempts),
        decode_tps=_compute_decode_tps(
            total_completion_tokens,
            total_decode_seconds,
            total_latency_ms,
        ),
        retried=retried,
        recovered=recovered,
        attempt_count=len(attempts),
        initial_schema_valid=score1.schema_valid,
        schema_valid=final_score.schema_valid,
        error_type=final_score.error_type,
        error_messages=final_score.error_messages,
        field_accuracy=final_score.field_accuracy,
        list_f1=final_score.list_f1,
        exact_record_match=final_score.exact_record_match,
        per_field_scores=final_score.per_field_scores,
        raw_output=attempts[-1].raw_output,
        attempts=[asdict(a) for a in attempts],
    )


def run_benchmark(
    config: BenchmarkConfig,
    *,
    dataset: Sequence[DatasetExample] = BENCHMARK_DATASET,
    jsonl_path: Path | None = None,
    progress_callback: Callable[[int, int, RequestResult], None] | None = None,
    http_client: httpx.Client | None = None,
) -> list[RequestResult]:
    """Run the benchmark matrix across configured models, modes, and examples."""
    selected = list(dataset[: config.limit]) if config.limit is not None else list(dataset)
    total_runs = len(config.models) * len(config.modes) * len(selected)
    results: list[RequestResult] = []

    if jsonl_path is not None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_path.write_text("", encoding="utf-8")

    with OpenAICompatibleClient(
        base_url=config.base_url,
        api_key=config.api_key,
        timeout_seconds=config.timeout_seconds,
        client=http_client,
    ) as client:
        step = 0
        for model in config.models:
            if config.warmup:
                client.stream_chat_completion(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": "Reply OK."},
                    ],
                    use_json_schema=False,
                    temperature=0.0,
                    max_tokens=4,
                    seed=config.seed,
                    include_stream_usage=False,
                    attempt=0,
                )
            for mode in config.modes:
                for example in selected:
                    step += 1
                    result = evaluate_example(
                        client,
                        example,
                        model=model,
                        mode=mode,
                        temperature=config.temperature,
                        max_tokens=config.max_tokens,
                        seed=config.seed,
                        include_stream_usage=config.include_stream_usage,
                    )
                    results.append(result)
                    if jsonl_path is not None:
                        with jsonl_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(result.to_json_dict(), sort_keys=True) + "\n")
                    if progress_callback is not None:
                        progress_callback(step, total_runs, result)

    return results
