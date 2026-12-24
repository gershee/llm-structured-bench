"""Task-generic structured-output benchmark runner supporting OpenAI and Ollama backends."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx

from llm_bench.backends import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENAI_BASE_URL,
    AttemptMetrics,
    LLMClient,
    OllamaNativeClient,
    OpenAICompatibleClient,
    compute_decode_tps,
    create_client,
    default_base_url_for_backend,
)
from llm_bench.tasks import (
    DEFAULT_TASK,
    ExtractionScore,
    Task,
    TaskExample,
    get_task,
    lenient_extract_json,
)

DEFAULT_BASE_URL = DEFAULT_OPENAI_BASE_URL


class DecodingMode(StrEnum):
    """Structured-output decoding and reliability strategy.

    - ``prompt_only``: Unconstrained single attempt.
    - ``json_schema``: Constrained decoding with the task JSON Schema, single attempt.
    - ``schema_retry`` ("validate+retry"): Unconstrained first attempt, validate, and send up
      to ``max_retries`` unconstrained repair turns on validation failure.
    """

    PROMPT_ONLY = "prompt_only"
    JSON_SCHEMA = "json_schema"
    SCHEMA_RETRY = "schema_retry"


MODE_DESCRIPTIONS: dict[DecodingMode, str] = {
    DecodingMode.PROMPT_ONLY: "prompt-only (unconstrained, single attempt)",
    DecodingMode.JSON_SCHEMA: "json_schema (constrained decoding, single attempt)",
    DecodingMode.SCHEMA_RETRY: "validate+retry (unconstrained + repair loop)",
}


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    task: str = DEFAULT_TASK
    backend: str = "openai"
    base_url: str | None = None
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
    max_retries: int = 1
    sleep_between: float = 0.0
    resume: bool = False

    def __post_init__(self) -> None:
        if self.base_url is None:
            object.__setattr__(self, "base_url", default_base_url_for_backend(self.backend))
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.sleep_between < 0:
            raise ValueError(f"sleep_between must be >= 0, got {self.sleep_between}")

    def resolved_base_url(self) -> str:
        """Return the effective non-empty base URL for the configured backend."""
        return self.base_url or default_base_url_for_backend(self.backend)


@dataclass(frozen=True)
class RequestResult:
    """Complete per-example benchmark result across 1 or more attempts."""

    task: str
    backend: str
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
    server_decode_tps: float | None
    finish_reason: str | None
    retried: bool
    recovered: bool
    attempt_count: int
    initial_schema_valid: bool
    schema_valid: bool
    lenient_schema_valid: bool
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


def build_initial_messages(task: Task, example: TaskExample) -> list[dict[str, str]]:
    """Build the initial system + user messages for a task example."""
    return [
        {"role": "system", "content": task.system_prompt},
        {"role": "user", "content": task.user_prompt(example)},
    ]


def build_repair_messages(
    prior_messages: list[dict[str, str]],
    failed_output: str,
    error_messages: list[str],
) -> list[dict[str, str]]:
    """Build validation repair messages for validate+retry (`schema_retry`) mode."""
    error_block = "\n".join(f"- {msg}" for msg in error_messages)
    return [
        *prior_messages,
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


def _merge_token_sources(attempts: list[AttemptMetrics]) -> str:
    sources = {a.token_count_source for a in attempts if a.token_count_source != "none"}
    if not sources:
        return "none"
    if len(sources) == 1:
        return next(iter(sources))
    return "mixed"


def _transport_error_score(task: Task, transport_error: str) -> ExtractionScore:
    return ExtractionScore(
        schema_valid=False,
        error_type="transport_error",
        error_messages=[transport_error],
        field_accuracy=0.0,
        list_f1=0.0,
        exact_record_match=False,
        per_field_scores=dict.fromkeys(task.field_names, 0.0),
        parsed_output=None,
    )


def _check_lenient_valid(
    task: Task,
    final_attempt: AttemptMetrics,
    final_score: ExtractionScore,
) -> bool:
    if final_attempt.transport_error is not None:
        return False
    if final_score.schema_valid:
        return True
    extracted = lenient_extract_json(final_attempt.raw_output)
    if extracted is None:
        return False
    return task.validate(extracted).schema_valid


def evaluate_example(
    client: LLMClient,
    example: TaskExample,
    *,
    task: Task,
    model: str,
    mode: DecodingMode,
    backend: str = "openai",
    temperature: float = 0.0,
    max_tokens: int = 512,
    seed: int | None = 42,
    include_stream_usage: bool = True,
    max_retries: int = 1,
) -> RequestResult:
    """Evaluate one task example in a single decoding mode."""
    constrain_schema = task.json_schema if mode is DecodingMode.JSON_SCHEMA else None
    conversation = build_initial_messages(task, example)

    attempt1 = client.stream_chat_completion(
        model=model,
        messages=conversation,
        json_schema=constrain_schema,
        schema_name=task.name,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        include_stream_usage=include_stream_usage,
        attempt=1,
    )
    attempts: list[AttemptMetrics] = [attempt1]

    if attempt1.transport_error is not None:
        score1 = _transport_error_score(task, attempt1.transport_error)
    else:
        score1 = task.score(attempt1.raw_output, example.expected)

    final_score = score1
    retried = False
    recovered = False

    if (
        mode is DecodingMode.SCHEMA_RETRY
        and not score1.schema_valid
        and attempt1.transport_error is None
        and max_retries > 0
    ):
        last_output = attempt1.raw_output
        last_errors = score1.error_messages
        for retry_idx in range(1, max_retries + 1):
            retried = True
            conversation = build_repair_messages(
                prior_messages=conversation,
                failed_output=last_output,
                error_messages=last_errors,
            )
            repair_attempt = client.stream_chat_completion(
                model=model,
                messages=conversation,
                json_schema=None,
                schema_name=task.name,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                include_stream_usage=include_stream_usage,
                attempt=retry_idx + 1,
            )
            attempts.append(repair_attempt)
            if repair_attempt.transport_error is not None:
                final_score = _transport_error_score(task, repair_attempt.transport_error)
                break
            final_score = task.score(repair_attempt.raw_output, example.expected)
            if final_score.schema_valid:
                recovered = True
                break
            last_output = repair_attempt.raw_output
            last_errors = final_score.error_messages

    final_attempt = attempts[-1]
    lenient_valid = _check_lenient_valid(task, final_attempt, final_score)

    total_latency_ms = sum(a.total_latency_ms for a in attempts)
    total_decode_seconds = sum(a.decode_seconds for a in attempts)
    total_completion_tokens = sum(a.completion_tokens for a in attempts)
    prompt_vals = [a.prompt_tokens for a in attempts if a.prompt_tokens is not None]
    total_prompt_tokens = sum(prompt_vals) if len(prompt_vals) == len(attempts) else None

    server_tps_vals = [a.server_decode_tps for a in attempts if a.server_decode_tps is not None]
    server_decode_tps = sum(server_tps_vals) / len(server_tps_vals) if server_tps_vals else None

    return RequestResult(
        task=task.name,
        backend=backend,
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
        decode_tps=compute_decode_tps(
            total_completion_tokens,
            total_decode_seconds,
            total_latency_ms,
        ),
        server_decode_tps=server_decode_tps,
        finish_reason=final_attempt.finish_reason,
        retried=retried,
        recovered=recovered,
        attempt_count=len(attempts),
        initial_schema_valid=score1.schema_valid,
        schema_valid=final_score.schema_valid,
        lenient_schema_valid=lenient_valid,
        error_type=final_score.error_type,
        error_messages=final_score.error_messages,
        field_accuracy=final_score.field_accuracy,
        list_f1=final_score.list_f1,
        exact_record_match=final_score.exact_record_match,
        per_field_scores=final_score.per_field_scores,
        raw_output=final_attempt.raw_output,
        attempts=[asdict(a) for a in attempts],
    )


def _prepare_resume_jsonl(jsonl_path: Path) -> set[tuple[str, str, str]]:
    """Return completed keys and rewrite the JSONL without transport errors or torn lines."""
    if not jsonl_path.exists():
        return set()
    raw_text = jsonl_path.read_text(encoding="utf-8")
    completed: set[tuple[str, str, str]] = set()
    kept_lines: list[str] = []
    if not raw_text:
        return completed
    needs_rewrite = not raw_text.endswith("\n")

    # Not splitlines(): model output is stored unescaped and may contain U+2028 or U+0085.
    for line in raw_text.removesuffix("\n").split("\n"):
        stripped = line.strip()
        if not stripped:
            needs_rewrite = True
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError:
            needs_rewrite = True
            continue
        if not isinstance(row, dict) or not ({"model", "mode", "example_id"} <= row.keys()):
            needs_rewrite = True
            continue
        if row.get("error_type") == "transport_error":
            needs_rewrite = True
            continue
        kept_lines.append(stripped)
        completed.add((str(row["model"]), str(row["mode"]), str(row["example_id"])))

    if needs_rewrite:
        fd, tmp_name = tempfile.mkstemp(
            dir=jsonl_path.parent,
            prefix=f".{jsonl_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                for line in kept_lines:
                    handle.write(line + "\n")
            os.replace(tmp_path, jsonl_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    return completed


def run_benchmark(
    config: BenchmarkConfig,
    *,
    task: Task | None = None,
    examples: Sequence[TaskExample] | None = None,
    jsonl_path: Path | None = None,
    resume: bool | None = None,
    progress_callback: Callable[[int, int, RequestResult], None] | None = None,
    http_client: httpx.Client | None = None,
) -> list[RequestResult]:
    """Run the benchmark matrix across configured models, modes, and task examples."""
    active_task = task if task is not None else get_task(config.task)
    pool = examples if examples is not None else active_task.examples
    selected = list(pool[: config.limit]) if config.limit is not None else list(pool)
    do_resume = config.resume if resume is None else resume

    completed_keys: set[tuple[str, str, str]] = set()
    if jsonl_path is not None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        if do_resume and jsonl_path.exists():
            completed_keys = _prepare_resume_jsonl(jsonl_path)
        else:
            jsonl_path.write_text("", encoding="utf-8")

    total_runs = len(config.models) * len(config.modes) * len(selected)
    results: list[RequestResult] = []
    executed = 0

    with create_client(
        backend=config.backend,
        base_url=config.resolved_base_url(),
        api_key=config.api_key,
        timeout_seconds=config.timeout_seconds,
        http_client=http_client,
    ) as client:
        step = 0
        for model in config.models:
            has_pending = any(
                (model, mode.value, ex.example_id) not in completed_keys
                for mode in config.modes
                for ex in selected
            )
            if config.warmup and has_pending:
                client.stream_chat_completion(
                    model=model,
                    messages=[
                        {"role": "system", "content": active_task.system_prompt},
                        {"role": "user", "content": "Reply OK."},
                    ],
                    json_schema=None,
                    schema_name=active_task.name,
                    temperature=0.0,
                    max_tokens=4,
                    seed=config.seed,
                    include_stream_usage=False,
                    attempt=0,
                )
            for mode in config.modes:
                for example in selected:
                    step += 1
                    key = (model, mode.value, example.example_id)
                    if key in completed_keys:
                        continue
                    if executed > 0 and config.sleep_between > 0:
                        time.sleep(config.sleep_between)
                    result = evaluate_example(
                        client,
                        example,
                        task=active_task,
                        model=model,
                        mode=mode,
                        backend=config.backend,
                        temperature=config.temperature,
                        max_tokens=config.max_tokens,
                        seed=config.seed,
                        include_stream_usage=config.include_stream_usage,
                        max_retries=config.max_retries,
                    )
                    executed += 1
                    results.append(result)
                    if jsonl_path is not None:
                        with jsonl_path.open("a", encoding="utf-8") as handle:
                            line = json.dumps(
                                result.to_json_dict(),
                                sort_keys=True,
                                ensure_ascii=False,
                            )
                            handle.write(line + "\n")
                    if progress_callback is not None:
                        progress_callback(step, total_runs, result)

    return results


__all__ = [
    "AttemptMetrics",
    "BenchmarkConfig",
    "DEFAULT_BASE_URL",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OPENAI_BASE_URL",
    "DecodingMode",
    "LLMClient",
    "MODE_DESCRIPTIONS",
    "OllamaNativeClient",
    "OpenAICompatibleClient",
    "RequestResult",
    "build_initial_messages",
    "build_repair_messages",
    "evaluate_example",
    "run_benchmark",
]
