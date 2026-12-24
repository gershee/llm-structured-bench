"""Offline tests for OpenAI SSE, Ollama NDJSON, validate+retry mode, and resume."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_bench.backends import OllamaNativeClient, OpenAICompatibleClient, collect_backend_info
from llm_bench.report import load_jsonl
from llm_bench.runner import (
    BenchmarkConfig,
    DecodingMode,
    _prepare_resume_jsonl,
    evaluate_example,
    run_benchmark,
)
from llm_bench.tasks import get_task
from tests.mock_sse_server import MockOpenAIServer, MockSSEResponse


def test_streaming_ttft_ignores_empty_deltas_and_uses_usage_tokens() -> None:
    task = get_task("incident_synthetic")
    example = task.examples[0]
    gold_json = json.dumps(example.expected)
    mid = len(gold_json) // 2

    def handler(_body: dict[str, Any], _idx: int) -> MockSSEResponse:
        return MockSSEResponse(
            chunks=[gold_json[:mid], gold_json[mid:]],
            leading_empty_deltas=2,
            pre_first_chunk_delay_s=0.06,
            inter_chunk_delay_s=0.04,
            usage={"prompt_tokens": 180, "completion_tokens": 40},
            finish_reason="stop",
        )

    with (
        MockOpenAIServer(handler) as server,
        OpenAICompatibleClient(base_url=server.base_url) as client,
    ):
        result = evaluate_example(
            client,
            example,
            task=task,
            model="mock-7b",
            mode=DecodingMode.JSON_SCHEMA,
            backend="openai",
        )

    assert result.schema_valid is True
    assert result.lenient_schema_valid is True
    assert result.finish_reason == "stop"
    assert result.task == "incident_synthetic"
    assert result.backend == "openai"
    assert result.server_decode_tps is None
    assert result.field_accuracy == pytest.approx(1.0)
    assert result.ttft_ms is not None
    assert result.ttft_ms >= 50.0
    assert result.total_latency_ms >= result.ttft_ms + 30.0
    assert result.prompt_tokens == 180
    assert result.completion_tokens == 40
    assert result.token_count_source == "usage"
    assert result.decode_tps is not None
    assert result.decode_tps > 0.0
    assert "response_format" in server.requests[0].body
    assert server.requests[0].body["response_format"]["type"] == "json_schema"
    assert server.requests[0].body["response_format"]["json_schema"]["name"] == task.name


def test_chunk_count_fallback_when_usage_absent() -> None:
    task = get_task("incident_synthetic")
    example = task.examples[1]
    gold_json = json.dumps(example.expected)
    pieces = [gold_json[i : i + 25] for i in range(0, len(gold_json), 25)]

    def handler(_body: dict[str, Any], _idx: int) -> MockSSEResponse:
        return MockSSEResponse(
            chunks=pieces,
            inter_chunk_delay_s=0.002,
            usage=None,
        )

    with (
        MockOpenAIServer(handler) as server,
        OpenAICompatibleClient(base_url=server.base_url) as client,
    ):
        result = evaluate_example(
            client,
            example,
            task=task,
            model="mock-no-usage",
            mode=DecodingMode.PROMPT_ONLY,
            backend="openai",
        )

    assert result.schema_valid is True
    assert result.token_count_source == "chunk_count"
    assert result.completion_tokens == len(pieces)
    assert result.prompt_tokens is None
    assert result.decode_tps is not None and result.decode_tps > 0.0
    assert "response_format" not in server.requests[0].body


def test_schema_retry_is_unconstrained_and_respects_max_retries() -> None:
    task = get_task("e2e_restaurant")
    example = task.examples[0]
    valid_json = json.dumps(example.expected, ensure_ascii=False)
    broken = dict(example.expected)
    broken["area"] = "suburbs"  # invalid enum
    broken_json = json.dumps(broken, ensure_ascii=False)

    # Attempt 1 fails (bad enum), attempt 2 fails (still fenced), attempt 3 succeeds.
    responses = [
        MockSSEResponse(
            chunks=[broken_json],
            usage={"prompt_tokens": 100, "completion_tokens": 20},
            finish_reason="stop",
        ),
        MockSSEResponse(
            chunks=[f"```json\n{valid_json}\n```"],
            usage={"prompt_tokens": 150, "completion_tokens": 25},
            finish_reason="stop",
        ),
        MockSSEResponse(
            chunks=[valid_json],
            usage={"prompt_tokens": 200, "completion_tokens": 22},
            finish_reason="stop",
        ),
    ]

    def handler(_body: dict[str, Any], idx: int) -> MockSSEResponse:
        return responses[min(idx, len(responses) - 1)]

    with (
        MockOpenAIServer(handler) as server,
        OpenAICompatibleClient(base_url=server.base_url) as client,
    ):
        # With max_retries=1, stops after attempt 2 (fenced -> strict invalid, lenient valid).
        res1 = evaluate_example(
            client,
            example,
            task=task,
            model="mock",
            mode=DecodingMode.SCHEMA_RETRY,
            max_retries=1,
        )
        assert res1.initial_schema_valid is False
        assert res1.retried is True
        assert res1.recovered is False
        assert res1.schema_valid is False
        assert res1.lenient_schema_valid is True
        assert res1.attempt_count == 2

        # All attempts in schema_retry MUST be unconstrained (no response_format).
        for req in server.requests:
            assert "response_format" not in req.body
        # Repair turn must include the validation error about `area`.
        assert len(server.requests[1].body["messages"]) == 4
        assert "area" in server.requests[1].body["messages"][-1]["content"]

    with (
        MockOpenAIServer(handler) as server2,
        OpenAICompatibleClient(base_url=server2.base_url) as client2,
    ):
        # With max_retries=2, attempt 3 recovers!
        res2 = evaluate_example(
            client2,
            example,
            task=task,
            model="mock",
            mode=DecodingMode.SCHEMA_RETRY,
            max_retries=2,
        )
        assert res2.initial_schema_valid is False
        assert res2.retried is True
        assert res2.recovered is True
        assert res2.schema_valid is True
        assert res2.attempt_count == 3
        assert res2.completion_tokens == 67
        assert res2.prompt_tokens == 450
        for req in server2.requests:
            assert "response_format" not in req.body


def test_schema_retry_stream_options_fallback() -> None:
    task = get_task("incident_synthetic")
    example = task.examples[3]

    def handler(body: dict[str, Any], _idx: int) -> MockSSEResponse:
        if "stream_options" in body:
            return MockSSEResponse(
                chunks=[],
                status_code=400,
                error_body='{"error":"unknown field stream_options"}',
            )
        return MockSSEResponse(chunks=["{not valid json"])

    with (
        MockOpenAIServer(handler) as server,
        OpenAICompatibleClient(base_url=server.base_url) as client,
    ):
        res = evaluate_example(
            client,
            example,
            task=task,
            model="mock",
            mode=DecodingMode.SCHEMA_RETRY,
            max_retries=1,
        )

    assert res.retried is True
    assert res.recovered is False
    assert res.schema_valid is False
    assert res.lenient_schema_valid is False
    assert res.attempt_count == 2
    assert res.error_type == "json_decode_error"
    assert len(server.requests) == 4


def test_ollama_backend_timing_tokens_format_and_metadata() -> None:
    task = get_task("e2e_restaurant")
    example = task.examples[0]
    gold_json = json.dumps(example.expected, ensure_ascii=False)
    mid = len(gold_json) // 2

    def handler(_body: dict[str, Any], _idx: int) -> MockSSEResponse:
        return MockSSEResponse(
            chunks=[gold_json[:mid], gold_json[mid:]],
            leading_empty_deltas=1,
            pre_first_chunk_delay_s=0.03,
            inter_chunk_delay_s=0.02,
            prompt_eval_count=120,
            prompt_eval_duration_ns=60_000_000,  # 2000 tok/s
            eval_count=40,
            eval_duration_ns=500_000_000,  # 80 tok/s
            load_duration_ns=15_000_000,  # 15 ms
            finish_reason="stop",
        )

    ollama_meta = {
        "qwen2.5:0.5b": {
            "family": "qwen2",
            "parameter_size": "494.03M",
            "quantization_level": "Q4_K_M",
            "format": "gguf",
            "digest": "sha256:1122334455667788",
        }
    }

    with (
        MockOpenAIServer(handler, ollama_version="0.9.4", ollama_models=ollama_meta) as server,
        OllamaNativeClient(base_url=server.ollama_base_url) as client,
    ):
        res_prompt = evaluate_example(
            client,
            example,
            task=task,
            model="qwen2.5:0.5b",
            mode=DecodingMode.PROMPT_ONLY,
            backend="ollama",
        )
        res_schema = evaluate_example(
            client,
            example,
            task=task,
            model="qwen2.5:0.5b",
            mode=DecodingMode.JSON_SCHEMA,
            backend="ollama",
        )
        info = collect_backend_info("ollama", server.ollama_base_url, ["qwen2.5:0.5b"])

    # Verify payload format key presence/absence and options mapping.
    prompt_body = server.requests[0].body
    schema_body = server.requests[1].body
    assert server.requests[0].path == "/api/chat"
    assert "format" not in prompt_body
    assert schema_body["format"] == task.json_schema
    assert prompt_body["options"]["num_predict"] == 512
    assert prompt_body["options"]["seed"] == 42

    # Verify Ollama server timing & token extraction.
    assert res_prompt.token_count_source == "server"
    assert res_prompt.prompt_tokens == 120
    assert res_prompt.completion_tokens == 40
    assert res_prompt.server_decode_tps == pytest.approx(80.0)
    assert res_prompt.attempts[0]["server_prompt_tps"] == pytest.approx(2000.0)
    assert res_prompt.attempts[0]["server_load_ms"] == pytest.approx(15.0)
    assert res_prompt.finish_reason == "stop"
    assert res_prompt.ttft_ms is not None and res_prompt.ttft_ms >= 20.0
    assert res_schema.schema_valid is True

    # Verify metadata collection.
    assert info["version"] == "0.9.4"
    m_info = info["models"]["qwen2.5:0.5b"]
    assert m_info["family"] == "qwen2"
    assert m_info["parameter_size"] == "494.03M"
    assert m_info["quantization_level"] == "Q4_K_M"
    assert m_info["format"] == "gguf"
    assert m_info["digest"] == "sha256:1122334455667788"

    # Verify collect_backend_info never raises on unreachable port.
    err_info = collect_backend_info("ollama", "http://127.0.0.1:1", ["qwen2.5:0.5b"])
    assert "version_error" in err_info or "error" in err_info


def test_resume_skips_completed_triples_and_appends_remaining(tmp_path: Path) -> None:
    task = get_task("e2e_restaurant")
    subset = task.examples[:4]
    by_text = {ex.raw_text: ex for ex in subset}

    def handler(body: dict[str, Any], _idx: int) -> MockSSEResponse:
        user_msg = body["messages"][1]["content"]
        matched = next(ex for raw, ex in by_text.items() if raw in user_msg)
        return MockSSEResponse(
            chunks=[json.dumps(matched.expected, ensure_ascii=False)],
            usage={"prompt_tokens": 50, "completion_tokens": 20},
        )

    jsonl_path = tmp_path / "run.jsonl"

    with MockOpenAIServer(handler) as server:
        # First pass: only first 2 examples.
        cfg1 = BenchmarkConfig(
            task="e2e_restaurant",
            backend="openai",
            base_url=server.base_url,
            models=("mock-m",),
            modes=(DecodingMode.PROMPT_ONLY,),
            limit=2,
        )
        first = run_benchmark(cfg1, task=task, jsonl_path=jsonl_path, resume=False)
        assert len(first) == 2
        assert len(server.requests) == 2

        # Second pass with resume=True and limit=4: should only execute examples 3 and 4!
        cfg2 = BenchmarkConfig(
            task="e2e_restaurant",
            backend="openai",
            base_url=server.base_url,
            models=("mock-m",),
            modes=(DecodingMode.PROMPT_ONLY,),
            limit=4,
            resume=True,
        )
        second = run_benchmark(cfg2, task=task, jsonl_path=jsonl_path, resume=True)
        assert len(second) == 2
        assert [r.example_id for r in second] == [subset[2].example_id, subset[3].example_id]
        assert len(server.requests) == 4

    all_rows = load_jsonl(jsonl_path)
    assert len(all_rows) == 4
    assert [r["example_id"] for r in all_rows] == [ex.example_id for ex in subset]


def test_resume_retries_transport_errors_without_duplicates(tmp_path: Path) -> None:
    task = get_task("e2e_restaurant")
    subset = task.examples[:4]
    by_text = {ex.raw_text: ex for ex in subset}
    fail_transport = True

    def handler(body: dict[str, Any], _idx: int) -> MockSSEResponse:
        user_msg = body["messages"][1]["content"]
        matched = next(ex for raw, ex in by_text.items() if raw in user_msg)
        if fail_transport and matched.example_id == subset[1].example_id:
            return MockSSEResponse(
                chunks=[],
                status_code=500,
                error_body='{"error":"server died"}',
            )
        if fail_transport and matched.example_id == subset[2].example_id:
            broken = dict(matched.expected)
            broken["area"] = "suburbs"
            return MockSSEResponse(
                chunks=[json.dumps(broken, ensure_ascii=False)],
                usage={"prompt_tokens": 50, "completion_tokens": 20},
            )
        return MockSSEResponse(
            chunks=[json.dumps(matched.expected, ensure_ascii=False)],
            usage={"prompt_tokens": 50, "completion_tokens": 20},
        )

    jsonl_path = tmp_path / "run.jsonl"

    with MockOpenAIServer(handler) as server:
        cfg1 = BenchmarkConfig(
            task="e2e_restaurant",
            backend="openai",
            base_url=server.base_url,
            models=("mock-m",),
            modes=(DecodingMode.PROMPT_ONLY,),
            limit=3,
        )
        first = run_benchmark(cfg1, task=task, jsonl_path=jsonl_path, resume=False)
        assert len(first) == 3
        first_rows = load_jsonl(jsonl_path)
        assert len(first_rows) == 3
        assert first_rows[1]["error_type"] == "transport_error"
        assert first_rows[2]["error_type"] == "schema_validation_error"

        fail_transport = False
        cfg2 = BenchmarkConfig(
            task="e2e_restaurant",
            backend="openai",
            base_url=server.base_url,
            models=("mock-m",),
            modes=(DecodingMode.PROMPT_ONLY,),
            limit=4,
            resume=True,
        )
        second = run_benchmark(cfg2, task=task, jsonl_path=jsonl_path, resume=True)

    assert [r.example_id for r in second] == [subset[1].example_id, subset[3].example_id]
    all_rows = load_jsonl(jsonl_path)
    assert len(all_rows) == 4
    assert len({(r["model"], r["mode"], r["example_id"]) for r in all_rows}) == 4
    assert all(r["error_type"] != "transport_error" for r in all_rows)
    by_id = {r["example_id"]: r for r in all_rows}
    assert by_id[subset[1].example_id]["schema_valid"] is True
    assert by_id[subset[1].example_id]["error_type"] is None
    assert by_id[subset[1].example_id]["field_accuracy"] == pytest.approx(1.0)
    assert by_id[subset[2].example_id]["error_type"] == "schema_validation_error"


def test_resume_drops_torn_last_line(tmp_path: Path) -> None:
    task = get_task("e2e_restaurant")
    subset = task.examples[:3]
    by_text = {ex.raw_text: ex for ex in subset}

    def handler(body: dict[str, Any], _idx: int) -> MockSSEResponse:
        user_msg = body["messages"][1]["content"]
        matched = next(ex for raw, ex in by_text.items() if raw in user_msg)
        return MockSSEResponse(
            chunks=[json.dumps(matched.expected, ensure_ascii=False)],
            usage={"prompt_tokens": 50, "completion_tokens": 20},
        )

    jsonl_path = tmp_path / "run.jsonl"

    with MockOpenAIServer(handler) as server:
        cfg1 = BenchmarkConfig(
            task="e2e_restaurant",
            backend="openai",
            base_url=server.base_url,
            models=("mock-m",),
            modes=(DecodingMode.PROMPT_ONLY,),
            limit=2,
        )
        run_benchmark(cfg1, task=task, jsonl_path=jsonl_path, resume=False)

        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write('{"example_id": "e2e-003", "model": "mock-m"')

        cfg2 = BenchmarkConfig(
            task="e2e_restaurant",
            backend="openai",
            base_url=server.base_url,
            models=("mock-m",),
            modes=(DecodingMode.PROMPT_ONLY,),
            limit=3,
            resume=True,
        )
        second = run_benchmark(cfg2, task=task, jsonl_path=jsonl_path, resume=True)

    assert [r.example_id for r in second] == [subset[2].example_id]
    all_rows = load_jsonl(jsonl_path)
    assert len(all_rows) == 3
    assert [r["example_id"] for r in all_rows] == [ex.example_id for ex in subset]


def test_resume_keeps_rows_with_unicode_line_separators(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    rows = [
        {"model": "m", "mode": "prompt_only", "example_id": str(i), "raw_output": f"a{sep}b"}
        for i, sep in enumerate(("\u2028", "\x85", "\u2029"))
    ]
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")

    assert len(_prepare_resume_jsonl(path)) == 3
    assert path.read_text(encoding="utf-8") == text
