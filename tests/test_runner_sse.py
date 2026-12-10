"""Offline tests for SSE streaming TTFT, throughput, and decoding/retry modes."""

from __future__ import annotations

import json
from typing import Any

import pytest

from llm_bench.dataset import BENCHMARK_DATASET
from llm_bench.runner import (
    DecodingMode,
    OpenAICompatibleClient,
    evaluate_example,
)
from tests.mock_sse_server import MockOpenAIServer, MockSSEResponse


def test_streaming_ttft_ignores_empty_deltas_and_uses_usage_tokens() -> None:
    example = BENCHMARK_DATASET[0]
    gold_json = example.expected.model_dump_json()
    mid = len(gold_json) // 2

    def handler(_body: dict[str, Any], _idx: int) -> MockSSEResponse:
        return MockSSEResponse(
            chunks=[gold_json[:mid], gold_json[mid:]],
            leading_empty_deltas=2,
            pre_first_chunk_delay_s=0.06,
            inter_chunk_delay_s=0.04,
            usage={"prompt_tokens": 180, "completion_tokens": 40},
        )

    with (
        MockOpenAIServer(handler) as server,
        OpenAICompatibleClient(base_url=server.base_url) as client,
    ):
        result = evaluate_example(
            client,
            example,
            model="mock-7b",
            mode=DecodingMode.JSON_SCHEMA,
        )

    assert result.schema_valid is True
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


def test_chunk_count_fallback_when_usage_absent() -> None:
    example = BENCHMARK_DATASET[1]
    gold_json = example.expected.model_dump_json()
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
            model="mock-no-usage",
            mode=DecodingMode.PROMPT_ONLY,
        )

    assert result.schema_valid is True
    assert result.token_count_source == "chunk_count"
    assert result.completion_tokens == len(pieces)
    assert result.prompt_tokens is None
    assert result.decode_tps is not None and result.decode_tps > 0.0
    assert "response_format" not in server.requests[0].body


def test_prompt_only_vs_json_schema_vs_schema_retry_recovery() -> None:
    example = BENCHMARK_DATASET[2]
    valid_json = example.expected.model_dump_json()

    # Invalid first attempt (bad severity enum) followed by repaired valid JSON on retry.
    broken = example.expected.model_dump(mode="json")
    broken["severity"] = "urgent"
    broken_json = json.dumps(broken)

    def handler(body: dict[str, Any], _idx: int) -> MockSSEResponse:
        has_schema = "response_format" in body
        is_repair = len(body["messages"]) > 2
        if not has_schema:
            return MockSSEResponse(chunks=[f"```json\n{valid_json}\n```"])
        if not is_repair:
            return MockSSEResponse(
                chunks=[broken_json],
                usage={"prompt_tokens": 100, "completion_tokens": 20},
            )
        return MockSSEResponse(
            chunks=[valid_json],
            usage={"prompt_tokens": 160, "completion_tokens": 25},
        )

    with (
        MockOpenAIServer(handler) as server,
        OpenAICompatibleClient(base_url=server.base_url) as client,
    ):
        r_prompt = evaluate_example(client, example, model="mock", mode=DecodingMode.PROMPT_ONLY)
        r_schema = evaluate_example(client, example, model="mock", mode=DecodingMode.JSON_SCHEMA)
        r_retry = evaluate_example(client, example, model="mock", mode=DecodingMode.SCHEMA_RETRY)

    assert r_prompt.schema_valid is False
    assert r_prompt.error_type == "json_decode_error"
    assert r_prompt.retried is False

    assert r_schema.schema_valid is False
    assert r_schema.error_type == "schema_validation_error"
    assert r_schema.retried is False
    assert r_schema.attempt_count == 1

    assert r_retry.initial_schema_valid is False
    assert r_retry.retried is True
    assert r_retry.recovered is True
    assert r_retry.schema_valid is True
    assert r_retry.attempt_count == 2
    assert r_retry.field_accuracy == pytest.approx(1.0)
    assert r_retry.completion_tokens == 45
    assert r_retry.prompt_tokens == 260

    # Confirm repair request included the validation error text.
    repair_req = server.requests[-1].body
    assert len(repair_req["messages"]) == 4
    assert "severity" in repair_req["messages"][-1]["content"]


def test_schema_retry_tracks_failed_recovery_and_stream_options_fallback() -> None:
    example = BENCHMARK_DATASET[3]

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
        res = evaluate_example(client, example, model="mock", mode=DecodingMode.SCHEMA_RETRY)

    assert res.retried is True
    assert res.recovered is False
    assert res.schema_valid is False
    assert res.attempt_count == 2
    assert res.error_type == "json_decode_error"
    # 2 attempts * 2 HTTP calls each (initial rejected stream_options + fallback).
    assert len(server.requests) == 4
