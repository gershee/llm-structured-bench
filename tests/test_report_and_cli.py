"""Offline tests for statistics, Wilson 95% CIs, manifests, and end-to-end CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_bench.cli import main
from llm_bench.dataset import BENCHMARK_DATASET
from llm_bench.report import percentile, wilson_ci
from tests.mock_sse_server import MockOpenAIServer, MockSSEResponse


def test_percentile_calculations() -> None:
    assert percentile([], 50.0) is None
    assert percentile([42.0], 95.0) == pytest.approx(42.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)
    with pytest.raises(ValueError):
        percentile([1.0], 101.0)


def test_wilson_ci_bounds_and_accuracy() -> None:
    assert wilson_ci(0, 0) == (0.0, 0.0)

    low_all, high_all = wilson_ci(25, 25)
    assert 0.85 < low_all < 0.88
    assert high_all == pytest.approx(1.0)

    low_zero, high_zero = wilson_ci(0, 25)
    assert low_zero == pytest.approx(0.0)
    assert 0.12 < high_zero < 0.15

    low_half, high_half = wilson_ci(50, 100)
    assert low_half == pytest.approx(0.4038, abs=0.002)
    assert high_half == pytest.approx(0.5962, abs=0.002)


def test_cli_end_to_end_run_and_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    examples_by_text = {ex.raw_text: ex for ex in BENCHMARK_DATASET[:3]}

    def handler(body: dict[str, Any], _idx: int) -> MockSSEResponse:
        user_msg = body["messages"][1]["content"]
        matched = next(ex for raw, ex in examples_by_text.items() if raw in user_msg)
        gold_json = matched.expected.model_dump_json()

        if "response_format" not in body:
            # prompt_only fails on the first example with markdown fences.
            if matched.example_id == "inc-01":
                return MockSSEResponse(chunks=[f"```json\n{gold_json}\n```"])
            return MockSSEResponse(
                chunks=[gold_json],
                usage={"prompt_tokens": 90, "completion_tokens": 30},
            )

        # json_schema / schema_retry: fail attempt 1 on inc-02, succeed on repair.
        if matched.example_id == "inc-02" and len(body["messages"]) == 2:
            return MockSSEResponse(
                chunks=["{truncated"],
                usage={"prompt_tokens": 95, "completion_tokens": 5},
            )

        return MockSSEResponse(
            chunks=[gold_json[:40], gold_json[40:]],
            inter_chunk_delay_s=0.002,
            usage={"prompt_tokens": 110, "completion_tokens": 35},
        )

    out_json = tmp_path / "summary.json"
    out_jsonl = tmp_path / "raw.jsonl"
    out_md = tmp_path / "summary.md"

    with MockOpenAIServer(handler) as server:
        rc = main(
            [
                "run",
                "--base-url",
                server.base_url,
                "--models",
                "mock-model-a",
                "--modes",
                "prompt_only",
                "json_schema",
                "schema_retry",
                "--limit",
                "3",
                "--output",
                str(out_json),
                "--jsonl",
                str(out_jsonl),
                "--markdown",
                str(out_md),
                "--quiet",
            ]
        )

    assert rc == 0
    assert out_json.exists()
    assert out_jsonl.exists()
    assert out_md.exists()

    summary = json.loads(out_json.read_text(encoding="utf-8"))
    manifest = summary["manifest"]
    assert len(manifest["dataset_sha256"]) == 64
    assert len(manifest["schema_sha256"]) == 64
    assert len(manifest["results_jsonl_sha256"]) == 64
    assert len(manifest["manifest_sha256"]) == 64
    assert manifest["num_examples"] == 3
    assert manifest["total_requests"] == 9

    by_mode = {agg["mode"]: agg for agg in summary["aggregates"]}
    assert by_mode["prompt_only"]["schema_pass_count"] == 2
    assert by_mode["json_schema"]["schema_pass_count"] == 2
    assert by_mode["schema_retry"]["schema_pass_count"] == 3
    assert by_mode["schema_retry"]["retry_count"] == 1
    assert by_mode["schema_retry"]["recovery_count"] == 1
    assert by_mode["schema_retry"]["recovery_rate"] == pytest.approx(1.0)

    # Re-render report from JSONL via CLI `report` subcommand.
    rebuilt_md = tmp_path / "rebuilt.md"
    rebuilt_summary = tmp_path / "rebuilt.json"
    rc_report = main(
        [
            "report",
            "--input",
            str(out_jsonl),
            "--output",
            str(rebuilt_md),
            "--summary-out",
            str(rebuilt_summary),
        ]
    )
    assert rc_report == 0
    md_text = rebuilt_md.read_text(encoding="utf-8")
    assert "mock-model-a" in md_text
    assert "schema_retry" in md_text
    assert "Schema Pass (95% CI)" in md_text

    # Check dataset-info subcommand.
    capsys.readouterr()
    assert main(["dataset-info"]) == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["num_examples"] == 25
