"""Offline tests for statistics, bootstrap/Wilson CIs, charts, manifests, and end-to-end CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_bench.cli import main
from llm_bench.plot import render_chart
from llm_bench.report import bootstrap_mean_ci, percentile, wilson_ci
from llm_bench.tasks import get_task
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


def test_bootstrap_mean_ci_deterministic_and_bounded() -> None:
    assert bootstrap_mean_ci([]) == (0.0, 0.0)
    assert bootstrap_mean_ci([0.75]) == (0.75, 0.75)

    sample = [0.0, 0.25, 0.5, 0.75, 1.0, 0.875, 0.625, 1.0]
    ci1 = bootstrap_mean_ci(sample, n_resamples=2000, seed=0)
    ci2 = bootstrap_mean_ci(sample, n_resamples=2000, seed=0)
    assert ci1 == ci2
    mean = sum(sample) / len(sample)
    assert 0.0 <= ci1[0] <= mean <= ci1[1] <= 1.0


def test_cli_end_to_end_openai_incident_and_report_with_chart(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task = get_task("incident_synthetic")
    examples_by_text = {ex.raw_text: ex for ex in task.examples[:3]}

    def handler(body: dict[str, Any], _idx: int) -> MockSSEResponse:
        user_msg = body["messages"][1]["content"]
        matched = next(ex for raw, ex in examples_by_text.items() if raw in user_msg)
        gold_json = json.dumps(matched.expected)

        # Unconstrained modes (prompt_only and schema_retry):
        if "response_format" not in body:
            # Fail attempt 1 on inc-01 with markdown fences; succeed on repair!
            if matched.example_id == "inc-01" and len(body["messages"]) == 2:
                return MockSSEResponse(
                    chunks=[f"```json\n{gold_json}\n```"],
                    usage={"prompt_tokens": 90, "completion_tokens": 30},
                    finish_reason="stop",
                )
            return MockSSEResponse(
                chunks=[gold_json],
                usage={"prompt_tokens": 95, "completion_tokens": 32},
                finish_reason="stop",
            )

        # Constrained mode (json_schema): fail inc-02 with truncated output.
        if matched.example_id == "inc-02":
            return MockSSEResponse(
                chunks=["{truncated"],
                usage={"prompt_tokens": 95, "completion_tokens": 5},
                finish_reason="length",
            )

        return MockSSEResponse(
            chunks=[gold_json[:40], gold_json[40:]],
            inter_chunk_delay_s=0.002,
            usage={"prompt_tokens": 110, "completion_tokens": 35},
            finish_reason="stop",
        )

    out_json = tmp_path / "summary.json"
    out_jsonl = tmp_path / "raw.jsonl"
    out_md = tmp_path / "summary.md"

    with MockOpenAIServer(handler) as server:
        rc = main(
            [
                "run",
                "--task",
                "incident_synthetic",
                "--backend",
                "openai",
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
    assert manifest["task"] == "incident_synthetic"
    assert manifest["backend"] == "openai"
    assert manifest["field_names"] == list(task.field_names)
    assert manifest["max_retries"] == 1
    assert "run_date_local" in manifest
    assert "os_version" in manifest["hardware"]
    assert "memory_gb" in manifest["hardware"]
    assert len(manifest["dataset_sha256"]) == 64
    assert len(manifest["schema_sha256"]) == 64
    assert len(manifest["results_jsonl_sha256"]) == 64
    assert len(manifest["manifest_sha256"]) == 64
    assert manifest["num_examples"] == 3
    assert manifest["total_requests"] == 9

    by_mode = {agg["mode"]: agg for agg in summary["aggregates"]}
    assert by_mode["prompt_only"]["schema_pass_count"] == 2
    assert by_mode["prompt_only"]["lenient_schema_pass_count"] == 3
    assert by_mode["json_schema"]["schema_pass_count"] == 2
    assert by_mode["json_schema"]["finish_reason_breakdown"] == {"length": 1, "stop": 2}
    assert by_mode["schema_retry"]["schema_pass_count"] == 3
    assert by_mode["schema_retry"]["retry_count"] == 1
    assert by_mode["schema_retry"]["recovery_count"] == 1
    assert by_mode["schema_retry"]["recovery_rate"] == pytest.approx(1.0)
    assert by_mode["schema_retry"]["mean_attempts"] == pytest.approx(4.0 / 3.0, abs=0.002)
    assert len(by_mode["schema_retry"]["field_accuracy_boot_ci95"]) == 2

    # Re-render report from JSONL via CLI `report` subcommand with --markdown.
    rebuilt_md = tmp_path / "rebuilt.md"
    rebuilt_summary = tmp_path / "rebuilt.json"
    rc_report = main(
        [
            "report",
            "--input",
            str(out_jsonl),
            "--markdown",
            str(rebuilt_md),
            "--summary-out",
            str(rebuilt_summary),
        ]
    )
    assert rc_report == 0
    md_text = rebuilt_md.read_text(encoding="utf-8")
    assert "# Benchmark Report — incident_synthetic" in md_text
    assert "mock-model-a" in md_text
    assert "schema_retry" in md_text
    assert "Schema valid (95% Wilson)" in md_text
    assert "Lenient valid" in md_text
    assert "Field acc (95% bootstrap)" in md_text
    assert "approx. Wilson (fractional)" in md_text

    # Check list-tasks and dataset-info subcommands.
    capsys.readouterr()
    assert main(["list-tasks"]) == 0
    list_out = capsys.readouterr().out
    assert "e2e_restaurant" in list_out
    assert "incident_synthetic" in list_out

    assert main(["dataset-info"]) == 0
    default_info = json.loads(capsys.readouterr().out)
    assert default_info["task"] == "e2e_restaurant"
    assert default_info["num_examples"] == 120

    assert main(["dataset-info", "--task", "incident_synthetic"]) == 0
    inc_info = json.loads(capsys.readouterr().out)
    assert inc_info["task"] == "incident_synthetic"
    assert inc_info["num_examples"] == 25


def test_cli_end_to_end_ollama_e2e_with_chart_and_resume(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    task = get_task("e2e_restaurant")
    examples_by_text = {ex.raw_text: ex for ex in task.examples[:3]}

    def handler(body: dict[str, Any], _idx: int) -> MockSSEResponse:
        user_msg = body["messages"][1]["content"]
        matched = next(ex for raw, ex in examples_by_text.items() if raw in user_msg)
        gold_json = json.dumps(matched.expected, ensure_ascii=False)
        return MockSSEResponse(
            chunks=[gold_json[:20], gold_json[20:]],
            prompt_eval_count=80,
            prompt_eval_duration_ns=40_000_000,
            eval_count=30,
            eval_duration_ns=300_000_000,  # 100 tok/s
            load_duration_ns=5_000_000,
            finish_reason="stop",
        )

    out_json = tmp_path / "e2e_ollama.json"
    out_jsonl = tmp_path / "e2e_ollama.jsonl"
    out_md = tmp_path / "e2e_ollama.md"
    out_chart = tmp_path / "charts" / "e2e.png"

    ollama_models = {
        "qwen2.5:0.5b": {
            "family": "qwen2",
            "parameter_size": "494.03M",
            "quantization_level": "Q4_K_M",
            "format": "gguf",
            "digest": "sha256:deadbeefcafebabe",
        }
    }

    with MockOpenAIServer(handler, ollama_version="0.9.4", ollama_models=ollama_models) as server:
        # First run with limit 2
        rc1 = main(
            [
                "run",
                "--task",
                "e2e_restaurant",
                "--backend",
                "ollama",
                "--base-url",
                server.ollama_base_url,
                "--models",
                "qwen2.5:0.5b",
                "--modes",
                "prompt_only",
                "json_schema",
                "--limit",
                "2",
                "--output",
                str(out_json),
                "--jsonl",
                str(out_jsonl),
                "--quiet",
            ]
        )
        assert rc1 == 0
        assert len(server.requests) == 4

        # Resume with limit 3 + chart + markdown: should only add 2 requests!
        rc2 = main(
            [
                "run",
                "--task",
                "e2e_restaurant",
                "--backend",
                "ollama",
                "--base-url",
                server.ollama_base_url,
                "--models",
                "qwen2.5:0.5b",
                "--modes",
                "prompt_only",
                "json_schema",
                "--limit",
                "3",
                "--resume",
                "--output",
                str(out_json),
                "--jsonl",
                str(out_jsonl),
                "--markdown",
                str(out_md),
                "--chart",
                str(out_chart),
                "--quiet",
            ]
        )
        assert rc2 == 0
        assert len(server.requests) == 6

    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["manifest"]["task"] == "e2e_restaurant"
    assert summary["manifest"]["backend"] == "ollama"
    assert summary["manifest"]["backend_info"]["version"] == "0.9.4"
    assert summary["manifest"]["num_examples"] == 3
    assert summary["manifest"]["total_requests"] == 6
    assert summary["aggregates"][0]["server_decode_tps_p50"] == pytest.approx(100.0)

    # Verify PNG chart written and linked relatively in Markdown.
    assert out_chart.exists()
    png_bytes = out_chart.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    md_text = out_md.read_text(encoding="utf-8")
    assert "# Benchmark Report — e2e_restaurant" in md_text
    assert "charts/e2e.png" in md_text
    assert "CC BY-SA 4.0" in md_text
    assert "0.9.4" in md_text
    assert "Q4_K_M" in md_text

    # Also test direct render_chart call.
    direct_png = tmp_path / "direct.png"
    returned = render_chart(summary, direct_png)
    assert returned == direct_png
    assert direct_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
