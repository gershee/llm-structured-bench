"""Command-line interface for running benchmarks and rendering reports."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from llm_bench.dataset import BENCHMARK_DATASET, dataset_sha256
from llm_bench.report import (
    build_run_report,
    load_jsonl,
    render_markdown_report,
    sha256_file,
)
from llm_bench.runner import (
    DEFAULT_BASE_URL,
    BenchmarkConfig,
    DecodingMode,
    RequestResult,
    run_benchmark,
)
from llm_bench.schemas import schema_sha256


def _parse_modes(raw_modes: Sequence[str]) -> tuple[DecodingMode, ...]:
    parsed: list[DecodingMode] = []
    for item in raw_modes:
        try:
            mode = DecodingMode(item)
        except ValueError as exc:
            valid = ", ".join(m.value for m in DecodingMode)
            raise argparse.ArgumentTypeError(
                f"Invalid mode '{item}'. Choose from: {valid}"
            ) from exc
        if mode not in parsed:
            parsed.append(mode)
    return tuple(parsed)


def _cmd_run(args: argparse.Namespace) -> int:
    modes = _parse_modes(args.modes)
    config = BenchmarkConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        models=tuple(args.models),
        modes=modes,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        timeout_seconds=args.timeout,
        limit=args.limit,
        include_stream_usage=not args.no_stream_usage,
        warmup=args.warmup,
    )

    output_path = Path(args.output)
    jsonl_path = Path(args.jsonl) if args.jsonl else output_path.with_suffix(".jsonl")
    markdown_path = Path(args.markdown) if args.markdown else None

    def _on_progress(step: int, total: int, result: RequestResult) -> None:
        if args.quiet:
            return
        status = "OK" if result.schema_valid else f"FAIL({result.error_type})"
        ttft = f"{result.ttft_ms:.0f}ms" if result.ttft_ms is not None else "n/a"
        print(
            f"[{step}/{total}] {result.model} | {result.mode} | {result.example_id} | "
            f"{status} | acc={result.field_accuracy * 100:.0f}% | "
            f"ttft={ttft} | lat={result.total_latency_ms:.0f}ms",
            file=sys.stderr,
            flush=True,
        )

    results = run_benchmark(
        config,
        jsonl_path=jsonl_path,
        progress_callback=_on_progress,
    )

    jsonl_sha = sha256_file(jsonl_path)
    note_parts: list[str] = []
    if args.warmup:
        note_parts.append("Per-model warmup call executed before timed requests.")
    if args.notes:
        note_parts.append(args.notes)
    notes = " ".join(note_parts) if note_parts else None

    report = build_run_report(
        rows=[r.to_json_dict() for r in results],
        results_jsonl_sha256=jsonl_sha,
        config=config,
        notes=notes,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    markdown = render_markdown_report(report)
    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(markdown, encoding="utf-8")

    print(markdown)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    if input_path.suffix.lower() == ".jsonl":
        rows = load_jsonl(input_path)
        report: dict[str, Any] = build_run_report(
            rows=rows,
            results_jsonl_sha256=sha256_file(input_path),
            config=None,
            notes=args.notes,
        )
        if args.summary_out:
            summary_path = Path(args.summary_out)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(
                json.dumps(report, indent=2, sort_keys=False) + "\n",
                encoding="utf-8",
            )
    else:
        report = json.loads(input_path.read_text(encoding="utf-8"))

    markdown = render_markdown_report(report)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
    else:
        print(markdown)
    return 0


def _cmd_dataset_info(_args: argparse.Namespace) -> int:
    formats = Counter(ex.source_format for ex in BENCHMARK_DATASET)
    info = {
        "num_examples": len(BENCHMARK_DATASET),
        "dataset_sha256": dataset_sha256(),
        "schema_sha256": schema_sha256(),
        "source_formats": dict(sorted(formats.items())),
    }
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m llm_bench",
        description="Benchmark OpenAI-compatible open-weights LLMs on structured JSON extraction.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Execute a structured-output benchmark run.")
    run_p.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"OpenAI-compatible API base URL (default: {DEFAULT_BASE_URL}).",
    )
    run_p.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key for the inference endpoint.",
    )
    run_p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="One or more model identifiers to benchmark.",
    )
    run_p.add_argument(
        "--modes",
        nargs="+",
        default=[m.value for m in DecodingMode],
        choices=[m.value for m in DecodingMode],
        help="Decoding modes to evaluate (default: prompt_only json_schema schema_retry).",
    )
    run_p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of dataset examples (default: all 25).",
    )
    run_p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    run_p.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens.")
    run_p.add_argument("--seed", type=int, default=42, help="Deterministic decoding seed.")
    run_p.add_argument("--timeout", type=float, default=120.0, help="Per-request read timeout (s).")
    run_p.add_argument(
        "--no-stream-usage",
        action="store_true",
        help="Do not send stream_options.include_usage in streaming requests.",
    )
    run_p.add_argument(
        "--warmup",
        action="store_true",
        help="Run a tiny untimed warmup request per model before benchmarking.",
    )
    run_p.add_argument(
        "--output",
        default="results/benchmark_summary.json",
        help="Output path for aggregated JSON report + SHA-256 manifest.",
    )
    run_p.add_argument(
        "--jsonl",
        default=None,
        help="Output path for raw per-request JSONL rows (default: <output>.jsonl).",
    )
    run_p.add_argument(
        "--markdown",
        default=None,
        help="Optional path to write the rendered Markdown summary.",
    )
    run_p.add_argument("--notes", default=None, help="Optional notes to store in the run manifest.")
    run_p.add_argument("--quiet", action="store_true", help="Suppress per-request stderr progress.")
    run_p.set_defaults(handler=_cmd_run)

    report_p = subparsers.add_parser(
        "report",
        help="Render a Markdown summary from a JSON report or raw JSONL results file.",
    )
    report_p.add_argument(
        "--input",
        required=True,
        help="Input summary JSON or raw JSONL file.",
    )
    report_p.add_argument(
        "--output",
        default=None,
        help="Optional Markdown output path (prints to stdout if omitted).",
    )
    report_p.add_argument(
        "--summary-out",
        default=None,
        help="Optional JSON summary output path when --input is a raw JSONL file.",
    )
    report_p.add_argument("--notes", default=None, help="Optional notes when aggregating JSONL.")
    report_p.set_defaults(handler=_cmd_report)

    info_p = subparsers.add_parser(
        "dataset-info",
        help="Print golden dataset count and SHA-256 fingerprints.",
    )
    info_p.set_defaults(handler=_cmd_dataset_info)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for python -m llm_bench."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = args.handler
    return int(handler(args))
