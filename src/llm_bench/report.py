"""Statistical aggregation, SHA-256 run manifests, and Markdown reporting."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_bench.dataset import dataset_sha256
from llm_bench.runner import BenchmarkConfig, RequestResult
from llm_bench.schemas import SCORED_FIELD_NAMES, schema_sha256

WILSON_Z_95 = 1.959963984540054


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Compute a linear-interpolated percentile (0 to 100) using pure Python."""
    if not values:
        return None
    if pct < 0.0 or pct > 100.0:
        raise ValueError(f"Percentile must be between 0 and 100, got {pct}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower_idx = math.floor(rank)
    upper_idx = math.ceil(rank)
    if lower_idx == upper_idx:
        return float(ordered[lower_idx])
    weight = rank - lower_idx
    return float(ordered[lower_idx] * (1.0 - weight) + ordered[upper_idx] * weight)


def wilson_ci(
    successes: float,
    total: int,
    *,
    z: float = WILSON_Z_95,
) -> tuple[float, float]:
    """Compute the Wilson score confidence interval for a rate in [0, 1]."""
    if total <= 0:
        return (0.0, 0.0)
    clamped = max(0.0, min(float(successes), float(total)))
    p_hat = clamped / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return (low, high)


def _sysctl_value(key: str) -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        completed = subprocess.run(
            ["sysctl", "-n", key],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        )
    except OSError:
        return None
    value = completed.stdout.strip()
    return value or None


def collect_hardware_info() -> dict[str, Any]:
    """Collect non-sensitive local hardware and runtime metadata for reproducibility."""
    cpu_brand = _sysctl_value("machdep.cpu.brand_string") or platform.processor() or "unknown"
    physical_cores_str = _sysctl_value("hw.physicalcpu")
    physical_cores = (
        int(physical_cores_str)
        if physical_cores_str and physical_cores_str.isdigit()
        else None
    )
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_model": cpu_brand,
        "physical_cores": physical_cores,
        "logical_cores": os.cpu_count(),
    }


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load per-request benchmark result dictionaries from a JSONL file."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def write_jsonl(path: Path, results: Sequence[RequestResult]) -> str:
    """Write RequestResult rows to JSONL and return the file SHA-256 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item.to_json_dict(), sort_keys=True) + "\n" for item in results]
    content = "".join(lines).encode("utf-8")
    path.write_bytes(content)
    return sha256_bytes(content)


def _round_opt(value: float | None, digits: int = 2) -> float | None:
    return round(value, digits) if value is not None else None


def aggregate_results(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw per-request rows by (model, mode) with Wilson 95% CIs and percentiles."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["model"]), str(row["mode"]))
        grouped.setdefault(key, []).append(row)

    aggregates: list[dict[str, Any]] = []
    for (model, mode), group in grouped.items():
        n = len(group)
        schema_pass_count = sum(1 for r in group if bool(r.get("schema_valid")))
        exact_match_count = sum(1 for r in group if bool(r.get("exact_record_match")))
        retry_count = sum(1 for r in group if bool(r.get("retried")))
        recovery_count = sum(1 for r in group if bool(r.get("recovered")))

        field_scores = [float(r.get("field_accuracy", 0.0)) for r in group]
        valid_field_scores = [
            float(r.get("field_accuracy", 0.0))
            for r in group
            if bool(r.get("schema_valid"))
        ]
        list_f1_scores = [float(r.get("list_f1", 0.0)) for r in group]

        ttft_values = [
            float(r["ttft_ms"])
            for r in group
            if isinstance(r.get("ttft_ms"), (int, float))
        ]
        latency_values = [
            float(r["total_latency_ms"])
            for r in group
            if isinstance(r.get("total_latency_ms"), (int, float))
        ]
        tps_values = [
            float(r["decode_tps"])
            for r in group
            if isinstance(r.get("decode_tps"), (int, float))
        ]

        pass_rate = schema_pass_count / n if n else 0.0
        pass_ci = wilson_ci(schema_pass_count, n)

        field_acc_sum = sum(field_scores)
        field_acc_mean = field_acc_sum / n if n else 0.0
        field_acc_ci = wilson_ci(field_acc_sum, n)

        exact_rate = exact_match_count / n if n else 0.0
        exact_ci = wilson_ci(exact_match_count, n)

        retry_rate = retry_count / n if n else 0.0
        retry_ci = wilson_ci(retry_count, n)
        recovery_rate = (recovery_count / retry_count) if retry_count > 0 else None

        token_sources = Counter(str(r.get("token_count_source", "none")) for r in group)
        error_breakdown = Counter(
            str(r["error_type"])
            for r in group
            if r.get("error_type") is not None
        )

        per_field_accuracy: dict[str, float] = {}
        for field_name in SCORED_FIELD_NAMES:
            vals = [
                float(r.get("per_field_scores", {}).get(field_name, 0.0))
                for r in group
            ]
            per_field_accuracy[field_name] = round(sum(vals) / n, 4) if n else 0.0

        aggregates.append(
            {
                "model": model,
                "mode": mode,
                "n": n,
                "schema_pass_count": schema_pass_count,
                "schema_pass_rate": round(pass_rate, 4),
                "schema_pass_ci95": [round(pass_ci[0], 4), round(pass_ci[1], 4)],
                "field_accuracy_mean": round(field_acc_mean, 4),
                "field_accuracy_ci95": [round(field_acc_ci[0], 4), round(field_acc_ci[1], 4)],
                "field_accuracy_conditional_valid": (
                    round(sum(valid_field_scores) / len(valid_field_scores), 4)
                    if valid_field_scores
                    else None
                ),
                "exact_match_count": exact_match_count,
                "exact_match_rate": round(exact_rate, 4),
                "exact_match_ci95": [round(exact_ci[0], 4), round(exact_ci[1], 4)],
                "list_f1_mean": round(sum(list_f1_scores) / n, 4) if n else 0.0,
                "retry_count": retry_count,
                "retry_rate": round(retry_rate, 4),
                "retry_ci95": [round(retry_ci[0], 4), round(retry_ci[1], 4)],
                "recovery_count": recovery_count,
                "recovery_rate": round(recovery_rate, 4) if recovery_rate is not None else None,
                "ttft_p50_ms": _round_opt(percentile(ttft_values, 50.0), 1),
                "ttft_p95_ms": _round_opt(percentile(ttft_values, 95.0), 1),
                "latency_mean_ms": _round_opt(
                    sum(latency_values) / len(latency_values) if latency_values else None,
                    1,
                ),
                "latency_p50_ms": _round_opt(percentile(latency_values, 50.0), 1),
                "latency_p95_ms": _round_opt(percentile(latency_values, 95.0), 1),
                "decode_tps_p50": _round_opt(percentile(tps_values, 50.0), 2),
                "decode_tps_mean": _round_opt(
                    sum(tps_values) / len(tps_values) if tps_values else None,
                    2,
                ),
                "token_count_sources": dict(sorted(token_sources.items())),
                "error_breakdown": dict(sorted(error_breakdown.items())),
                "per_field_accuracy": per_field_accuracy,
            }
        )

    return aggregates


def build_run_report(
    *,
    rows: Sequence[dict[str, Any]],
    results_jsonl_sha256: str,
    config: BenchmarkConfig | None = None,
    hardware: dict[str, Any] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Build the complete JSON report object including SHA-256 manifest and aggregates."""
    aggregates = aggregate_results(rows)
    models = (
        list(config.models)
        if config is not None
        else list(dict.fromkeys(str(r["model"]) for r in rows))
    )
    modes = (
        [m.value for m in config.modes]
        if config is not None
        else list(dict.fromkeys(str(r["mode"]) for r in rows))
    )
    unique_examples = list(dict.fromkeys(str(r["example_id"]) for r in rows))

    manifest_body: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_sha256": dataset_sha256(),
        "schema_sha256": schema_sha256(),
        "results_jsonl_sha256": results_jsonl_sha256,
        "base_url": config.base_url if config is not None else None,
        "models": models,
        "modes": modes,
        "num_examples": len(unique_examples),
        "total_requests": len(rows),
        "temperature": config.temperature if config is not None else None,
        "max_tokens": config.max_tokens if config is not None else None,
        "seed": config.seed if config is not None else None,
        "hardware": hardware if hardware is not None else collect_hardware_info(),
    }
    if notes:
        manifest_body["notes"] = notes

    canonical_manifest = json.dumps(manifest_body, sort_keys=True, separators=(",", ":"))
    manifest_body["manifest_sha256"] = sha256_bytes(canonical_manifest.encode("utf-8"))

    return {
        "manifest": manifest_body,
        "aggregates": aggregates,
    }


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100.0:.1f}%"


def _fmt_pct_ci(rate: float, ci95: Sequence[float]) -> str:
    low, high = ci95[0], ci95[1]
    return f"{rate * 100.0:.1f}% [{low * 100.0:.1f}, {high * 100.0:.1f}]"


def _fmt_num(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render an aggregated benchmark report as GitHub-flavored Markdown."""
    manifest = report.get("manifest", {})
    aggregates = report.get("aggregates", [])
    hardware = manifest.get("hardware", {})

    lines: list[str] = [
        "# Benchmark Summary",
        "",
        "## Summary Table",
        "",
        (
            "| Model | Mode | N | Schema Pass (95% CI) | Field Acc (95% CI) | "
            "Exact Match | List F1 | Retry / Recov | TTFT p50/p95 (ms) | "
            "Latency p50/p95 (ms) | Decode tok/s (p50) |"
        ),
        (
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        ),
    ]

    for agg in aggregates:
        retry_str = _fmt_pct(agg.get("retry_rate"))
        recov_rate = agg.get("recovery_rate")
        recov_str = _fmt_pct(recov_rate) if recov_rate is not None else "-"
        ttft_str = (
            f"{_fmt_num(agg.get('ttft_p50_ms'), 0)} / {_fmt_num(agg.get('ttft_p95_ms'), 0)}"
        )
        lat_str = (
            f"{_fmt_num(agg.get('latency_p50_ms'), 0)} / {_fmt_num(agg.get('latency_p95_ms'), 0)}"
        )
        lines.append(
            f"| `{agg['model']}` | `{agg['mode']}` | {agg['n']} | "
            f"{_fmt_pct_ci(agg['schema_pass_rate'], agg['schema_pass_ci95'])} | "
            f"{_fmt_pct_ci(agg['field_accuracy_mean'], agg['field_accuracy_ci95'])} | "
            f"{_fmt_pct(agg.get('exact_match_rate'))} | "
            f"{_fmt_pct(agg.get('list_f1_mean'))} | "
            f"{retry_str} / {recov_str} | "
            f"{ttft_str} | "
            f"{lat_str} | "
            f"{_fmt_num(agg.get('decode_tps_p50'), 1)} |"
        )

    lines.extend(
        [
            "",
            "## Per-Field Accuracy",
            "",
            "| Field | "
            + " | ".join(f"`{agg['model']}` / `{agg['mode']}`" for agg in aggregates)
            + " |",
            "| --- | " + " | ".join("---:" for _ in aggregates) + " |",
        ]
    )
    for field_name in SCORED_FIELD_NAMES:
        row_cells = [
            _fmt_pct(agg.get("per_field_accuracy", {}).get(field_name))
            for agg in aggregates
        ]
        lines.append(f"| `{field_name}` | " + " | ".join(row_cells) + " |")

    lines.extend(
        [
            "",
            "## Run Manifest",
            "",
            f"- Timestamp (UTC): `{manifest.get('timestamp_utc', 'unknown')}`",
            f"- Hardware: `{hardware.get('cpu_model', 'unknown')}` "
            f"({hardware.get('physical_cores', '?')} physical / "
            f"{hardware.get('logical_cores', '?')} logical cores, "
            f"{hardware.get('os', '?')} {hardware.get('arch', '?')}, "
            f"Python {hardware.get('python_version', '?')})",
            f"- Examples per (model, mode): `{manifest.get('num_examples', 0)}` "
            f"(total requests: `{manifest.get('total_requests', 0)}`)",
            f"- Decoding params: `temperature={manifest.get('temperature')}`, "
            f"`max_tokens={manifest.get('max_tokens')}`, `seed={manifest.get('seed')}`",
            f"- Dataset SHA-256: `{manifest.get('dataset_sha256', '')}`",
            f"- Schema SHA-256: `{manifest.get('schema_sha256', '')}`",
            f"- Raw JSONL SHA-256: `{manifest.get('results_jsonl_sha256', '')}`",
            f"- Manifest SHA-256: `{manifest.get('manifest_sha256', '')}`",
        ]
    )
    if manifest.get("notes"):
        lines.append(f"- Notes: {manifest['notes']}")

    return "\n".join(lines) + "\n"
