"""Statistical aggregation, bootstrap & Wilson CIs, SHA-256 manifests, and Markdown reports."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_bench.runner import BenchmarkConfig, RequestResult
from llm_bench.schemas import SCORED_FIELD_NAMES
from llm_bench.tasks import DEFAULT_TASK, Task, get_task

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


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute a deterministic percentile bootstrap CI for the sample mean."""
    if not values:
        return (0.0, 0.0)
    n = len(values)
    if n == 1:
        val = float(values[0])
        return (val, val)
    vals = [float(v) for v in values]
    rng = random.Random(seed)
    means = [sum(rng.choices(vals, k=n)) / n for _ in range(n_resamples)]
    low = percentile(means, 100.0 * (alpha / 2.0))
    high = percentile(means, 100.0 * (1.0 - alpha / 2.0))
    assert low is not None and high is not None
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
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value or None


def _collect_memory_gb() -> float | None:
    system = platform.system()
    if system == "Darwin":
        raw = _sysctl_value("hw.memsize")
        if raw and raw.isdigit():
            return round(int(raw) / (1024**3), 1)
        return None
    if system == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            try:
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            return round(int(parts[1]) / (1024**2), 1)
            except OSError:
                return None
    return None


def _collect_os_version() -> str:
    if platform.system() == "Darwin":
        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            return mac_ver
    return platform.release()


def _collect_gpu_info() -> str | None:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return "; ".join(lines) if lines else None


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
        "os_version": _collect_os_version(),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_model": cpu_brand,
        "physical_cores": physical_cores,
        "logical_cores": os.cpu_count(),
        "memory_gb": _collect_memory_gb(),
        "gpu": _collect_gpu_info(),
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
    lines = [
        json.dumps(item.to_json_dict(), sort_keys=True, ensure_ascii=False) + "\n"
        for item in results
    ]
    content = "".join(lines).encode("utf-8")
    path.write_bytes(content)
    return sha256_bytes(content)


def _round_opt(value: float | None, digits: int = 2) -> float | None:
    return round(value, digits) if value is not None else None


def _extract_server_decode_tps(row: dict[str, Any]) -> float | None:
    direct = row.get("server_decode_tps")
    if isinstance(direct, (int, float)) and not isinstance(direct, bool):
        return float(direct)
    attempts = row.get("attempts")
    if isinstance(attempts, list):
        vals = [
            float(a["server_decode_tps"])
            for a in attempts
            if isinstance(a, dict)
            and isinstance(a.get("server_decode_tps"), (int, float))
            and not isinstance(a.get("server_decode_tps"), bool)
        ]
        if vals:
            return sum(vals) / len(vals)
    return None


def _extract_finish_reason(row: dict[str, Any]) -> str | None:
    fr = row.get("finish_reason")
    if isinstance(fr, str) and fr:
        return fr
    attempts = row.get("attempts")
    if isinstance(attempts, list) and attempts:
        last = attempts[-1]
        if isinstance(last, dict):
            last_fr = last.get("finish_reason")
            if isinstance(last_fr, str) and last_fr:
                return last_fr
    return None


def _infer_field_names(
    rows: Sequence[dict[str, Any]],
    explicit: Sequence[str] | None = None,
) -> tuple[str, ...]:
    if explicit is not None:
        return tuple(explicit)
    for row in rows:
        pfs = row.get("per_field_scores")
        if isinstance(pfs, dict) and pfs:
            return tuple(str(k) for k in pfs)
    return SCORED_FIELD_NAMES


def aggregate_results(
    rows: Sequence[dict[str, Any]],
    *,
    field_names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate raw per-request rows by (model, mode) with Wilson, bootstrap CIs & percentiles."""
    resolved_fields = _infer_field_names(rows, field_names)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["model"]), str(row["mode"]))
        grouped.setdefault(key, []).append(row)

    aggregates: list[dict[str, Any]] = []
    for (model, mode), group in grouped.items():
        n = len(group)
        schema_pass_count = sum(1 for r in group if bool(r.get("schema_valid")))
        lenient_pass_count = sum(
            1
            for r in group
            if bool(r.get("lenient_schema_valid", r.get("schema_valid")))
        )
        exact_match_count = sum(1 for r in group if bool(r.get("exact_record_match")))
        retry_count = sum(1 for r in group if bool(r.get("retried")))
        recovery_count = sum(1 for r in group if bool(r.get("recovered")))

        attempt_counts = [
            int(r["attempt_count"])
            if (
                isinstance(r.get("attempt_count"), int)
                and not isinstance(r.get("attempt_count"), bool)
            )
            else 1
            for r in group
        ]
        mean_attempts = sum(attempt_counts) / n if n else 0.0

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
            and not isinstance(r.get("ttft_ms"), bool)
        ]
        latency_values = [
            float(r["total_latency_ms"])
            for r in group
            if isinstance(r.get("total_latency_ms"), (int, float))
            and not isinstance(r.get("total_latency_ms"), bool)
        ]
        tps_values = [
            float(r["decode_tps"])
            for r in group
            if isinstance(r.get("decode_tps"), (int, float))
            and not isinstance(r.get("decode_tps"), bool)
        ]
        server_tps_values = [
            tps for r in group if (tps := _extract_server_decode_tps(r)) is not None
        ]

        pass_rate = schema_pass_count / n if n else 0.0
        pass_ci = wilson_ci(schema_pass_count, n)

        lenient_rate = lenient_pass_count / n if n else 0.0
        lenient_ci = wilson_ci(lenient_pass_count, n)

        field_acc_sum = sum(field_scores)
        field_acc_mean = field_acc_sum / n if n else 0.0
        field_acc_wilson_ci = wilson_ci(field_acc_sum, n)
        field_acc_boot_ci = bootstrap_mean_ci(field_scores, n_resamples=2000, seed=0)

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
        finish_reason_breakdown = Counter(
            fr for r in group if (fr := _extract_finish_reason(r)) is not None
        )

        per_field_accuracy: dict[str, float] = {}
        for field_name in resolved_fields:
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
                "lenient_schema_pass_count": lenient_pass_count,
                "lenient_schema_pass_rate": round(lenient_rate, 4),
                "lenient_schema_pass_ci95": [round(lenient_ci[0], 4), round(lenient_ci[1], 4)],
                "field_accuracy_mean": round(field_acc_mean, 4),
                "field_accuracy_ci95": [
                    round(field_acc_wilson_ci[0], 4),
                    round(field_acc_wilson_ci[1], 4),
                ],
                "field_accuracy_boot_ci95": [
                    round(field_acc_boot_ci[0], 4),
                    round(field_acc_boot_ci[1], 4),
                ],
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
                "mean_attempts": round(mean_attempts, 3),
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
                "server_decode_tps_p50": _round_opt(percentile(server_tps_values, 50.0), 2),
                "token_count_sources": dict(sorted(token_sources.items())),
                "error_breakdown": dict(sorted(error_breakdown.items())),
                "finish_reason_breakdown": dict(sorted(finish_reason_breakdown.items())),
                "per_field_accuracy": per_field_accuracy,
            }
        )

    return aggregates


def _resolve_task_for_report(
    rows: Sequence[dict[str, Any]],
    task: Task | None,
    config: BenchmarkConfig | None,
    task_name: str | None,
) -> Task:
    if task is not None:
        return task
    if task_name is not None:
        return get_task(task_name)
    if config is not None:
        return get_task(config.task)
    for row in rows:
        row_task = row.get("task")
        if isinstance(row_task, str) and row_task:
            return get_task(row_task)
    return get_task(DEFAULT_TASK)


def build_run_report(
    *,
    rows: Sequence[dict[str, Any]],
    results_jsonl_sha256: str,
    task: Task | None = None,
    task_name: str | None = None,
    config: BenchmarkConfig | None = None,
    hardware: dict[str, Any] | None = None,
    backend_info: dict[str, Any] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Build the complete JSON report object including SHA-256 manifest and aggregates."""
    active_task = _resolve_task_for_report(rows, task, config, task_name)
    aggregates = aggregate_results(rows, field_names=active_task.field_names)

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

    inferred_backend: str | None = config.backend if config is not None else None
    if inferred_backend is None:
        for row in rows:
            b = row.get("backend")
            if isinstance(b, str) and b:
                inferred_backend = b
                break

    now_local = datetime.now().astimezone()
    manifest_body: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_date_local": now_local.isoformat(timespec="seconds"),
        "task": active_task.name,
        "task_source": dict(active_task.source),
        "field_names": list(active_task.field_names),
        "dataset_sha256": active_task.dataset_sha256(),
        "schema_sha256": active_task.schema_sha256(),
        "results_jsonl_sha256": results_jsonl_sha256,
        "backend": inferred_backend,
        "base_url": config.resolved_base_url() if config is not None else None,
        "backend_info": backend_info,
        "models": models,
        "modes": modes,
        "num_examples": len(unique_examples),
        "total_requests": len(rows),
        "temperature": config.temperature if config is not None else None,
        "max_tokens": config.max_tokens if config is not None else None,
        "seed": config.seed if config is not None else None,
        "max_retries": config.max_retries if config is not None else None,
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


def _format_chart_link(chart_path: str | Path, base_dir: Path | None) -> str:
    p = Path(chart_path)
    if base_dir is not None:
        try:
            rel = os.path.relpath(p.resolve(), base_dir.resolve())
            return Path(rel).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix()


def render_markdown_report(
    report: dict[str, Any],
    *,
    chart_paths: Sequence[str | Path] | None = None,
    base_dir: Path | None = None,
) -> str:
    """Render an aggregated benchmark report as GitHub-flavored Markdown."""
    manifest = report.get("manifest", {})
    aggregates = report.get("aggregates", [])
    hardware = manifest.get("hardware", {})
    task_name = str(manifest.get("task", "unknown"))

    raw_field_names = manifest.get("field_names")
    if isinstance(raw_field_names, list) and raw_field_names:
        field_names = [str(f) for f in raw_field_names]
    elif aggregates and isinstance(aggregates[0].get("per_field_accuracy"), dict):
        field_names = [str(f) for f in aggregates[0]["per_field_accuracy"]]
    else:
        field_names = list(SCORED_FIELD_NAMES)

    lines: list[str] = [
        f"# Benchmark Report — {task_name}",
        "",
    ]

    if chart_paths:
        for chart_path in chart_paths:
            link = _format_chart_link(chart_path, base_dir)
            lines.append(f"![Benchmark Chart ({task_name})]({link})")
        lines.append("")

    lines.extend(
        [
            "## Summary Table",
            "",
            (
                "| Model | Mode | N | Schema valid (95% Wilson) | Lenient valid | "
                "Field acc (95% bootstrap) | Exact record | Slot/List F1 | "
                "Retry / Recovered | TTFT p50/p95 ms | Latency p50/p95 ms | "
                "Decode tok/s p50 |"
            ),
            (
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: |"
            ),
        ]
    )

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
        field_ci = agg.get("field_accuracy_boot_ci95") or agg.get("field_accuracy_ci95") or [0, 0]
        lenient_rate = agg.get("lenient_schema_pass_rate", agg.get("schema_pass_rate"))
        server_tps = agg.get("server_decode_tps_p50")
        decode_tps = server_tps if server_tps is not None else agg.get("decode_tps_p50")

        lines.append(
            f"| `{agg['model']}` | `{agg['mode']}` | {agg['n']} | "
            f"{_fmt_pct_ci(agg['schema_pass_rate'], agg['schema_pass_ci95'])} | "
            f"{_fmt_pct(lenient_rate)} | "
            f"{_fmt_pct_ci(agg['field_accuracy_mean'], field_ci)} | "
            f"{_fmt_pct(agg.get('exact_match_rate'))} | "
            f"{_fmt_pct(agg.get('list_f1_mean'))} | "
            f"{retry_str} / {recov_str} | "
            f"{ttft_str} | "
            f"{lat_str} | "
            f"{_fmt_num(decode_tps, 1)} |"
        )

    lines.extend(
        [
            "",
            (
                "_Notes: `schema_retry` = validate+retry (unconstrained initial attempt + "
                "unconstrained repair loop). Field accuracy intervals shown above use a "
                "2000-resample percentile bootstrap (`field_accuracy_boot_ci95`); JSON output "
                "also retains `field_accuracy_ci95` (approx. Wilson (fractional)). "
                "Decode tok/s p50 reports server-side decode rate when available, else client "
                "wall-clock rate._"
            ),
            "",
            "## Per-Field Accuracy",
            "",
            "| Field | "
            + " | ".join(f"`{agg['model']}` / `{agg['mode']}`" for agg in aggregates)
            + " |",
            "| --- | " + " | ".join("---:" for _ in aggregates) + " |",
        ]
    )
    for field_name in field_names:
        row_cells = [
            _fmt_pct(agg.get("per_field_accuracy", {}).get(field_name))
            for agg in aggregates
        ]
        lines.append(f"| `{field_name}` | " + " | ".join(row_cells) + " |")

    hw_parts = [
        f"`{hardware.get('cpu_model', 'unknown')}`",
        (
            f"{hardware.get('physical_cores', '?')} physical / "
            f"{hardware.get('logical_cores', '?')} logical cores"
        ),
    ]
    if hardware.get("memory_gb") is not None:
        hw_parts.append(f"{hardware['memory_gb']} GB RAM")
    os_label = f"{hardware.get('os', '?')} {hardware.get('os_version', '')}".strip()
    hw_parts.append(f"{os_label} ({hardware.get('arch', '?')})")
    if hardware.get("gpu"):
        hw_parts.append(f"GPU: {hardware['gpu']}")
    hw_parts.append(f"Python {hardware.get('python_version', '?')}")

    backend_name = manifest.get("backend") or "unknown"
    backend_info = manifest.get("backend_info")
    backend_summary = f"`{backend_name}`"
    if isinstance(backend_info, dict) and backend_info.get("version"):
        backend_summary += f" (version `{backend_info['version']}`)"
    if manifest.get("base_url"):
        backend_summary += f" at `{manifest['base_url']}`"

    lines.extend(
        [
            "",
            "## Run Manifest",
            "",
            f"- Task: `{task_name}`",
            f"- Timestamp (UTC): `{manifest.get('timestamp_utc', 'unknown')}`"
            + (
                f" | Local: `{manifest['run_date_local']}`"
                if manifest.get("run_date_local")
                else ""
            ),
            f"- Hardware: {', '.join(hw_parts)}",
            f"- Backend: {backend_summary}",
        ]
    )

    if isinstance(backend_info, dict) and isinstance(backend_info.get("models"), dict):
        for model_name, meta in backend_info["models"].items():
            if not isinstance(meta, dict):
                continue
            detail_bits = [
                f"{k}={meta[k]}"
                for k in ("family", "parameter_size", "quantization_level", "format")
                if k in meta
            ]
            if "digest" in meta:
                detail_bits.append(f"digest={str(meta['digest'])[:12]}")
            if "error" in meta:
                detail_bits.append(f"error={meta['error']}")
            if detail_bits:
                lines.append(f"- Model `{model_name}`: {', '.join(detail_bits)}")

    lines.extend(
        [
            f"- Examples per (model, mode): `{manifest.get('num_examples', 0)}` "
            f"(total requests: `{manifest.get('total_requests', 0)}`)",
            f"- Decoding params: `temperature={manifest.get('temperature')}`, "
            f"`max_tokens={manifest.get('max_tokens')}`, `seed={manifest.get('seed')}`, "
            f"`max_retries={manifest.get('max_retries')}`",
        ]
    )

    task_source = manifest.get("task_source")
    if isinstance(task_source, dict) and task_source:
        dataset_label = task_source.get("dataset", "")
        license_label = task_source.get("license", "")
        if dataset_label or license_label:
            lines.append(
                f"- Dataset source: {dataset_label}"
                + (f" (license: `{license_label}`)" if license_label else "")
            )
        if task_source.get("citation"):
            lines.append(f"- Citation: {task_source['citation']}")
        if task_source.get("url"):
            commit = task_source.get("commit", "")
            commit_suffix = f" @ `{commit[:12]}`" if commit else ""
            lines.append(f"- Source URL: {task_source['url']}{commit_suffix}")

    lines.extend(
        [
            f"- Dataset SHA-256: `{manifest.get('dataset_sha256', '')}`",
            f"- Schema SHA-256: `{manifest.get('schema_sha256', '')}`",
            f"- Raw JSONL SHA-256: `{manifest.get('results_jsonl_sha256', '')}`",
            f"- Manifest SHA-256: `{manifest.get('manifest_sha256', '')}`",
        ]
    )
    if manifest.get("notes"):
        lines.append(f"- Notes: {manifest['notes']}")

    return "\n".join(lines) + "\n"
