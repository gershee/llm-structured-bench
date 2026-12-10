"""Lazy-loaded matplotlib chart rendering for benchmark summary reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_MODE_LABELS: dict[str, str] = {
    "prompt_only": "prompt_only",
    "json_schema": "json_schema",
    "schema_retry": "validate+retry",
}

_MODE_COLORS: dict[str, str] = {
    "prompt_only": "#4c78a8",
    "json_schema": "#54a24b",
    "schema_retry": "#f58518",
}


def render_chart(report: dict[str, Any], out_path: Path) -> Path:
    """Render a side-by-side PNG chart of schema validity and field accuracy with 95% CIs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest = report.get("manifest", {})
    aggregates: list[dict[str, Any]] = list(report.get("aggregates", []))
    task_name = str(manifest.get("task", "benchmark"))
    hardware = manifest.get("hardware", {})
    cpu_model = str(hardware.get("cpu_model", "unknown CPU"))

    models = list(dict.fromkeys(str(agg["model"]) for agg in aggregates))
    modes = list(dict.fromkeys(str(agg["mode"]) for agg in aggregates))
    by_key: dict[tuple[str, str], dict[str, Any]] = {
        (str(agg["model"]), str(agg["mode"])): agg for agg in aggregates
    }

    fig, (ax_schema, ax_field) = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)

    num_modes = max(len(modes), 1)
    bar_width = min(0.75 / num_modes, 0.28)
    x_positions = list(range(len(models)))

    for m_idx, mode in enumerate(modes):
        offset = (m_idx - (num_modes - 1) / 2.0) * bar_width
        xs = [x + offset for x in x_positions]
        color = _MODE_COLORS.get(mode, f"C{m_idx}")
        label = _MODE_LABELS.get(mode, mode)

        schema_vals: list[float] = []
        schema_err_low: list[float] = []
        schema_err_high: list[float] = []

        field_vals: list[float] = []
        field_err_low: list[float] = []
        field_err_high: list[float] = []

        for model in models:
            agg = by_key.get((model, mode))
            if agg is None:
                schema_vals.append(0.0)
                schema_err_low.append(0.0)
                schema_err_high.append(0.0)
                field_vals.append(0.0)
                field_err_low.append(0.0)
                field_err_high.append(0.0)
                continue

            s_rate = float(agg.get("schema_pass_rate", 0.0)) * 100.0
            s_ci = agg.get("schema_pass_ci95", [s_rate / 100.0, s_rate / 100.0])
            s_lo = max(0.0, s_rate - float(s_ci[0]) * 100.0)
            s_hi = max(0.0, float(s_ci[1]) * 100.0 - s_rate)
            schema_vals.append(s_rate)
            schema_err_low.append(s_lo)
            schema_err_high.append(s_hi)

            f_rate = float(agg.get("field_accuracy_mean", 0.0)) * 100.0
            f_ci = agg.get("field_accuracy_boot_ci95") or agg.get(
                "field_accuracy_ci95", [f_rate / 100.0, f_rate / 100.0]
            )
            f_lo = max(0.0, f_rate - float(f_ci[0]) * 100.0)
            f_hi = max(0.0, float(f_ci[1]) * 100.0 - f_rate)
            field_vals.append(f_rate)
            field_err_low.append(f_lo)
            field_err_high.append(f_hi)

        ax_schema.bar(
            xs,
            schema_vals,
            width=bar_width,
            label=label,
            color=color,
            yerr=[schema_err_low, schema_err_high],
            capsize=3,
            edgecolor="black",
            linewidth=0.5,
        )
        ax_field.bar(
            xs,
            field_vals,
            width=bar_width,
            label=label,
            color=color,
            yerr=[field_err_low, field_err_high],
            capsize=3,
            edgecolor="black",
            linewidth=0.5,
        )

    for ax, subtitle in (
        (ax_schema, "(a) Strict Schema Validity (95% Wilson CI)"),
        (ax_field, "(b) Mean Field Accuracy (95% Bootstrap CI)"),
    ):
        ax.set_title(subtitle, fontsize=11)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylim(0.0, 108.0)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

    ax_schema.set_ylabel("Percentage (%)")
    ax_field.legend(title="Mode", loc="best", frameon=True)
    fig.suptitle(f"Structured JSON Benchmark — {task_name} | {cpu_model}", fontsize=12)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
