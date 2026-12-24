"""Score seen vs. unseen E2E splits for baselines and saved or newly run model JSONLs.

Usage:
  python scripts/score_unseen.py
  python scripts/score_unseen.py --unseen-jsonl path/to/unseen_run.jsonl [--output out.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from llm_bench.report import bootstrap_mean_ci, wilson_ci
from llm_bench.tasks import Task, get_task
from llm_bench.tasks.e2e import E2E_FIELD_NAMES

try:
    from scripts.analyze_finetune import paired_boot
    from scripts.lookup_baseline import build_vocab, predict_record
    from scripts.rules_baseline import predict_rules
except ModuleNotFoundError:
    from analyze_finetune import paired_boot
    from lookup_baseline import build_vocab, predict_record
    from rules_baseline import predict_rules

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PATH = Path("data/finetune/e2e_train.jsonl")
DEFAULT_TRAIN_LIMIT = 200
DEFAULT_UNSEEN_DATA = Path("src/llm_bench/data/e2e_unseen_120.jsonl")
DEFAULT_SAVED_MODEL_JSONLS: tuple[Path, ...] = (
    Path("results/finetune/lora_qwen0.5b_cpu_2026-12-10.jsonl"),
    Path("results/e2e_cpu_i5-7360U_2026-12-10.jsonl"),
)
DEFAULT_OUTPUT_PATH = Path("results/unseen/unseen_values.json")
SWAPPED_FIELDS: tuple[str, ...] = ("name", "near", "food")


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _display_path(path: Path) -> str:
    resolved = _resolve_path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    # Not splitlines(): model output may contain U+2028 or U+0085.
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]


def _load_unseen_id_map(path: Path = DEFAULT_UNSEEN_DATA) -> dict[str, str]:
    rows = _load_jsonl(_resolve_path(path))
    return {str(r["example_id"]): str(r["source_example_id"]) for r in rows}


def _summarize_records(
    records: Sequence[tuple[str, bool, bool, float, Mapping[str, float]]],
    swapped_cells: Mapping[str, tuple[str, ...]],
    field_names: Sequence[str] = E2E_FIELD_NAMES,
) -> tuple[dict[str, Any], dict[str, tuple[float, float]]]:
    """Summarize metrics and per-source-id (field_acc, swapped_acc) pairs."""
    n = len(records)
    valid_count = 0
    exact_count = 0
    field_accs: list[float] = []
    swapped_accs: list[float] = []
    per_field_scores: dict[str, list[float]] = {f: [] for f in field_names}
    by_source_id: dict[str, tuple[float, float]] = {}

    for source_id, schema_valid, exact_match, field_acc, pfs in records:
        valid_count += int(schema_valid)
        exact_count += int(exact_match)
        field_accs.append(field_acc)
        cells = swapped_cells[source_id]
        swapped_acc = statistics.fmean(float(pfs[f]) for f in cells)
        swapped_accs.append(swapped_acc)
        by_source_id[source_id] = (field_acc, swapped_acc)
        for f in field_names:
            per_field_scores[f].append(float(pfs[f]))

    valid_ci = wilson_ci(valid_count, n)
    field_ci = bootstrap_mean_ci(field_accs, n_resamples=2000, seed=0)
    exact_ci = wilson_ci(exact_count, n)
    swapped_ci = bootstrap_mean_ci(swapped_accs, n_resamples=2000, seed=0)

    summary = {
        "n": n,
        "schema_valid_count": valid_count,
        "schema_valid_rate": round(valid_count / n, 4),
        "schema_valid_wilson95": [round(valid_ci[0], 4), round(valid_ci[1], 4)],
        "field_accuracy_mean": round(statistics.fmean(field_accs), 4),
        "field_accuracy_boot95": [round(field_ci[0], 4), round(field_ci[1], 4)],
        "exact_match_count": exact_count,
        "exact_match_rate": round(exact_count / n, 4),
        "exact_match_wilson95": [round(exact_ci[0], 4), round(exact_ci[1], 4)],
        "swapped_value_accuracy_mean": round(statistics.fmean(swapped_accs), 4),
        "swapped_value_accuracy_boot95": [round(swapped_ci[0], 4), round(swapped_ci[1], 4)],
        "per_field_accuracy": {
            f: round(statistics.fmean(vals), 4) for f, vals in per_field_scores.items()
        },
    }
    return summary, by_source_id


def _paired_diff(
    a_items: Mapping[str, tuple[float, float]],
    b_items: Mapping[str, tuple[float, float]],
    ids: Sequence[str],
) -> dict[str, Any]:
    """Compute paired bootstrap diffs (a - b) for field and swapped-value accuracy."""
    field_diffs = [a_items[i][0] - b_items[i][0] for i in ids]
    swapped_diffs = [a_items[i][1] - b_items[i][1] for i in ids]
    f_lo, f_hi = paired_boot(field_diffs, n_boot=2000, seed=0)
    s_lo, s_hi = paired_boot(swapped_diffs, n_boot=2000, seed=0)
    return {
        "n": len(ids),
        "field_accuracy_diff": round(statistics.fmean(field_diffs), 4),
        "field_accuracy_diff_boot95": [round(f_lo, 4), round(f_hi, 4)],
        "field_items_better": sum(d > 0 for d in field_diffs),
        "field_items_worse": sum(d < 0 for d in field_diffs),
        "field_items_tied": sum(d == 0 for d in field_diffs),
        "swapped_value_accuracy_diff": round(statistics.fmean(swapped_diffs), 4),
        "swapped_value_accuracy_diff_boot95": [round(s_lo, 4), round(s_hi, 4)],
        "swapped_items_better": sum(d > 0 for d in swapped_diffs),
        "swapped_items_worse": sum(d < 0 for d in swapped_diffs),
        "swapped_items_tied": sum(d == 0 for d in swapped_diffs),
    }


def _evaluate_predictor(
    task: Task,
    predictor: Callable[[str, Mapping[str, Any]], dict[str, Any]],
    id_to_source: Mapping[str, str],
    swapped_cells: Mapping[str, tuple[str, ...]],
) -> tuple[dict[str, Any], dict[str, tuple[float, float]]]:
    records: list[tuple[str, bool, bool, float, Mapping[str, float]]] = []
    for ex in task.examples:
        pred = predictor(ex.raw_text, task.json_schema)
        sc = task.score(json.dumps(pred, ensure_ascii=False), ex.expected)
        records.append(
            (
                id_to_source[ex.example_id],
                sc.schema_valid,
                sc.exact_record_match,
                sc.field_accuracy,
                sc.per_field_scores,
            )
        )
    return _summarize_records(records, swapped_cells, task.field_names)


def _load_saved_models(
    paths: Sequence[Path],
    swapped_cells: Mapping[str, tuple[str, ...]],
    field_names: Sequence[str],
) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], dict[str, tuple[float, float]]],
]:
    grouped: dict[tuple[str, str], tuple[str, list[dict[str, Any]]]] = {}
    for path in paths:
        rel = _display_path(path)
        for row in _load_jsonl(_resolve_path(path)):
            key = (str(row["model"]), str(row["mode"]))
            grouped.setdefault(key, (rel, []))[1].append(row)

    entries: dict[tuple[str, str], dict[str, Any]] = {}
    per_item: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for key in sorted(grouped):
        rel, rows = grouped[key]
        rows_sorted = sorted(rows, key=lambda r: str(r["example_id"]))
        records = [
            (
                str(r["example_id"]),
                bool(r["schema_valid"]),
                bool(r["exact_record_match"]),
                float(r["field_accuracy"]),
                {f: float(r["per_field_scores"][f]) for f in field_names},
            )
            for r in rows_sorted
        ]
        summary, items = _summarize_records(records, swapped_cells, field_names)
        entries[key] = {
            "key": f"{key[0]}/{key[1]}",
            "model": key[0],
            "mode": key[1],
            "source_jsonl": rel,
            "seen": summary,
            "unseen": None,
            "status": "not_run",
        }
        per_item[key] = items
    return entries, per_item


def _load_and_score_unseen_jsonls(
    paths: Sequence[Path],
    unseen_task: Task,
    unseen_id_map: Mapping[str, str],
    swapped_cells: Mapping[str, tuple[str, ...]],
) -> tuple[
    dict[tuple[str, str], tuple[str, dict[str, Any]]],
    dict[tuple[str, str], dict[str, tuple[float, float]]],
]:
    expected_by_id = {ex.example_id: ex.expected for ex in unseen_task.examples}
    expected_ids = set(expected_by_id)
    grouped: dict[tuple[str, str], tuple[str, dict[str, dict[str, Any]]]] = {}

    for path in paths:
        rel = _display_path(path)
        file_rows = _load_jsonl(_resolve_path(path))
        if not file_rows:
            raise ValueError(f"{rel}: unseen JSONL contains no rows")
        for idx, row in enumerate(file_rows, start=1):
            if row.get("task") != "e2e_unseen":
                raise ValueError(
                    f"{rel}:{idx}: expected task='e2e_unseen', got {row.get('task')!r}"
                )
            if row.get("error_type") == "transport_error":
                raise ValueError(f"{rel}:{idx}: failed request; rerun with --resume first")
            key = (str(row["model"]), str(row["mode"]))
            ex_id = str(row["example_id"])
            if ex_id not in expected_ids:
                raise ValueError(f"{rel}:{idx}: unknown e2e_unseen example_id {ex_id!r}")
            bucket = grouped.setdefault(key, (rel, {}))[1]
            if ex_id in bucket:
                raise ValueError(f"{rel}:{idx}: duplicate example_id {ex_id!r} for {key}")
            bucket[ex_id] = row

    summaries: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    per_item: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for key in sorted(grouped):
        rel, by_id = grouped[key]
        if set(by_id) != expected_ids:
            missing = sorted(expected_ids - set(by_id))
            raise ValueError(
                f"{key}: incomplete e2e_unseen id set ({len(by_id)}/{len(expected_ids)}); "
                f"missing e.g. {missing[:5]}"
            )
        records: list[tuple[str, bool, bool, float, Mapping[str, float]]] = []
        for ex in unseen_task.examples:
            raw_output = str(by_id[ex.example_id].get("raw_output", ""))
            sc = unseen_task.score(raw_output, expected_by_id[ex.example_id])
            records.append(
                (
                    unseen_id_map[ex.example_id],
                    sc.schema_valid,
                    sc.exact_record_match,
                    sc.field_accuracy,
                    sc.per_field_scores,
                )
            )
        summary, items = _summarize_records(records, swapped_cells, unseen_task.field_names)
        summaries[key] = (rel, summary)
        per_item[key] = items
    return summaries, per_item


def compute_unseen_report(
    train_path: Path = DEFAULT_TRAIN_PATH,
    train_limit: int = DEFAULT_TRAIN_LIMIT,
    saved_model_jsonls: Sequence[Path] = DEFAULT_SAVED_MODEL_JSONLS,
    unseen_jsonls: Sequence[Path] = (),
) -> dict[str, Any]:
    """Compute seen/unseen scores and paired diffs for baselines and model runs."""
    seen_task = get_task("e2e_restaurant")
    unseen_task = get_task("e2e_unseen")
    unseen_id_map = _load_unseen_id_map()
    seen_id_map = {ex.example_id: ex.example_id for ex in seen_task.examples}

    swapped_cells = {
        ex.example_id: tuple(f for f in SWAPPED_FIELDS if ex.expected.get(f) is not None)
        for ex in seen_task.examples
    }
    for ex in unseen_task.examples:
        src_id = unseen_id_map[ex.example_id]
        unseen_cells = tuple(f for f in SWAPPED_FIELDS if ex.expected.get(f) is not None)
        if unseen_cells != swapped_cells[src_id]:
            raise ValueError(f"Mismatched non-null swapped fields for {src_id}")

    train_rows = _load_jsonl(_resolve_path(train_path))[:train_limit]
    vocab = build_vocab(train_rows, seen_task.field_names)

    def _pred_lookup(raw_text: str, _schema: Mapping[str, Any]) -> dict[str, Any]:
        return predict_record(raw_text, vocab, seen_task.field_names)

    def _pred_lookup_named(raw_text: str, _schema: Mapping[str, Any]) -> dict[str, Any]:
        pred = predict_record(raw_text, vocab, seen_task.field_names)
        if pred["name"] is None:
            pred["name"] = "unknown"
        return pred

    predictors: dict[str, Callable[[str, Mapping[str, Any]], dict[str, Any]]] = {
        "lookup": _pred_lookup,
        "lookup_named": _pred_lookup_named,
        "rules": predict_rules,
    }

    all_source_ids = sorted(swapped_cells)
    baselines: dict[str, dict[str, Any]] = {}
    base_seen_items: dict[str, dict[str, tuple[float, float]]] = {}
    base_unseen_items: dict[str, dict[str, tuple[float, float]]] = {}
    for name, fn in predictors.items():
        s_sum, s_items = _evaluate_predictor(seen_task, fn, seen_id_map, swapped_cells)
        u_sum, u_items = _evaluate_predictor(unseen_task, fn, unseen_id_map, swapped_cells)
        baselines[name] = {"seen": s_sum, "unseen": u_sum}
        base_seen_items[name] = s_items
        base_unseen_items[name] = u_items

    model_entries, model_seen_items = _load_saved_models(
        saved_model_jsonls, swapped_cells, seen_task.field_names
    )

    paired_unseen_minus_seen: dict[str, dict[str, Any]] = {
        name: _paired_diff(base_unseen_items[name], base_seen_items[name], all_source_ids)
        for name in predictors
    }
    paired_seen_model_minus_rules: dict[str, dict[str, Any]] = {
        entry["key"]: _paired_diff(
            model_seen_items[key], base_seen_items["rules"], sorted(model_seen_items[key])
        )
        for key, entry in model_entries.items()
    }
    paired_unseen_model_minus_rules: dict[str, dict[str, Any]] = {}
    paired_unseen_model_minus_lookup_named: dict[str, dict[str, Any]] = {}

    if unseen_jsonls:
        unseen_summaries, model_unseen_items = _load_and_score_unseen_jsonls(
            unseen_jsonls, unseen_task, unseen_id_map, swapped_cells
        )
        for key, (rel, u_sum) in unseen_summaries.items():
            label = f"{key[0]}/{key[1]}"
            if key in model_entries:
                model_entries[key]["unseen"] = u_sum
                model_entries[key]["status"] = "scored"
                model_entries[key]["unseen_jsonl"] = rel
            else:
                model_entries[key] = {
                    "key": label,
                    "model": key[0],
                    "mode": key[1],
                    "source_jsonl": None,
                    "seen": None,
                    "unseen": u_sum,
                    "status": "scored",
                    "unseen_jsonl": rel,
                }
            if key in model_seen_items and set(model_seen_items[key]) == set(all_source_ids):
                paired_unseen_minus_seen[label] = _paired_diff(
                    model_unseen_items[key], model_seen_items[key], all_source_ids
                )
            paired_unseen_model_minus_rules[label] = _paired_diff(
                model_unseen_items[key], base_unseen_items["rules"], all_source_ids
            )
            paired_unseen_model_minus_lookup_named[label] = _paired_diff(
                model_unseen_items[key], base_unseen_items["lookup_named"], all_source_ids
            )

    return {
        "seen_task": seen_task.name,
        "unseen_task": unseen_task.name,
        "train_path": _display_path(train_path),
        "train_limit": train_limit,
        "saved_model_jsonls": [_display_path(p) for p in saved_model_jsonls],
        "unseen_jsonls": [_display_path(p) for p in unseen_jsonls],
        "baselines": baselines,
        "models": [model_entries[k] for k in sorted(model_entries)],
        "paired_diffs": {
            "unseen_minus_seen": paired_unseen_minus_seen,
            "unseen_rules_minus_lookup_named": _paired_diff(
                base_unseen_items["rules"], base_unseen_items["lookup_named"], all_source_ids
            ),
            "seen_model_minus_rules": paired_seen_model_minus_rules,
            "unseen_model_minus_rules": paired_unseen_model_minus_rules,
            "unseen_model_minus_lookup_named": paired_unseen_model_minus_lookup_named,
        },
    }


def _fmt_row(name: str, split: str, s: dict[str, Any] | None, status: str = "") -> str:
    if s is None:
        return f"{name:34s} {split:6s} {status}"
    return (
        f"{name:34s} {split:6s} n={s['n']:3d} "
        f"valid={s['schema_valid_rate']:5.1%} "
        f"field={s['field_accuracy_mean']:.4f} "
        f"swapped={s['swapped_value_accuracy_mean']:.4f} "
        f"exact={s['exact_match_rate']:5.1%}"
    )


def _print_table(report: dict[str, Any]) -> None:
    print("System                             Split  Metrics")
    print("-" * 88)
    for name, splits in report["baselines"].items():
        print(_fmt_row(name, "seen", splits["seen"]))
        print(_fmt_row(name, "unseen", splits["unseen"]))
    for row in report["models"]:
        print(_fmt_row(row["key"], "seen", row["seen"], "not_run"))
        print(_fmt_row(row["key"], "unseen", row["unseen"], row["status"]))
    print("-" * 88)
    for name, diff in report["paired_diffs"]["unseen_minus_seen"].items():
        flo, fhi = diff["field_accuracy_diff_boot95"]
        slo, shi = diff["swapped_value_accuracy_diff_boot95"]
        print(
            f"unseen-seen {name:22s} field={diff['field_accuracy_diff']:+.4f} "
            f"[{flo:+.4f}, {fhi:+.4f}] swapped={diff['swapped_value_accuracy_diff']:+.4f} "
            f"[{slo:+.4f}, {shi:+.4f}]"
        )
    rl = report["paired_diffs"]["unseen_rules_minus_lookup_named"]
    flo, fhi = rl["field_accuracy_diff_boot95"]
    slo, shi = rl["swapped_value_accuracy_diff_boot95"]
    print(
        f"unseen rules - lookup_named        field={rl['field_accuracy_diff']:+.4f} "
        f"[{flo:+.4f}, {fhi:+.4f}] swapped={rl['swapped_value_accuracy_diff']:+.4f} "
        f"[{slo:+.4f}, {shi:+.4f}]"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for scoring seen and unseen E2E splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--train-limit", type=int, default=DEFAULT_TRAIN_LIMIT)
    parser.add_argument("--unseen-jsonl", type=Path, action="append", default=[])
    parser.add_argument(
        "--seen-jsonl",
        type=Path,
        action="append",
        default=[],
        help="e2e_restaurant rows to pair with, instead of the saved runs (repeatable).",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = compute_unseen_report(
        train_path=args.train,
        train_limit=args.train_limit,
        saved_model_jsonls=args.seen_jsonl or DEFAULT_SAVED_MODEL_JSONLS,
        unseen_jsonls=args.unseen_jsonl,
    )
    output_arg = args.output
    if output_arg is None and not (args.unseen_jsonl or args.seen_jsonl):
        output_arg = DEFAULT_OUTPUT_PATH
    if output_arg is not None:
        out_path = _resolve_path(output_arg)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {_display_path(out_path)}")
    _print_table(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
