"""Deterministic non-LLM string-lookup baseline for e2e_restaurant.

String fields use only the values seen in the first N rows of the E2E training split (default
200, matching the LoRA run). ``familyFriendly`` is a boolean, so it has no value to look up: it uses
a hand-written rule, and the results are also reported without it. Predictions go through the
benchmark's own scorer.

Usage: python scripts/lookup_baseline.py
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from llm_bench.report import bootstrap_mean_ci, wilson_ci
from llm_bench.tasks import Task, get_task
from llm_bench.tasks.e2e import E2E_FIELD_NAMES

try:
    from scripts.analyze_finetune import paired_boot
except ModuleNotFoundError:
    from analyze_finetune import paired_boot

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PATH = Path("data/finetune/e2e_train.jsonl")
DEFAULT_DEV_PATH = Path("data/finetune/e2e_dev.jsonl")
DEFAULT_LORA_JSONL = Path("results/finetune/lora_qwen0.5b_cpu_2026-12-10.jsonl")
DEFAULT_OUTPUT_PATH = Path("results/finetune/lookup_baseline.json")
DEFAULT_TRAIN_LIMIT = 200
DEFAULT_LORA_MODEL = "e2e-qwen0.5b-lora"

# Hand-written, not learned from the training rows.
_FAMILY_MENTION_RE = re.compile(r"famil|child|kid")
_FAMILY_NEG_RE = re.compile(
    r"\b(not|no|non|isn't|adult|aren't|n't)\b[^.]{0,40}(famil|child|kid)|adult"
)


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _display_path(path: Path) -> str:
    resolved = _resolve_path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_vocab(
    train_rows: Sequence[dict[str, Any]],
    field_names: Sequence[str] = E2E_FIELD_NAMES,
) -> dict[str, tuple[str, ...]]:
    """Build deterministic sorted string vocabularies per field from training rows."""
    return {
        field: tuple(
            sorted(
                {
                    row["expected"][field]
                    for row in train_rows
                    if isinstance(row["expected"].get(field), str)
                }
            )
        )
        for field in field_names
    }


def predict_record(
    raw_text: str,
    vocab: Mapping[str, Sequence[str]],
    field_names: Sequence[str] = E2E_FIELD_NAMES,
    family_rule: bool = True,
) -> dict[str, Any]:
    """Predict an e2e_restaurant record via longest casefolded substring match and regexes."""
    text = raw_text.casefold()
    prediction: dict[str, Any] = {}
    for field in field_names:
        if field == "familyFriendly":
            val: Any = None
            if family_rule and _FAMILY_MENTION_RE.search(text):
                val = not bool(_FAMILY_NEG_RE.search(text))
            prediction[field] = val
        else:
            candidates = [v for v in vocab[field] if v.casefold() in text]
            prediction[field] = max(candidates, key=len) if candidates else None
    return prediction


def evaluate_split(
    items: Sequence[tuple[str, str, dict[str, Any]]],
    vocab: Mapping[str, Sequence[str]],
    task: Task,
    family_rule: bool = True,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Score predictions on a split using the task's own JSON scorer."""
    n = len(items)
    valid_count = 0
    exact_count = 0
    field_accs: list[float] = []
    per_field_scores: dict[str, list[float]] = {field: [] for field in task.field_names}
    per_example: dict[str, dict[str, float]] = {}

    for example_id, raw_text, expected in items:
        pred = predict_record(raw_text, vocab, task.field_names, family_rule)
        score = task.score(json.dumps(pred, ensure_ascii=False), expected)
        if score.schema_valid:
            valid_count += 1
        if score.exact_record_match:
            exact_count += 1
        field_accs.append(score.field_accuracy)
        per_example[example_id] = {f: float(score.per_field_scores[f]) for f in task.field_names}
        for field in task.field_names:
            per_field_scores[field].append(score.per_field_scores[field])

    valid_ci = wilson_ci(valid_count, n)
    field_ci = bootstrap_mean_ci(field_accs, n_resamples=2000, seed=0)
    exact_ci = wilson_ci(exact_count, n)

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
        "per_field_accuracy": {
            field: round(statistics.fmean(vals), 4) for field, vals in per_field_scores.items()
        },
    }
    return summary, per_example


def compute_baseline(
    train_path: Path = DEFAULT_TRAIN_PATH,
    dev_path: Path = DEFAULT_DEV_PATH,
    lora_jsonl: Path = DEFAULT_LORA_JSONL,
    train_limit: int = DEFAULT_TRAIN_LIMIT,
    lora_model: str = DEFAULT_LORA_MODEL,
) -> dict[str, Any]:
    """Compute lookup baseline metrics on test and dev splits and paired diffs vs LoRA."""
    resolved_train = _resolve_path(train_path)
    resolved_dev = _resolve_path(dev_path)
    resolved_lora = _resolve_path(lora_jsonl)

    train_rows = _load_jsonl(resolved_train)[:train_limit]
    dev_rows = _load_jsonl(resolved_dev)
    task = get_task("e2e_restaurant")
    vocab = build_vocab(train_rows, task.field_names)

    test_items = [(ex.example_id, ex.raw_text, ex.expected) for ex in task.examples]
    dev_items = [(str(r["example_id"]), str(r["raw_text"]), dict(r["expected"])) for r in dev_rows]

    test_summary, test_per_example = evaluate_split(test_items, vocab, task)
    no_rule_summary, _ = evaluate_split(test_items, vocab, task, family_rule=False)
    dev_summary, _ = evaluate_split(dev_items, vocab, task)
    other_fields = [f for f in task.field_names if f != "familyFriendly"]

    lora_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
    for row in _load_jsonl(resolved_lora):
        if row["model"] == lora_model:
            lora_by_mode.setdefault(str(row["mode"]), {})[str(row["example_id"])] = row

    ids = sorted(test_per_example)
    paired_vs_lora: dict[str, dict[str, Any]] = {}
    for mode in ("prompt_only", "json_schema"):
        mode_rows = lora_by_mode[mode]
        if set(ids) != set(mode_rows):
            raise ValueError(f"Unpaired example IDs for mode {mode}")
        lora_accs = [float(mode_rows[i]["field_accuracy"]) for i in ids]
        lookup_accs = [statistics.fmean(test_per_example[i].values()) for i in ids]
        diffs = [lora - base for lora, base in zip(lora_accs, lookup_accs, strict=True)]
        lo, hi = paired_boot(diffs, n_boot=2000, seed=0)
        diffs7 = [
            statistics.fmean(
                float(mode_rows[i]["per_field_scores"][f]) - test_per_example[i][f]
                for f in other_fields
            )
            for i in ids
        ]
        lo7, hi7 = paired_boot(diffs7, n_boot=2000, seed=0)
        paired_vs_lora[mode] = {
            "n": len(ids),
            "lora_field_accuracy_mean": round(statistics.fmean(lora_accs), 4),
            "lookup_field_accuracy_mean": round(statistics.fmean(lookup_accs), 4),
            "diff_lora_minus_lookup": round(statistics.fmean(diffs), 4),
            "diff_paired_boot95": [round(lo, 4), round(hi, 4)],
            "diff_without_familyFriendly": round(statistics.fmean(diffs7), 4),
            "diff_without_familyFriendly_paired_boot95": [round(lo7, 4), round(hi7, 4)],
            "items_lora_better": sum(d > 0 for d in diffs),
            "items_lora_worse": sum(d < 0 for d in diffs),
            "items_tied": sum(d == 0 for d in diffs),
        }

    return {
        "task": task.name,
        "train_path": _display_path(train_path),
        "train_limit": train_limit,
        "dev_path": _display_path(dev_path),
        "lora_jsonl": _display_path(lora_jsonl),
        "lora_model": lora_model,
        "tie_break": "sorted_vocab_first_max_len",
        "vocab_sizes": {field: len(values) for field, values in vocab.items()},
        "test": test_summary,
        "test_without_family_rule": no_rule_summary,
        "dev": dev_summary,
        "paired_vs_lora": paired_vs_lora,
    }


def _print_summary(result: dict[str, Any], output_path: Path) -> None:
    test = result["test"]
    dev = result["dev"]
    print(
        f"Test (n={test['n']}): valid={test['schema_valid_count']}/{test['n']} "
        f"({test['schema_valid_rate']:.1%}), "
        f"field_acc={test['field_accuracy_mean']:.4f} "
        f"[{test['field_accuracy_boot95'][0]:.4f}, {test['field_accuracy_boot95'][1]:.4f}], "
        f"exact={test['exact_match_count']}/{test['n']} ({test['exact_match_rate']:.1%}) "
        f"[{test['exact_match_wilson95'][0]:.1%}, {test['exact_match_wilson95'][1]:.1%}]"
    )
    print(f"Test per-field: {test['per_field_accuracy']}")
    no_rule = result["test_without_family_rule"]
    print(
        f"Test without the familyFriendly rule: field_acc={no_rule['field_accuracy_mean']:.4f}, "
        f"exact={no_rule['exact_match_count']}/{no_rule['n']}"
    )
    print(
        f"Dev  (n={dev['n']}): valid={dev['schema_valid_count']}/{dev['n']} "
        f"({dev['schema_valid_rate']:.1%}), "
        f"field_acc={dev['field_accuracy_mean']:.4f} "
        f"[{dev['field_accuracy_boot95'][0]:.4f}, {dev['field_accuracy_boot95'][1]:.4f}], "
        f"exact={dev['exact_match_count']}/{dev['n']} ({dev['exact_match_rate']:.1%})"
    )
    for mode, comp in result["paired_vs_lora"].items():
        lo, hi = comp["diff_paired_boot95"]
        print(
            f"Paired LoRA({mode}) - lookup: {comp['diff_lora_minus_lookup']:+.4f} "
            f"[{lo:+.4f}, {hi:+.4f}] "
            f"(better={comp['items_lora_better']}, worse={comp['items_lora_worse']}, "
            f"tied={comp['items_tied']})"
        )
        lo7, hi7 = comp["diff_without_familyFriendly_paired_boot95"]
        print(
            f"  same, leaving familyFriendly out: {comp['diff_without_familyFriendly']:+.4f} "
            f"[{lo7:+.4f}, {hi7:+.4f}]"
        )
    print(f"Wrote {output_path}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the deterministic string-lookup baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--train-limit", type=int, default=DEFAULT_TRAIN_LIMIT)
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV_PATH)
    parser.add_argument("--lora-jsonl", type=Path, default=DEFAULT_LORA_JSONL)
    parser.add_argument("--lora-model", default=DEFAULT_LORA_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    result = compute_baseline(
        train_path=args.train,
        dev_path=args.dev,
        lora_jsonl=args.lora_jsonl,
        train_limit=args.train_limit,
        lora_model=args.lora_model,
    )
    output_path = _resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _print_summary(result, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
