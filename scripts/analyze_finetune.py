"""Paired before/after analysis for the LoRA experiment (stdlib only).

Reads the raw per-request JSONL written by `llm_bench run` and, for each mode, compares the
fine-tuned model against the base model on the *same* test items:
- paired percentile bootstrap (2000 resamples, seed 0) of the mean field-accuracy difference,
- Wilson 95% CIs for exact-record match,
- the same metrics restricted to the first 30 items (the subset used in the part-1 run),
- median completion tokens and the error messages of invalid outputs.

Usage: python scripts/analyze_finetune.py results/finetune/<tag>.jsonl --base M1 --tuned M2
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def paired_boot(diffs: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean of paired differences."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1])


def summarize(rows: dict[str, dict[str, Any]], ids: list[str]) -> dict[str, Any]:
    """Validity, field accuracy, exact match (with Wilson CI) over the given example ids."""
    sel = [rows[i] for i in ids]
    n = len(sel)
    exact = sum(bool(r["exact_record_match"]) for r in sel)
    return {
        "n": n,
        "schema_valid": sum(bool(r["schema_valid"]) for r in sel) / n,
        "field_accuracy": statistics.fmean(float(r["field_accuracy"]) for r in sel),
        "exact_record": exact / n,
        "exact_record_wilson95": wilson(exact, n),
        "completion_tokens_p50": statistics.median(int(r["completion_tokens"]) for r in sel),
        "invalid_errors": [
            f'{r["example_id"]}: {"; ".join(r["error_messages"])}'
            for r in sel
            if not r["schema_valid"]
        ],
    }


def main() -> int:
    """Print and write the paired comparison."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    args = ap.parse_args()

    table: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for line in args.jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            table.setdefault((r["model"], r["mode"]), {})[r["example_id"]] = r

    out: dict[str, Any] = {}
    for mode in sorted({m for _, m in table}):
        base, tuned = table[(args.base, mode)], table[(args.tuned, mode)]
        ids = sorted(set(base) & set(tuned))
        for label, subset in (("all", ids), ("first30", ids[:30])):
            diffs = [
                float(tuned[i]["field_accuracy"]) - float(base[i]["field_accuracy"])
                for i in subset
            ]
            out[f"{mode}/{label}"] = {
                "base": summarize(base, subset),
                "tuned": summarize(tuned, subset),
                "field_acc_diff": statistics.fmean(diffs),
                "field_acc_diff_paired_boot95": paired_boot(diffs),
                "items_tuned_better": sum(d > 0 for d in diffs),
                "items_tuned_worse": sum(d < 0 for d in diffs),
            }
    dest = args.jsonl.with_name(args.jsonl.stem + "_paired.json")
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for key, v in out.items():
        b, t = v["base"], v["tuned"]
        lo, hi = v["field_acc_diff_paired_boot95"]
        print(
            f"{key:22s} n={b['n']:3d} valid {b['schema_valid']:.1%}->{t['schema_valid']:.1%} "
            f"field {b['field_accuracy']:.1%}->{t['field_accuracy']:.1%} "
            f"(diff {v['field_acc_diff']:+.1%} [{lo:+.1%}, {hi:+.1%}]) "
            f"exact {b['exact_record']:.1%}->{t['exact_record']:.1%} "
            f"[{t['exact_record_wilson95'][0]:.1%}, {t['exact_record_wilson95'][1]:.1%}] "
            f"better/worse {v['items_tuned_better']}/{v['items_tuned_worse']} "
            f"tok p50 {b['completion_tokens_p50']}->{t['completion_tokens_p50']}"
        )
        for err in t["invalid_errors"]:
            print(f"    tuned invalid: {err}")
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
