"""Deterministically build leak-free E2E restaurant LoRA train and dev splits.

Reads `data/raw/train-fixed.no-ol.csv`, verifies its SHA-256 checksum, filters out any
meaning representations, parsed records, or normalized reference texts overlapping the
120-example test subset, and writes deterministic train/dev JSONL files plus a manifest.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_e2e_subset import parse_mr, sha256_file  # noqa: E402

EXPECTED_RAW_SHA256 = "12a4f59ec85ddd2586244aaf166f65d1b8cd468b6227e6620108baf118d5b325"
SPLIT_SEED = 20261211
SOURCE_FORMAT = "e2e_cleaned_train_no_ol"

DEFAULT_RAW_CSV = REPO_ROOT / "data" / "raw" / "train-fixed.no-ol.csv"
DEFAULT_TEST_JSONL = REPO_ROOT / "src" / "llm_bench" / "data" / "e2e_restaurant_120.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "finetune"

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Collapse internal whitespace, strip, and casefold a reference string."""
    return _WHITESPACE_RE.sub(" ", text.strip()).casefold()


def canonical_record_json(record: dict[str, Any]) -> str:
    """Return a canonical sort-keys JSON representation of a parsed E2E record."""
    return json.dumps(record, sort_keys=True, ensure_ascii=False)


def load_test_filters(test_jsonl: Path) -> tuple[set[str], set[str], set[str], int]:
    """Load test MRs, canonical parsed records, and normalized reference texts."""
    test_mrs: set[str] = set()
    test_records: set[str] = set()
    test_norm_texts: set[str] = set()
    count = 0

    with test_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            count += 1
            source_mr = str(row["source_mr"]).strip()
            raw_text = str(row["raw_text"]).strip()
            expected = dict(row["expected"])
            test_mrs.add(source_mr)
            test_records.add(canonical_record_json(expected))
            test_norm_texts.add(normalize_text(raw_text))

    return test_mrs, test_records, test_norm_texts, count


def build_split_rows(
    mrs: Sequence[str],
    kept_by_mr: dict[str, tuple[dict[str, Any], list[str]]],
    rng: random.Random,
    id_prefix: str,
) -> list[dict[str, Any]]:
    """Sample one reference per MR and format JSONL output rows."""
    rows: list[dict[str, Any]] = []
    for idx, mr in enumerate(mrs, start=1):
        expected, refs = kept_by_mr[mr]
        chosen_ref = rng.choice(refs)
        rows.append(
            {
                "example_id": f"{id_prefix}-{idx:04d}",
                "raw_text": chosen_ref,
                "expected": expected,
                "source_mr": mr,
                "source_format": SOURCE_FORMAT,
            }
        )
    return rows


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> str:
    """Write rows as canonical JSONL and return the file SHA-256 hex digest."""
    lines = [json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows]
    path.write_text("".join(lines), encoding="utf-8")
    return sha256_file(path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building the E2E LoRA train/dev splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=DEFAULT_RAW_CSV,
        help="Path to Cleaned E2E train-fixed.no-ol.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory to write e2e_train.jsonl, e2e_dev.jsonl, and split_manifest.json.",
    )
    parser.add_argument(
        "--n-train",
        type=int,
        default=2000,
        help="Number of unique MRs to sample for training (default: 2000).",
    )
    parser.add_argument(
        "--n-dev",
        type=int,
        default=200,
        help="Number of unique MRs to sample for development (default: 200).",
    )
    return parser.parse_args(argv)


def build_splits(
    raw_csv: Path,
    out_dir: Path,
    n_train: int,
    n_dev: int,
    test_jsonl: Path = DEFAULT_TEST_JSONL,
) -> int:
    """Validate input, filter test leakage, sample train/dev splits, and write outputs."""
    if not raw_csv.exists():
        print(f"Error: raw CSV not found at {raw_csv}", file=sys.stderr)
        return 1

    actual_sha = sha256_file(raw_csv)
    if actual_sha != EXPECTED_RAW_SHA256:
        print(
            f"Error: SHA-256 mismatch for {raw_csv}\n"
            f"  expected: {EXPECTED_RAW_SHA256}\n"
            f"  actual:   {actual_sha}",
            file=sys.stderr,
        )
        return 1

    if not test_jsonl.exists():
        print(f"Error: test JSONL not found at {test_jsonl}", file=sys.stderr)
        return 1

    test_mrs, test_records, test_norm_texts, n_test = load_test_filters(test_jsonl)

    refs_by_mr: dict[str, list[str]] = {}
    raw_row_count = 0
    with raw_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_row_count += 1
            mr = row["mr"].strip()
            ref = row["ref"].strip()
            refs_by_mr.setdefault(mr, []).append(ref)

    drop_counts: dict[str, int] = {
        "mr_exact_test_match": 0,
        "mr_parsed_record_test_match": 0,
        "mr_unparseable": 0,
        "ref_text_test_match_rows": 0,
        "mr_empty_after_ref_drop": 0,
    }
    kept_by_mr: dict[str, tuple[dict[str, Any], list[str]]] = {}

    for mr, refs in refs_by_mr.items():
        if mr in test_mrs:
            drop_counts["mr_exact_test_match"] += 1
            continue

        try:
            parsed = parse_mr(mr)
        except ValueError:
            drop_counts["mr_unparseable"] += 1
            continue

        if canonical_record_json(parsed) in test_records:
            drop_counts["mr_parsed_record_test_match"] += 1
            continue

        kept_refs = [ref for ref in refs if normalize_text(ref) not in test_norm_texts]
        dropped_refs = len(refs) - len(kept_refs)
        drop_counts["ref_text_test_match_rows"] += dropped_refs
        if not kept_refs:
            drop_counts["mr_empty_after_ref_drop"] += 1
            continue

        kept_by_mr[mr] = (parsed, kept_refs)

    remaining_mrs = sorted(kept_by_mr.keys())
    required_mrs = n_dev + n_train
    if len(remaining_mrs) < required_mrs:
        print(
            f"Error: only {len(remaining_mrs)} unique MRs remain after filtering, "
            f"need {required_mrs} ({n_dev} dev + {n_train} train).",
            file=sys.stderr,
        )
        return 1

    rng = random.Random(SPLIT_SEED)
    rng.shuffle(remaining_mrs)

    dev_mrs = remaining_mrs[:n_dev]
    train_mrs = remaining_mrs[n_dev : n_dev + n_train]
    assert set(train_mrs).isdisjoint(set(dev_mrs)), "Train and dev MR sets must be disjoint."

    dev_rows = build_split_rows(dev_mrs, kept_by_mr, rng, id_prefix="e2e-dev")
    train_rows = build_split_rows(train_mrs, kept_by_mr, rng, id_prefix="e2e-train")

    train_mr_set = {str(r["source_mr"]) for r in train_rows}
    dev_mr_set = {str(r["source_mr"]) for r in dev_rows}
    train_rec_set = {canonical_record_json(dict(r["expected"])) for r in train_rows}
    dev_rec_set = {canonical_record_json(dict(r["expected"])) for r in dev_rows}
    train_text_set = {normalize_text(str(r["raw_text"])) for r in train_rows}
    dev_text_set = {normalize_text(str(r["raw_text"])) for r in dev_rows}

    leakage_checks: dict[str, int] = {
        "train_vs_dev_mr_overlap": len(train_mr_set & dev_mr_set),
        "train_vs_test_mr_overlap": len(train_mr_set & test_mrs),
        "dev_vs_test_mr_overlap": len(dev_mr_set & test_mrs),
        "train_vs_test_parsed_record_overlap": len(train_rec_set & test_records),
        "dev_vs_test_parsed_record_overlap": len(dev_rec_set & test_records),
        "train_vs_test_norm_text_overlap": len(train_text_set & test_norm_texts),
        "dev_vs_test_norm_text_overlap": len(dev_text_set & test_norm_texts),
    }
    for check_name, overlap in leakage_checks.items():
        assert overlap == 0, f"Leakage check failed: {check_name}={overlap}"

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "e2e_train.jsonl"
    dev_path = out_dir / "e2e_dev.jsonl"
    manifest_path = out_dir / "split_manifest.json"

    train_sha = write_jsonl(train_path, train_rows)
    dev_sha = write_jsonl(dev_path, dev_rows)

    try:
        source_file_label = str(raw_csv.resolve().relative_to(REPO_ROOT))
    except ValueError:
        source_file_label = str(raw_csv)

    manifest: dict[str, Any] = {
        "source_file": source_file_label,
        "source_sha256": actual_sha,
        "seed": SPLIT_SEED,
        "counts": {
            "raw_rows": raw_row_count,
            "raw_unique_mrs": len(refs_by_mr),
            "remaining_unique_mrs": len(remaining_mrs),
            "n_train": len(train_rows),
            "n_dev": len(dev_rows),
            "n_test": n_test,
        },
        "drop_counts": drop_counts,
        "output_sha256s": {
            "e2e_train.jsonl": train_sha,
            "e2e_dev.jsonl": dev_sha,
        },
        "leakage_checks": leakage_checks,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"Built E2E LoRA splits from {source_file_label} (seed={SPLIT_SEED}):\n"
        f"  raw rows: {raw_row_count} ({len(refs_by_mr)} unique MRs) -> "
        f"{len(remaining_mrs)} eligible unique MRs\n"
        f"  drops: {json.dumps(drop_counts, sort_keys=True)}\n"
        f"  train: {len(train_rows)} -> {train_path} (sha256: {train_sha})\n"
        f"  dev:   {len(dev_rows)} -> {dev_path} (sha256: {dev_sha})\n"
        f"  manifest: {manifest_path} (all leakage checks = 0)"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for CLI execution."""
    args = parse_args(argv)
    return build_splits(
        raw_csv=args.raw_csv,
        out_dir=args.out_dir,
        n_train=args.n_train,
        n_dev=args.n_dev,
    )


if __name__ == "__main__":
    raise SystemExit(main())
