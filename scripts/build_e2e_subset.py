"""Deterministically build the 120-example Cleaned E2E restaurant extraction subset.

Reads `data/raw/test-fixed.csv` (from tuetschek/e2e-cleaning @ 164acdf), verifies its
SHA-256 checksum, samples 120 unique meaning representations (MRs) with a fixed seed,
picks one human reference per MR, and writes `src/llm_bench/data/e2e_restaurant_120.jsonl`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

EXPECTED_RAW_SHA256 = "99b43c2769a09d62fc5d37dcffaa59d4092bcffdc611f226258681df61269b17"
SAMPLE_SIZE = 120
SAMPLE_SEED = 20261210

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_CSV = REPO_ROOT / "data" / "raw" / "test-fixed.csv"
DEFAULT_OUTPUT_JSONL = REPO_ROOT / "src" / "llm_bench" / "data" / "e2e_restaurant_120.jsonl"

_MR_PAIR_RE = re.compile(r"([A-Za-z][A-Za-z ]*?)\[([^\]]*)\]")

_KEY_MAP: dict[str, str] = {
    "name": "name",
    "eatType": "eatType",
    "food": "food",
    "priceRange": "priceRange",
    "customer rating": "customerRating",
    "area": "area",
    "familyFriendly": "familyFriendly",
    "near": "near",
}

_ALL_KEYS: tuple[str, ...] = (
    "name",
    "eatType",
    "food",
    "priceRange",
    "customerRating",
    "area",
    "familyFriendly",
    "near",
)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_mr(mr: str) -> dict[str, Any]:
    """Parse an E2E meaning representation string into the 8-key target JSON object."""
    record: dict[str, Any] = dict.fromkeys(_ALL_KEYS, None)
    matches = list(_MR_PAIR_RE.finditer(mr))
    if not matches:
        raise ValueError(f"Failed to parse any MR attributes from: {mr!r}")

    reconstructed = ", ".join(f"{m.group(1).strip()}[{m.group(2)}]" for m in matches)
    if reconstructed != mr.strip():
        raise ValueError(f"Incomplete MR parse: got {reconstructed!r} vs raw {mr!r}")

    for match in matches:
        raw_key = match.group(1).strip()
        raw_val = match.group(2).strip()
        if raw_key not in _KEY_MAP:
            raise ValueError(f"Unknown E2E MR attribute key: {raw_key!r} in {mr!r}")
        target_key = _KEY_MAP[raw_key]
        if target_key == "familyFriendly":
            if raw_val == "yes":
                record[target_key] = True
            elif raw_val == "no":
                record[target_key] = False
            else:
                raise ValueError(f"Unexpected familyFriendly value: {raw_val!r}")
        else:
            record[target_key] = raw_val

    if not isinstance(record["name"], str) or not record["name"]:
        raise ValueError(f"Missing required 'name' attribute in MR: {mr!r}")

    return record


def build_subset(
    raw_csv: Path = DEFAULT_RAW_CSV,
    output_jsonl: Path = DEFAULT_OUTPUT_JSONL,
) -> int:
    """Verify raw CSV checksum and emit the deterministic 120-example JSONL subset."""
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

    refs_by_mr: dict[str, list[str]] = {}
    with raw_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mr = row["mr"].strip()
            ref = row["ref"].strip()
            refs_by_mr.setdefault(mr, []).append(ref)

    sorted_mrs = sorted(refs_by_mr.keys())
    if len(sorted_mrs) < SAMPLE_SIZE:
        print(
            f"Error: only {len(sorted_mrs)} unique MRs found, need {SAMPLE_SIZE}",
            file=sys.stderr,
        )
        return 1

    rng = random.Random(SAMPLE_SEED)
    sampled_mrs = rng.sample(sorted_mrs, SAMPLE_SIZE)

    rows: list[dict[str, Any]] = []
    for idx, mr in enumerate(sampled_mrs, start=1):
        ref = rng.choice(refs_by_mr[mr])
        rows.append(
            {
                "example_id": f"e2e-{idx:03d}",
                "source_format": "e2e_cleaned_test",
                "raw_text": ref,
                "expected": parse_mr(mr),
                "source_mr": mr,
            }
        )

    rows.sort(key=lambda item: str(item["example_id"]))

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in rows]
    output_jsonl.write_text("".join(lines), encoding="utf-8")
    out_sha = sha256_file(output_jsonl)
    print(f"Wrote {len(rows)} examples to {output_jsonl} (sha256: {out_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(build_subset())
