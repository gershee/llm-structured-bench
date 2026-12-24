"""Build the 120-example unseen-values E2E split by one-to-one value replacement.

Reads `src/llm_bench/data/e2e_restaurant_120.jsonl`, swaps `name`, `near`, and `food`
with unseen values in one regex pass, verifies every replacement, and writes
`src/llm_bench/data/e2e_unseen_120.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from llm_bench.tasks.e2e import (
    AREA_VALUES,
    CUSTOMER_RATING_VALUES,
    EAT_TYPE_VALUES,
    PRICE_RANGE_VALUES,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_JSONL = REPO_ROOT / "src" / "llm_bench" / "data" / "e2e_restaurant_120.jsonl"
DEFAULT_OUTPUT_JSONL = REPO_ROOT / "src" / "llm_bench" / "data" / "e2e_unseen_120.jsonl"

NAME_MAP: dict[str, str] = {
    "The Phoenix": "The Heron",
    "The Cricketers": "The Lamplighters",
    "The Mill": "The Forge",
    "The Vaults": "The Cellars",
    "The Punter": "The Cobbler",
    "The Wrestlers": "The Fiddlers",
    "The Waterman": "The Shepherd",
    "Blue Spice": "Red Thistle",
    "The Plough": "The Anvil",
    "Giraffe": "Pelican",
    "Zizzi": "Lumo",
    "Wildwood": "Fernhill",
    "Green Man": "Grey Fox",
    "Cotto": "Brasa",
}

NEAR_MAP: dict[str, str] = {
    "Raja Indian Cuisine": "Selam Ethiopian Kitchen",
    "Crowne Plaza Hotel": "Denholm Court Lodge",
    "Café Sicilia": "Café Madeira",
    "All Bar One": "Odd Sock Tavern",
    "Rainbow Vegetarian Café": "Meadow Vegan Café",
    "Express by Holiday Inn": "Nightcap by Linden Rooms",
    "Café Rouge": "Café Indigo",
    "Burger King": "Pretzel Baron",
    "The Bakers": "The Weavers",
    "Ranch": "Quarry",
}

FOOD_MAP: dict[str, str] = {
    "Chinese": "Thai",
    "English": "Irish",
    "Fast food": "Street food",
    "French": "Belgian",
    "Indian": "Ethiopian",
    "Italian": "Austrian",
    "Japanese": "Korean",
}

FIELD_MAPS: dict[str, dict[str, str]] = {
    "name": NAME_MAP,
    "near": NEAR_MAP,
    "food": FOOD_MAP,
}

_ALL_OLD_TO_NEW: dict[str, str] = {**NAME_MAP, **NEAR_MAP, **FOOD_MAP}
_LOOKUP_BY_CF: dict[str, str] = {old.casefold(): new for old, new in _ALL_OLD_TO_NEW.items()}
_ORDERED_OLD: tuple[str, ...] = tuple(
    sorted(_ALL_OLD_TO_NEW, key=lambda value: (-len(value), value))
)
_SWAP_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(old) for old in _ORDERED_OLD) + r")(?!\w)",
    re.IGNORECASE,
)


def check_no_label_clash() -> None:
    """Reject new values that contain a label, e.g. "low" inside a landmark called "Marlow"."""
    labels = (*EAT_TYPE_VALUES, *PRICE_RANGE_VALUES, *CUSTOMER_RATING_VALUES, *AREA_VALUES)
    for new in _ALL_OLD_TO_NEW.values():
        for label in labels:
            if label.casefold() in new.casefold():
                raise ValueError(f"New value {new!r} contains the label {label!r}")


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def swap_text(raw_text: str) -> str:
    """Swap all mapped name, near, and food values in one case-insensitive regex pass."""

    def _replace(match: re.Match[str]) -> str:
        matched = match.group(0)
        replacement = _LOOKUP_BY_CF[matched.casefold()]
        if matched[0].islower():
            replacement = replacement[0].lower() + replacement[1:]
        return replacement

    return _SWAP_RE.sub(_replace, raw_text)


def transform_row(row: dict[str, Any]) -> dict[str, Any]:
    """Transform one e2e_restaurant row into an e2e_unseen row with strict checks."""
    source_id = str(row["example_id"])
    if not source_id.startswith("e2e-"):
        raise ValueError(f"Unexpected source example_id: {source_id!r}")
    new_id = f"e2e-unseen-{source_id.removeprefix('e2e-')}"

    old_expected = dict(row["expected"])
    new_expected = dict(old_expected)
    for field, mapping in FIELD_MAPS.items():
        val = old_expected.get(field)
        if val is None:
            continue
        if val not in mapping:
            raise ValueError(f"{source_id}: unmapped {field} value {val!r}")
        new_expected[field] = mapping[val]

    new_text = swap_text(str(row["raw_text"]))
    new_text_cf = new_text.casefold()
    for field in FIELD_MAPS:
        new_val = new_expected.get(field)
        if isinstance(new_val, str) and new_val.casefold() not in new_text_cf:
            raise ValueError(
                f"{source_id}: mapped {field}={new_val!r} not found in swapped text: {new_text!r}"
            )

    leftover = _SWAP_RE.search(new_text)
    if leftover is not None:
        raise ValueError(
            f"{source_id}: old value {leftover.group(0)!r} remained in text: {new_text!r}"
        )

    return {
        "example_id": new_id,
        "source_example_id": source_id,
        "source_format": "e2e_cleaned_test_unseen_values",
        "raw_text": new_text,
        "expected": new_expected,
    }


def build_unseen_split(
    source_jsonl: Path = DEFAULT_SOURCE_JSONL,
    output_jsonl: Path = DEFAULT_OUTPUT_JSONL,
) -> int:
    """Read e2e_restaurant_120.jsonl, swap open fields, and write e2e_unseen_120.jsonl."""
    check_no_label_clash()
    source_rows = [
        json.loads(line)
        for line in source_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [transform_row(row) for row in source_rows]
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in rows]
    output_jsonl.write_text("".join(lines), encoding="utf-8")
    out_sha = sha256_file(output_jsonl)
    print(f"Wrote {len(rows)} examples to {output_jsonl} (sha256: {out_sha})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for building the unseen-values E2E split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_JSONL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSONL)
    args = parser.parse_args(argv)
    return build_unseen_split(source_jsonl=args.source, output_jsonl=args.output)


if __name__ == "__main__":
    raise SystemExit(main())
