"""Offline tests for the e2e_unseen split, task, rules baseline, and scoring."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from scripts.build_e2e_unseen import FOOD_MAP, NAME_MAP, NEAR_MAP, build_unseen_split
from scripts.rules_baseline import predict_rules
from scripts.score_unseen import compute_unseen_report

from llm_bench.tasks import get_task
from llm_bench.tasks.e2e_unseen import E2E_UNSEEN_FOOD_VALUES

REPO_ROOT = Path(__file__).resolve().parent.parent
SEEN_JSONL = REPO_ROOT / "src" / "llm_bench" / "data" / "e2e_restaurant_120.jsonl"
UNSEEN_JSONL = REPO_ROOT / "src" / "llm_bench" / "data" / "e2e_unseen_120.jsonl"
TRAIN_JSONL = REPO_ROOT / "data" / "finetune" / "e2e_train.jsonl"
DEV_JSONL = REPO_ROOT / "data" / "finetune" / "e2e_dev.jsonl"
COMMITTED_REPORT = REPO_ROOT / "results" / "unseen" / "unseen_values.json"

PINNED_E2E_DATASET_SHA256 = "022f4ea62f52aa6655cd6566b49f918be87db30d5bf49354104a67244da32a71"
PINNED_E2E_SCHEMA_SHA256 = "59fcb5cb2635ffa216451bcfb20056613a9fab14557530a57031c1e4bb748515"

_SWAPPED_FIELDS = ("name", "near", "food")
_LABEL_FIELDS = ("eatType", "priceRange", "customerRating", "area", "familyFriendly")
_IGNORED_WORDS = frozenset({"the", "café", "by", "food"})
_WORD_RE = re.compile(r"[^\W\d_]+")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).casefold()


def _words(value: str) -> set[str]:
    return {w.casefold() for w in _WORD_RE.findall(value)}


def _find_overlaps(
    items: list[dict[str, Any]],
    ref_rows: list[dict[str, Any]],
) -> dict[str, list[str]]:
    all_ref_values: set[str] = set()
    ref_swapped_words: set[str] = set()
    ref_texts_cf: list[str] = []

    for row in ref_rows:
        ref_texts_cf.append(str(row["raw_text"]).casefold())
        expected = row["expected"]
        for val in expected.values():
            if isinstance(val, str):
                all_ref_values.add(_norm(val))
        for field in _SWAPPED_FIELDS:
            val = expected.get(field)
            if isinstance(val, str):
                ref_swapped_words.update(_words(val))

    overlaps: dict[str, list[str]] = {}
    for row in items:
        reasons: list[str] = []
        for field in _SWAPPED_FIELDS:
            val = row["expected"].get(field)
            if not isinstance(val, str):
                continue
            val_norm = _norm(val)
            val_cf = val.casefold()
            if val_norm in all_ref_values:
                reasons.append(f"{field}={val!r} equals a train/dev field value")
            if any(val_cf in text for text in ref_texts_cf):
                reasons.append(f"{field}={val!r} occurs in a train/dev raw_text")
            distinctive = _words(val) - _IGNORED_WORDS
            hit_words = sorted(distinctive & ref_swapped_words)
            if hit_words:
                reasons.append(f"{field}={val!r} shares words {hit_words}")
        if reasons:
            overlaps[str(row["example_id"])] = reasons
    return overlaps


def test_no_overlap_with_train_and_dev_and_helper_has_teeth() -> None:
    train_rows = _load_jsonl(TRAIN_JSONL)
    dev_rows = _load_jsonl(DEV_JSONL)
    assert len(train_rows) == 2000
    assert len(dev_rows) == 200
    ref_rows = train_rows + dev_rows

    unseen_rows = _load_jsonl(UNSEEN_JSONL)
    orig_rows = _load_jsonl(SEEN_JSONL)
    assert len(unseen_rows) == 120
    assert len(orig_rows) == 120

    assert _find_overlaps(unseen_rows, ref_rows) == {}
    orig_overlaps = _find_overlaps(orig_rows, ref_rows)
    assert len(orig_overlaps) == 120


def test_label_fields_unchanged_and_undo_swap_recovers_original_text() -> None:
    orig_by_id = {str(r["example_id"]): r for r in _load_jsonl(SEEN_JSONL)}
    unseen_rows = _load_jsonl(UNSEEN_JSONL)

    new_to_old = {
        new.casefold(): old
        for mapping in (NAME_MAP, NEAR_MAP, FOOD_MAP)
        for old, new in mapping.items()
    }
    ordered_new = sorted(new_to_old, key=lambda s: (-len(s), s))
    reverse_re = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(s) for s in ordered_new) + r")(?!\w)",
        re.IGNORECASE,
    )

    for row in unseen_rows:
        src = orig_by_id[str(row["source_example_id"])]
        for field in _LABEL_FIELDS:
            assert row["expected"][field] == src["expected"][field]
        undone = reverse_re.sub(lambda m: new_to_old[m.group(0).casefold()], str(row["raw_text"]))
        assert undone.casefold() == str(src["raw_text"]).casefold()


def test_committed_split_matches_fresh_build_byte_for_byte(tmp_path: Path) -> None:
    rebuilt = tmp_path / "e2e_unseen_120.jsonl"
    assert build_unseen_split(source_jsonl=SEEN_JSONL, output_jsonl=rebuilt) == 0
    assert rebuilt.read_bytes() == UNSEEN_JSONL.read_bytes()


def test_e2e_restaurant_pinned_shas_and_e2e_unseen_food_validation() -> None:
    seen_task = get_task("e2e_restaurant")
    unseen_task = get_task("e2e_unseen")

    assert seen_task.dataset_sha256() == PINNED_E2E_DATASET_SHA256
    assert seen_task.schema_sha256() == PINNED_E2E_SCHEMA_SHA256

    record = {
        "name": "The Heron",
        "eatType": "restaurant",
        "food": "Ethiopian",
        "priceRange": "moderate",
        "customerRating": "5 out of 5",
        "area": "riverside",
        "familyFriendly": True,
        "near": "Café Indigo",
    }
    raw = json.dumps(record, ensure_ascii=False)
    assert unseen_task.validate(raw).schema_valid is True
    seen_val = seen_task.validate(raw)
    assert seen_val.schema_valid is False
    assert seen_val.error_type == "schema_validation_error"

    for ex in unseen_task.examples:
        sc = unseen_task.score(json.dumps(ex.expected, ensure_ascii=False), ex.expected)
        assert sc.schema_valid is True
        assert sc.exact_record_match is True


def test_label_scores_do_not_move_between_splits() -> None:
    lookup = json.loads(COMMITTED_REPORT.read_text(encoding="utf-8"))["baselines"]["lookup_named"]
    for field in _LABEL_FIELDS:
        seen = lookup["seen"]["per_field_accuracy"][field]
        assert lookup["unseen"]["per_field_accuracy"][field] == seen


def test_e2e_unseen_prompt_lists_all_14_foods() -> None:
    unseen_task = get_task("e2e_unseen")
    assert len(E2E_UNSEEN_FOOD_VALUES) == 14
    for food in E2E_UNSEEN_FOOD_VALUES:
        assert f'"{food}"' in unseen_task.system_prompt


def test_committed_unseen_report_matches_fresh_and_models_not_run() -> None:
    committed = json.loads(COMMITTED_REPORT.read_text(encoding="utf-8"))
    fresh = compute_unseen_report()
    assert committed == fresh
    assert len(committed["models"]) > 0
    for row in committed["models"]:
        assert row["unseen"] is None
        assert row["status"] == "not_run"


def test_score_unseen_rejects_wrong_task_incomplete_ids_and_scores_perfect_jsonl(
    tmp_path: Path,
) -> None:
    unseen_task = get_task("e2e_unseen")

    wrong_task_path = tmp_path / "wrong_task.jsonl"
    wrong_task_path.write_text(
        json.dumps(
            {
                "task": "e2e_restaurant",
                "model": "m",
                "mode": "json_schema",
                "example_id": unseen_task.examples[0].example_id,
                "raw_output": json.dumps(unseen_task.examples[0].expected),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="e2e_unseen"):
        compute_unseen_report(unseen_jsonls=[wrong_task_path])

    failed_path = tmp_path / "failed.jsonl"
    failed_path.write_text(
        json.dumps({"task": "e2e_unseen", "error_type": "transport_error"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="failed request"):
        compute_unseen_report(unseen_jsonls=[failed_path])

    incomplete_path = tmp_path / "incomplete.jsonl"
    incomplete_rows = [
        {
            "task": "e2e_unseen",
            "model": "m",
            "mode": "json_schema",
            "example_id": ex.example_id,
            "raw_output": json.dumps(ex.expected, ensure_ascii=False),
        }
        for ex in unseen_task.examples[:-1]
    ]
    incomplete_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in incomplete_rows),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incomplete"):
        compute_unseen_report(unseen_jsonls=[incomplete_path])

    perfect_path = tmp_path / "perfect.jsonl"
    perfect_rows = [
        {
            "task": "e2e_unseen",
            "model": "e2e-qwen0.5b-lora",
            "mode": "json_schema",
            "example_id": ex.example_id,
            "raw_output": json.dumps(ex.expected, ensure_ascii=False),
        }
        for ex in unseen_task.examples
    ]
    perfect_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in perfect_rows),
        encoding="utf-8",
    )
    report = compute_unseen_report(unseen_jsonls=[perfect_path])
    key = "e2e-qwen0.5b-lora/json_schema"
    model_row = next(r for r in report["models"] if r["key"] == key)
    assert model_row["status"] == "scored"
    assert model_row["unseen"]["schema_valid_rate"] == pytest.approx(1.0)
    assert model_row["unseen"]["field_accuracy_mean"] == pytest.approx(1.0)
    assert model_row["unseen"]["swapped_value_accuracy_mean"] == pytest.approx(1.0)
    assert model_row["unseen"]["exact_match_rate"] == pytest.approx(1.0)
    assert key in report["paired_diffs"]["unseen_minus_seen"]
    assert key in report["paired_diffs"]["unseen_model_minus_rules"]
    assert key in report["paired_diffs"]["unseen_model_minus_lookup_named"]


def test_predict_rules_handwritten_invented_venues() -> None:
    unseen_task = get_task("e2e_unseen")
    combined_corpus = (
        SEEN_JSONL.read_text(encoding="utf-8") + UNSEEN_JSONL.read_text(encoding="utf-8")
    ).casefold()
    for invented in (
        "Copper Kettle",
        "Silver Birch Hall",
        "Velvet Owl",
        "Lantern by Harbor Quay",
    ):
        assert invented.casefold() not in combined_corpus

    text_a = (
        "Copper Kettle is a pub in riverside near Silver Birch Hall serving Korean food "
        "for less than £20. It has a 5 out of 5 customer rating and is kid friendly."
    )
    pred_a = predict_rules(text_a, unseen_task.json_schema)
    assert pred_a == {
        "name": "Copper Kettle",
        "eatType": "pub",
        "food": "Korean",
        "priceRange": "less than £20",
        "customerRating": "5 out of 5",
        "area": "riverside",
        "familyFriendly": True,
        "near": "Silver Birch Hall",
    }

    text_b = (
        "Located in city centre close to the Lantern by Harbor Quay, Velvet Owl is a "
        "moderately priced coffee shop offering street food. It has low ratings and is "
        "not family friendly."
    )
    pred_b = predict_rules(text_b, unseen_task.json_schema)
    assert pred_b == {
        "name": "Velvet Owl",
        "eatType": "coffee shop",
        "food": "Street food",
        "priceRange": "moderate",
        "customerRating": "low",
        "area": "city centre",
        "familyFriendly": False,
        "near": "Lantern by Harbor Quay",
    }
