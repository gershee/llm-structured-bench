"""Offline tests for scripts/lookup_baseline.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.lookup_baseline import compute_baseline, predict_record

from llm_bench.tasks import get_task

REPO_ROOT = Path(__file__).resolve().parent.parent
COMMITTED_JSON = REPO_ROOT / "results" / "finetune" / "lookup_baseline.json"


def test_predict_record_handwritten_texts() -> None:
    vocab = {
        "name": ("The Mill", "The Mill Pub"),
        "eatType": ("coffee", "coffee shop", "pub", "restaurant"),
        "food": ("French", "Indian", "Italian"),
        "priceRange": ("cheap", "more than £30"),
        "customerRating": ("5 out of 5", "low"),
        "area": ("city centre", "riverside"),
        "familyFriendly": (),
        "near": ("Express by Holiday Inn", "Ranch"),
    }
    task = get_task("e2e_restaurant")

    text_positive = (
        "The Mill Pub is a coffee shop near Express by Holiday Inn in city centre "
        "serving Indian food with a price range of more than £30, 5 out of 5 customer "
        "rating, and it is kid friendly."
    )
    pred_positive = predict_record(text_positive, vocab)
    expected_positive = {
        "name": "The Mill Pub",
        "eatType": "coffee shop",
        "food": "Indian",
        "priceRange": "more than £30",
        "customerRating": "5 out of 5",
        "area": "city centre",
        "familyFriendly": True,
        "near": "Express by Holiday Inn",
    }
    assert pred_positive == expected_positive
    score_positive = task.score(json.dumps(pred_positive, ensure_ascii=False), expected_positive)
    assert score_positive.schema_valid is True
    assert score_positive.exact_record_match is True

    text_negative = "A pub serving French food in riverside. It is not family friendly."
    pred_negative = predict_record(text_negative, vocab)
    expected_negative = {
        "name": None,
        "eatType": "pub",
        "food": "French",
        "priceRange": None,
        "customerRating": None,
        "area": "riverside",
        "familyFriendly": False,
        "near": None,
    }
    assert pred_negative == expected_negative
    score_negative = task.score(json.dumps(pred_negative, ensure_ascii=False), expected_negative)
    assert score_negative.schema_valid is False
    assert score_negative.field_accuracy == pytest.approx(0.0)


def test_committed_lookup_baseline_matches_fresh_computation() -> None:
    committed = json.loads(COMMITTED_JSON.read_text(encoding="utf-8"))
    fresh = compute_baseline()
    assert committed == fresh
    assert committed["test"]["n"] == 120
    assert committed["dev"]["n"] == 200
    assert set(committed["paired_vs_lora"]) == {"prompt_only", "json_schema"}
