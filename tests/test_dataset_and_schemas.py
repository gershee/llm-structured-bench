"""Offline tests for datasets, strict JSON Schemas, lenient extraction, and task scoring."""

from __future__ import annotations

import json

import pytest

from llm_bench.dataset import BENCHMARK_DATASET, dataset_sha256
from llm_bench.schemas import (
    INCIDENT_JSON_SCHEMA,
    IncidentStatus,
    RootCauseCategory,
    Severity,
    compute_list_f1,
    schema_sha256,
    score_extraction,
    validate_raw_json,
)
from llm_bench.tasks import DEFAULT_TASK, TASKS, get_task, lenient_extract_json


def test_task_registry_and_default() -> None:
    assert DEFAULT_TASK == "e2e_restaurant"
    assert set(TASKS.keys()) >= {"e2e_restaurant", "incident_synthetic"}
    with pytest.raises(KeyError):
        get_task("nonexistent_task")


def test_incident_dataset_size_uniqueness_and_perfect_self_score() -> None:
    assert len(BENCHMARK_DATASET) == 25
    task = get_task("incident_synthetic")
    assert len(task.examples) == 25
    assert task.dataset_sha256() == dataset_sha256()
    assert task.schema_sha256() == schema_sha256()

    example_ids = [ex.example_id for ex in BENCHMARK_DATASET]
    incident_ids = [ex.expected.incident_id for ex in BENCHMARK_DATASET]
    assert len(set(example_ids)) == 25
    assert len(set(incident_ids)) == 25

    for ex, task_ex in zip(BENCHMARK_DATASET, task.examples, strict=True):
        raw = ex.expected.model_dump_json()
        score = task.score(raw, task_ex.expected)
        assert score.schema_valid is True, (
            f"{ex.example_id} failed validation: {score.error_messages}"
        )
        assert score.field_accuracy == pytest.approx(1.0)
        assert score.list_f1 == pytest.approx(1.0)
        assert score.exact_record_match is True


def test_incident_dataset_enum_and_nullable_coverage() -> None:
    severities = {ex.expected.severity for ex in BENCHMARK_DATASET}
    statuses = {ex.expected.status for ex in BENCHMARK_DATASET}
    causes = {ex.expected.root_cause_category for ex in BENCHMARK_DATASET}

    assert severities == set(Severity)
    assert statuses == set(IncidentStatus)
    assert causes == set(RootCauseCategory) | {None}

    assert any(ex.expected.region is None for ex in BENCHMARK_DATASET)
    assert any(ex.expected.impact.duration_minutes is None for ex in BENCHMARK_DATASET)
    assert any(ex.expected.impact.error_rate_pct is None for ex in BENCHMARK_DATASET)
    assert any(ex.expected.ownership.incident_commander is None for ex in BENCHMARK_DATASET)
    assert any(ex.expected.ownership.escalation_team is None for ex in BENCHMARK_DATASET)
    assert any(len(ex.expected.ticket_refs) == 0 for ex in BENCHMARK_DATASET)
    assert any(ex.expected.impact.customer_impact is False for ex in BENCHMARK_DATASET)
    assert any(ex.expected.impact.customer_impact is True for ex in BENCHMARK_DATASET)


def test_deterministic_fingerprints() -> None:
    assert len(dataset_sha256()) == 64
    assert dataset_sha256() == dataset_sha256()
    assert len(schema_sha256()) == 64
    assert schema_sha256() == schema_sha256()

    e2e = get_task("e2e_restaurant")
    assert len(e2e.dataset_sha256()) == 64
    assert e2e.dataset_sha256() == get_task("e2e_restaurant").dataset_sha256()
    assert len(e2e.schema_sha256()) == 64
    assert e2e.schema_sha256() == get_task("e2e_restaurant").schema_sha256()


def test_strict_json_schema_constraints() -> None:
    assert INCIDENT_JSON_SCHEMA["additionalProperties"] is False
    assert set(INCIDENT_JSON_SCHEMA["required"]) == set(INCIDENT_JSON_SCHEMA["properties"].keys())
    defs = INCIDENT_JSON_SCHEMA.get("$defs", {})
    for obj_name in ("ImpactMetrics", "OwnershipInfo"):
        sub = defs[obj_name]
        assert sub["additionalProperties"] is False
        assert set(sub["required"]) == set(sub["properties"].keys())


def test_e2e_dataset_loads_120_unique_examples_and_self_scores_perfect() -> None:
    task = get_task("e2e_restaurant")
    assert len(task.examples) == 120
    assert len({ex.example_id for ex in task.examples}) == 120
    assert len({json.dumps(ex.expected, sort_keys=True) for ex in task.examples}) >= 115

    # Check schema uses anyOf (never type: ["string", "null"]) and is strict.
    schema = task.json_schema
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(task.field_names)
    assert len(task.field_names) == 8
    for prop_name, prop_schema in schema["properties"].items():
        if prop_name == "name":
            assert prop_schema["type"] == "string"
            assert prop_schema["minLength"] == 1
        else:
            assert "anyOf" in prop_schema
            assert "type" not in prop_schema

    for ex in task.examples:
        raw = json.dumps(ex.expected, ensure_ascii=False)
        val = task.validate(raw)
        assert val.schema_valid is True, f"{ex.example_id}: {val.error_messages}"
        score = task.score(raw, ex.expected)
        assert score.schema_valid is True
        assert score.field_accuracy == pytest.approx(1.0)
        assert score.list_f1 == pytest.approx(1.0)
        assert score.exact_record_match is True


def test_e2e_scoring_nulls_casefold_and_slot_f1() -> None:
    task = get_task("e2e_restaurant")
    gold = {
        "name": "Blue Spice",
        "eatType": "coffee shop",
        "food": None,
        "priceRange": "less than £20",
        "customerRating": None,
        "area": "city centre",
        "familyFriendly": True,
        "near": "Burger King",
    }
    # Normalization: casefold + whitespace collapse for strings; null==null is correct.
    pred_exact = {
        "name": "  blue   spice ",
        "eatType": "coffee shop",
        "food": None,
        "priceRange": "less than £20",
        "customerRating": None,
        "area": "city centre",
        "familyFriendly": True,
        "near": "BURGER   KING",
    }
    s_exact = task.score(json.dumps(pred_exact, ensure_ascii=False), gold)
    assert s_exact.schema_valid is True
    assert s_exact.field_accuracy == pytest.approx(1.0)
    assert s_exact.list_f1 == pytest.approx(1.0)
    assert s_exact.exact_record_match is True

    # Null vs value mismatch + wrong boolean + hallucinated non-null slot.
    # Gold non-null = 6 (name, eatType, priceRange, area, familyFriendly, near).
    # Pred non-null = 6 (name=ok, eatType=ok, food=hallucinated, priceRange=null(miss),
    #                    area=ok, familyFriendly=False(wrong), near=ok).
    # TP = 4 (name, eatType, area, near); P = 4/6; R = 4/6 -> F1 = 4/6.
    # Field matches: name(1), eatType(1), food(0), priceRange(0), customerRating(1 null==null),
    #                area(1), familyFriendly(0), near(1) -> 5/8.
    pred_partial = {
        "name": "Blue Spice",
        "eatType": "coffee shop",
        "food": "Italian",
        "priceRange": None,
        "customerRating": None,
        "area": "city centre",
        "familyFriendly": False,
        "near": "Burger King",
    }
    s_partial = task.score(json.dumps(pred_partial), gold)
    assert s_partial.schema_valid is True
    assert s_partial.exact_record_match is False
    assert s_partial.field_accuracy == pytest.approx(5.0 / 8.0)
    assert s_partial.list_f1 == pytest.approx(4.0 / 6.0)
    assert s_partial.per_field_scores["customerRating"] == 1.0
    assert s_partial.per_field_scores["food"] == 0.0
    assert s_partial.per_field_scores["priceRange"] == 0.0
    assert s_partial.per_field_scores["familyFriendly"] == 0.0


def test_lenient_extract_json() -> None:
    assert lenient_extract_json("") is None
    assert lenient_extract_json("no braces here") is None
    assert lenient_extract_json('{"unclosed": 1') is None

    fenced = '```json\n{"name": "Blue Spice", "area": null}\n```'
    assert lenient_extract_json(fenced) == '{"name": "Blue Spice", "area": null}'

    prose = 'Sure! Here is the JSON:\n```\n{"a": {"b": 1}, "text": "brace } inside"}\n```\nDone!'
    assert lenient_extract_json(prose) == '{"a": {"b": 1}, "text": "brace } inside"}'

    with_quotes_in_prose = 'I\'ll say "hi": {"name": "The Mill", "near": "A \\"B\\" {C}"}'
    assert lenient_extract_json(with_quotes_in_prose) == (
        '{"name": "The Mill", "near": "A \\"B\\" {C}"}'
    )


def test_validate_raw_json_rejects_fenced_and_invalid_payloads() -> None:
    ex = BENCHMARK_DATASET[0]
    fenced = f"```json\n{ex.expected.model_dump_json()}\n```"
    res_fenced = validate_raw_json(fenced)
    assert res_fenced.schema_valid is False
    assert res_fenced.error_type == "json_decode_error"

    data = ex.expected.model_dump(mode="json")
    data["unexpected_key"] = "nope"
    res_extra = validate_raw_json(json.dumps(data))
    assert res_extra.schema_valid is False
    assert res_extra.error_type == "schema_validation_error"

    bad_enum = ex.expected.model_dump(mode="json")
    bad_enum["severity"] = "critical"
    res_enum = validate_raw_json(json.dumps(bad_enum))
    assert res_enum.schema_valid is False
    assert res_enum.error_type == "schema_validation_error"

    bad_rate = ex.expected.model_dump(mode="json")
    bad_rate["impact"]["error_rate_pct"] = 140.0
    res_rate = validate_raw_json(json.dumps(bad_rate))
    assert res_rate.schema_valid is False


def test_field_normalization_tolerance_and_list_f1() -> None:
    ex = BENCHMARK_DATASET[0]
    candidate = ex.expected.model_dump(mode="json")
    candidate["incident_id"] = "  inc-4012 "
    candidate["region"] = "US-EAST-1"
    candidate["ownership"]["incident_commander"] = "@Maya.Chen"
    candidate["impact"]["error_rate_pct"] = 18.43  # within 0.05 tolerance of 18.4
    candidate["impact"]["affected_services"] = ["checkout-api", "extra-svc"]

    score = score_extraction(json.dumps(candidate), ex.expected)
    assert score.schema_valid is True
    assert score.per_field_scores["incident_id"] == 1.0
    assert score.per_field_scores["region"] == 1.0
    assert score.per_field_scores["ownership.incident_commander"] == 1.0
    assert score.per_field_scores["impact.error_rate_pct"] == 1.0
    assert score.per_field_scores["impact.affected_services"] == pytest.approx(0.5)
    assert score.exact_record_match is False
    assert score.field_accuracy == pytest.approx(11.5 / 12.0)

    assert compute_list_f1([], []) == 1.0
    assert compute_list_f1(["a"], []) == 0.0
    assert compute_list_f1(["a", "b"], ["b", "c"]) == pytest.approx(0.5)
