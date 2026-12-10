"""Offline tests for the golden dataset, strict JSON Schema, and field-level scorer."""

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


def test_dataset_size_uniqueness_and_perfect_self_score() -> None:
    assert len(BENCHMARK_DATASET) == 25
    example_ids = [ex.example_id for ex in BENCHMARK_DATASET]
    incident_ids = [ex.expected.incident_id for ex in BENCHMARK_DATASET]
    assert len(set(example_ids)) == 25
    assert len(set(incident_ids)) == 25

    for ex in BENCHMARK_DATASET:
        raw = ex.expected.model_dump_json()
        score = score_extraction(raw, ex.expected)
        assert score.schema_valid is True, (
            f"{ex.example_id} failed validation: {score.error_messages}"
        )
        assert score.field_accuracy == pytest.approx(1.0)
        assert score.list_f1 == pytest.approx(1.0)
        assert score.exact_record_match is True


def test_dataset_enum_and_nullable_coverage() -> None:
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


def test_strict_json_schema_constraints() -> None:
    assert INCIDENT_JSON_SCHEMA["additionalProperties"] is False
    assert set(INCIDENT_JSON_SCHEMA["required"]) == set(INCIDENT_JSON_SCHEMA["properties"].keys())
    defs = INCIDENT_JSON_SCHEMA.get("$defs", {})
    for obj_name in ("ImpactMetrics", "OwnershipInfo"):
        sub = defs[obj_name]
        assert sub["additionalProperties"] is False
        assert set(sub["required"]) == set(sub["properties"].keys())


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
    # 1/2 overlap -> F1 = 0.5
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
