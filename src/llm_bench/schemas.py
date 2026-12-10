"""Strict Pydantic v2 schemas, JSON Schema export, and field-level accuracy scoring."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Severity(StrEnum):
    """Production incident severity tier."""

    SEV1 = "sev1"
    SEV2 = "sev2"
    SEV3 = "sev3"
    SEV4 = "sev4"


class IncidentStatus(StrEnum):
    """Current lifecycle status of an incident."""

    INVESTIGATING = "investigating"
    IDENTIFIED = "identified"
    MITIGATED = "mitigated"
    RESOLVED = "resolved"


class RootCauseCategory(StrEnum):
    """Coarse-grained technical category for the incident trigger."""

    DEPLOYMENT = "deployment"
    CONFIG_CHANGE = "config_change"
    DEPENDENCY_OUTAGE = "dependency_outage"
    CAPACITY_EXHAUSTION = "capacity_exhaustion"
    DATABASE = "database"
    NETWORK = "network"
    SECURITY = "security"


class ImpactMetrics(BaseModel):
    """Customer and service impact measurements extracted from an incident report."""

    model_config = ConfigDict(extra="forbid")

    affected_services: list[str] = Field(
        description="Lowercase canonical names of impacted services mentioned in the report.",
    )
    customer_impact: bool = Field(
        description="Whether end users or external customers experienced noticeable impact.",
    )
    duration_minutes: int | None = Field(
        default=None,
        ge=0,
        description="Total incident duration in integer minutes if stated, otherwise null.",
    )
    error_rate_pct: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Reported error rate percentage (0 to 100) if stated, otherwise null.",
    )


class OwnershipInfo(BaseModel):
    """Incident command and escalation ownership metadata."""

    model_config = ConfigDict(extra="forbid")

    incident_commander: str | None = Field(
        default=None,
        description="Name or handle of the incident commander if assigned, otherwise null.",
    )
    escalation_team: str | None = Field(
        default=None,
        description="Owning or paged engineering team name if mentioned, otherwise null.",
    )


class IncidentRecord(BaseModel):
    """Structured production incident extraction target schema."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(
        min_length=1,
        description="Canonical incident identifier such as INC-4021.",
    )
    severity: Severity = Field(
        description="Incident severity level: sev1, sev2, sev3, or sev4.",
    )
    status: IncidentStatus = Field(
        description="Latest status: investigating, identified, mitigated, or resolved.",
    )
    region: str | None = Field(
        default=None,
        description="Cloud region or scope (e.g. us-east-1, eu-west-1, global) or null.",
    )
    root_cause_category: RootCauseCategory | None = Field(
        default=None,
        description="Root cause category if known, otherwise null.",
    )
    impact: ImpactMetrics = Field(
        description="Nested service and customer impact details.",
    )
    ownership: OwnershipInfo = Field(
        description="Nested incident commander and team ownership details.",
    )
    ticket_refs: list[str] = Field(
        description="Referenced issue or pull-request IDs (e.g. JIRA-104, PR-981), or empty list.",
    )


def _enforce_strict_object_schema(node: Any) -> Any:
    """Recursively enforce OpenAI strict-compatible object constraints on a JSON Schema."""
    if isinstance(node, dict):
        result = {k: _enforce_strict_object_schema(v) for k, v in node.items()}
        if result.get("type") == "object" and "properties" in result:
            result["additionalProperties"] = False
            props = result["properties"]
            if isinstance(props, dict):
                result["required"] = list(props.keys())
                for prop_schema in props.values():
                    if isinstance(prop_schema, dict):
                        prop_schema.pop("default", None)
        return result
    if isinstance(node, list):
        return [_enforce_strict_object_schema(item) for item in node]
    return node


def build_strict_json_schema() -> dict[str, Any]:
    """Export an OpenAI/vLLM/Ollama strict-compatible Draft 2020-12 JSON Schema."""
    raw_schema = IncidentRecord.model_json_schema()
    strict_schema: dict[str, Any] = _enforce_strict_object_schema(copy.deepcopy(raw_schema))
    strict_schema.setdefault("$schema", "https://json-schema.org/draft/2020-12/schema")
    return strict_schema


INCIDENT_JSON_SCHEMA: dict[str, Any] = build_strict_json_schema()
_JSON_SCHEMA_VALIDATOR = Draft202012Validator(INCIDENT_JSON_SCHEMA)

SCORED_FIELD_NAMES: tuple[str, ...] = (
    "incident_id",
    "severity",
    "status",
    "region",
    "root_cause_category",
    "impact.affected_services",
    "impact.customer_impact",
    "impact.duration_minutes",
    "impact.error_rate_pct",
    "ownership.incident_commander",
    "ownership.escalation_team",
    "ticket_refs",
)


def schema_sha256() -> str:
    """Return a deterministic SHA-256 hex digest of the target JSON Schema."""
    canonical = json.dumps(INCIDENT_JSON_SCHEMA, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ValidationResult:
    """Result of parsing and validating raw model output against the target schema."""

    schema_valid: bool
    parsed_record: IncidentRecord | None
    parsed_dict: dict[str, Any] | None
    error_type: str | None
    error_messages: list[str]


@dataclass(frozen=True)
class ExtractionScore:
    """Per-example validation and field-level extraction score."""

    schema_valid: bool
    error_type: str | None
    error_messages: list[str]
    field_accuracy: float
    list_f1: float
    exact_record_match: bool
    per_field_scores: dict[str, float]
    parsed_output: dict[str, Any] | None


def validate_raw_json(raw_text: str) -> ValidationResult:
    """Strictly parse raw text as JSON and validate against JSON Schema and Pydantic v2."""
    stripped = raw_text.strip()
    if not stripped:
        return ValidationResult(
            schema_valid=False,
            parsed_record=None,
            parsed_dict=None,
            error_type="json_decode_error",
            error_messages=["Empty response; expected a single JSON object."],
        )

    try:
        parsed_obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return ValidationResult(
            schema_valid=False,
            parsed_record=None,
            parsed_dict=None,
            error_type="json_decode_error",
            error_messages=[f"JSON parse error at line {exc.lineno}, col {exc.colno}: {exc.msg}"],
        )

    if not isinstance(parsed_obj, dict):
        return ValidationResult(
            schema_valid=False,
            parsed_record=None,
            parsed_dict=None,
            error_type="schema_validation_error",
            error_messages=[f"Expected top-level JSON object, got {type(parsed_obj).__name__}."],
        )

    schema_errors = sorted(
        _JSON_SCHEMA_VALIDATOR.iter_errors(parsed_obj),
        key=lambda err: list(err.absolute_path),
    )
    if schema_errors:
        formatted = []
        for err in schema_errors[:6]:
            path = ".".join(str(part) for part in err.absolute_path) or "<root>"
            formatted.append(f"{path}: {err.message}")
        return ValidationResult(
            schema_valid=False,
            parsed_record=None,
            parsed_dict=parsed_obj,
            error_type="schema_validation_error",
            error_messages=formatted,
        )

    try:
        record = IncidentRecord.model_validate(parsed_obj)
    except ValidationError as exc:
        formatted = []
        for err_item in exc.errors()[:6]:
            loc = ".".join(str(part) for part in err_item["loc"]) or "<root>"
            formatted.append(f"{loc}: {err_item['msg']}")
        return ValidationResult(
            schema_valid=False,
            parsed_record=None,
            parsed_dict=parsed_obj,
            error_type="pydantic_validation_error",
            error_messages=formatted,
        )

    return ValidationResult(
        schema_valid=True,
        parsed_record=record,
        parsed_dict=record.model_dump(mode="json"),
        error_type=None,
        error_messages=[],
    )


def _normalize_text(
    value: str | None,
    *,
    upper: bool = False,
    strip_at: bool = False,
) -> str | None:
    """Normalize nullable string fields for deterministic comparison."""
    if value is None:
        return None
    cleaned = re.sub(r"\s+", " ", value.strip())
    if strip_at and cleaned.startswith("@"):
        cleaned = cleaned[1:]
    if not cleaned:
        return None
    return cleaned.upper() if upper else cleaned.lower()


def compute_list_f1(
    predicted: list[str],
    expected: list[str],
    *,
    upper: bool = False,
) -> float:
    """Compute set-based F1 over normalized string lists."""
    pred_set = {
        norm
        for item in predicted
        if (norm := _normalize_text(item, upper=upper)) is not None
    }
    gold_set = {
        norm
        for item in expected
        if (norm := _normalize_text(item, upper=upper)) is not None
    }

    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0

    overlap = len(pred_set & gold_set)
    if overlap == 0:
        return 0.0
    return (2.0 * overlap) / (len(pred_set) + len(gold_set))


def _score_nullable_float(
    predicted: float | None,
    expected: float | None,
    *,
    tolerance: float = 0.05,
) -> float:
    """Compare nullable floats with a small absolute tolerance."""
    if predicted is None and expected is None:
        return 1.0
    if predicted is None or expected is None:
        return 0.0
    return 1.0 if abs(predicted - expected) <= tolerance else 0.0


def score_extraction(raw_text: str, expected: IncidentRecord) -> ExtractionScore:
    """Validate raw output and score all 12 structured fields against ground truth."""
    validation = validate_raw_json(raw_text)
    if not validation.schema_valid or validation.parsed_record is None:
        return ExtractionScore(
            schema_valid=False,
            error_type=validation.error_type,
            error_messages=validation.error_messages,
            field_accuracy=0.0,
            list_f1=0.0,
            exact_record_match=False,
            per_field_scores={name: 0.0 for name in SCORED_FIELD_NAMES},
            parsed_output=validation.parsed_dict,
        )

    pred = validation.parsed_record
    services_f1 = compute_list_f1(
        pred.impact.affected_services,
        expected.impact.affected_services,
        upper=False,
    )
    tickets_f1 = compute_list_f1(
        pred.ticket_refs,
        expected.ticket_refs,
        upper=True,
    )

    per_field: dict[str, float] = {
        "incident_id": float(
            _normalize_text(pred.incident_id, upper=True)
            == _normalize_text(expected.incident_id, upper=True)
        ),
        "severity": float(pred.severity == expected.severity),
        "status": float(pred.status == expected.status),
        "region": float(
            _normalize_text(pred.region) == _normalize_text(expected.region)
        ),
        "root_cause_category": float(pred.root_cause_category == expected.root_cause_category),
        "impact.affected_services": services_f1,
        "impact.customer_impact": float(
            pred.impact.customer_impact is expected.impact.customer_impact
        ),
        "impact.duration_minutes": float(
            pred.impact.duration_minutes == expected.impact.duration_minutes
        ),
        "impact.error_rate_pct": _score_nullable_float(
            pred.impact.error_rate_pct,
            expected.impact.error_rate_pct,
        ),
        "ownership.incident_commander": float(
            _normalize_text(pred.ownership.incident_commander, strip_at=True)
            == _normalize_text(expected.ownership.incident_commander, strip_at=True)
        ),
        "ownership.escalation_team": float(
            _normalize_text(pred.ownership.escalation_team)
            == _normalize_text(expected.ownership.escalation_team)
        ),
        "ticket_refs": tickets_f1,
    }

    field_accuracy = sum(per_field.values()) / len(per_field)
    list_f1 = (services_f1 + tickets_f1) / 2.0
    exact_match = all(score == 1.0 for score in per_field.values())

    return ExtractionScore(
        schema_valid=True,
        error_type=None,
        error_messages=[],
        field_accuracy=field_accuracy,
        list_f1=list_f1,
        exact_record_match=exact_match,
        per_field_scores=per_field,
        parsed_output=validation.parsed_dict,
    )
