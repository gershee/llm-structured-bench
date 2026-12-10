"""Synthetic 25-example production incident extraction task."""

from __future__ import annotations

from typing import Any

from llm_bench.dataset import BENCHMARK_DATASET, dataset_sha256
from llm_bench.schemas import (
    INCIDENT_JSON_SCHEMA,
    SCORED_FIELD_NAMES,
    IncidentRecord,
    schema_sha256,
    score_extraction,
    validate_raw_json,
)
from llm_bench.tasks.base import ExtractionScore, TaskExample, ValidationResult

INCIDENT_SYSTEM_PROMPT = (
    "Extract the incident report into ONE valid minified single-line JSON object. "
    "No markdown code fences, no extra text, no extra keys.\n"
    "Required JSON shape (all keys required; use null when unknown/missing/ongoing):\n"
    '{"incident_id":string,'
    '"severity":"sev1"|"sev2"|"sev3"|"sev4",'
    '"status":"investigating"|"identified"|"mitigated"|"resolved",'
    '"region":string|null,'
    '"root_cause_category":"deployment"|"config_change"|"dependency_outage"|'
    '"capacity_exhaustion"|"database"|"network"|"security"|null,'
    '"impact":{"affected_services":[string],"customer_impact":bool,'
    '"duration_minutes":int|null,"error_rate_pct":number|null},'
    '"ownership":{"incident_commander":string|null,"escalation_team":string|null},'
    '"ticket_refs":[string]}\n'
    "Rules: convert durations like 1h 30m to integer minutes (90); "
    "error_rate_pct is 0..100 (e.g. 18.4 for 18.4%); "
    "affected_services uses exact lowercase service names; "
    "ticket_refs is [] if none."
)

INCIDENT_SOURCE: dict[str, str] = {
    "dataset": "Synthetic production incident report dataset (25 examples)",
    "license": "MIT",
    "sample": "25 hand-crafted incident reports across 6 text formats",
}


class IncidentSyntheticTask:
    """Benchmark task wrapping the 25-example synthetic incident extraction dataset."""

    name: str = "incident_synthetic"
    description: str = (
        "Synthetic 25-example structured extraction from messy production incident reports "
        "(nested JSON schema with enums, nullable scalars, and string lists)."
    )
    system_prompt: str = INCIDENT_SYSTEM_PROMPT
    json_schema: dict[str, Any] = INCIDENT_JSON_SCHEMA
    field_names: tuple[str, ...] = SCORED_FIELD_NAMES
    source: dict[str, str] = INCIDENT_SOURCE

    def __init__(self) -> None:
        self.examples: tuple[TaskExample, ...] = tuple(
            TaskExample(
                example_id=ex.example_id,
                source_format=ex.source_format,
                raw_text=ex.raw_text,
                expected=ex.expected.model_dump(mode="json"),
            )
            for ex in BENCHMARK_DATASET
        )

    def user_prompt(self, example: TaskExample) -> str:
        """Build the user message for an incident extraction example."""
        return (
            "Extract the structured incident JSON from the following report:\n\n"
            f"{example.raw_text}"
        )

    def validate(self, raw_text: str) -> ValidationResult:
        """Strictly parse and validate raw output against the IncidentRecord schema."""
        return validate_raw_json(raw_text)

    def score(self, raw_text: str, expected: dict[str, Any]) -> ExtractionScore:
        """Validate and score all 12 incident fields against the expected JSON dict."""
        expected_record = IncidentRecord.model_validate(expected)
        return score_extraction(raw_text, expected_record)

    def dataset_sha256(self) -> str:
        """Return the deterministic SHA-256 hex digest of the incident dataset."""
        return dataset_sha256()

    def schema_sha256(self) -> str:
        """Return the deterministic SHA-256 hex digest of the incident JSON Schema."""
        return schema_sha256()
