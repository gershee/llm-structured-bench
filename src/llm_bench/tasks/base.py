"""Task-generic abstractions, validation/scoring dataclasses, and lenient JSON extraction."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from jsonschema import Draft202012Validator

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*")


@dataclass(frozen=True)
class TaskExample:
    """Single task-generic benchmark example paired with expected JSON dict."""

    example_id: str
    source_format: str
    raw_text: str
    expected: dict[str, Any]


@dataclass(frozen=True)
class ValidationResult:
    """Result of parsing and validating raw model output against a task schema."""

    schema_valid: bool
    parsed_dict: dict[str, Any] | None
    error_type: str | None
    error_messages: list[str]
    parsed_record: Any | None = None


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


@runtime_checkable
class Task(Protocol):
    """Protocol implemented by all structured-extraction benchmark tasks."""

    name: str
    description: str
    system_prompt: str
    json_schema: dict[str, Any]
    field_names: tuple[str, ...]
    examples: tuple[TaskExample, ...]
    source: dict[str, str]

    def user_prompt(self, example: TaskExample) -> str:
        """Format the user message for a single task example."""
        ...

    def validate(self, raw_text: str) -> ValidationResult:
        """Strictly parse and validate raw model output against this task's schema."""
        ...

    def score(self, raw_text: str, expected: dict[str, Any]) -> ExtractionScore:
        """Validate and score raw model output against the expected JSON dict."""
        ...

    def dataset_sha256(self) -> str:
        """Return a deterministic SHA-256 hex digest of this task's examples."""
        ...

    def schema_sha256(self) -> str:
        """Return a deterministic SHA-256 hex digest of this task's JSON Schema."""
        ...


def lenient_extract_json(raw: str) -> str | None:
    """Strip markdown code fences/prose and return the first balanced top-level `{...}` object."""
    if not raw:
        return None
    cleaned = _FENCE_RE.sub("", raw)
    start = cleaned.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start : idx + 1]

    return None


def validate_against_json_schema(
    raw_text: str,
    validator: Draft202012Validator,
) -> ValidationResult:
    """Strictly parse raw text as JSON and validate against a Draft 2020-12 JSON Schema."""
    stripped = raw_text.strip()
    if not stripped:
        return ValidationResult(
            schema_valid=False,
            parsed_dict=None,
            error_type="json_decode_error",
            error_messages=["Empty response; expected a single JSON object."],
        )

    try:
        parsed_obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return ValidationResult(
            schema_valid=False,
            parsed_dict=None,
            error_type="json_decode_error",
            error_messages=[f"JSON parse error at line {exc.lineno}, col {exc.colno}: {exc.msg}"],
        )

    if not isinstance(parsed_obj, dict):
        return ValidationResult(
            schema_valid=False,
            parsed_dict=None,
            error_type="schema_validation_error",
            error_messages=[f"Expected top-level JSON object, got {type(parsed_obj).__name__}."],
        )

    schema_errors = sorted(
        validator.iter_errors(parsed_obj),
        key=lambda err: [str(part) for part in err.absolute_path],
    )
    if schema_errors:
        formatted = []
        for err in schema_errors[:6]:
            path = ".".join(str(part) for part in err.absolute_path) or "<root>"
            formatted.append(f"{path}: {err.message}")
        return ValidationResult(
            schema_valid=False,
            parsed_dict=parsed_obj,
            error_type="schema_validation_error",
            error_messages=formatted,
        )

    return ValidationResult(
        schema_valid=True,
        parsed_dict=parsed_obj,
        error_type=None,
        error_messages=[],
    )


def compute_dataset_sha256(examples: Sequence[TaskExample]) -> str:
    """Compute a deterministic SHA-256 hex digest over a sequence of TaskExample objects."""
    payload = [
        {
            "example_id": ex.example_id,
            "source_format": ex.source_format,
            "raw_text": ex.raw_text,
            "expected": ex.expected,
        }
        for ex in examples
    ]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_schema_sha256(schema: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over a JSON Schema dictionary."""
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
