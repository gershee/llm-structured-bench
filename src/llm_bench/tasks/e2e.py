"""Cleaned E2E NLG Challenge reverse structured extraction task (`e2e_restaurant`).

Given a natural-language restaurant description from the Cleaned E2E test set
(Dušek, Howcroft & Rieser 2019), extract an 8-slot JSON record.

Note on `list_f1`: for this task `list_f1` represents **non-null slot F1** — the
micro F1 score computed over non-null predicted vs. gold slots.
"""

from __future__ import annotations

import importlib.resources
import json
import re
from typing import Any

from jsonschema import Draft202012Validator

from llm_bench.tasks.base import (
    ExtractionScore,
    TaskExample,
    ValidationResult,
    compute_dataset_sha256,
    compute_schema_sha256,
    validate_against_json_schema,
)

E2E_FIELD_NAMES: tuple[str, ...] = (
    "name",
    "eatType",
    "food",
    "priceRange",
    "customerRating",
    "area",
    "familyFriendly",
    "near",
)

EAT_TYPE_VALUES: tuple[str, ...] = ("coffee shop", "pub", "restaurant")
FOOD_VALUES: tuple[str, ...] = (
    "Chinese",
    "English",
    "Fast food",
    "French",
    "Indian",
    "Italian",
    "Japanese",
)
PRICE_RANGE_VALUES: tuple[str, ...] = (
    "cheap",
    "moderate",
    "high",
    "less than £20",
    "£20-25",
    "more than £30",
)
CUSTOMER_RATING_VALUES: tuple[str, ...] = (
    "low",
    "average",
    "high",
    "1 out of 5",
    "3 out of 5",
    "5 out of 5",
)
AREA_VALUES: tuple[str, ...] = ("city centre", "riverside")

E2E_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "E2ERestaurantRecord",
    "type": "object",
    "additionalProperties": False,
    "required": list(E2E_FIELD_NAMES),
    "properties": {
        "name": {
            "type": "string",
            "minLength": 1,
            "description": "Restaurant or venue name.",
        },
        "eatType": {
            "anyOf": [
                {"type": "string", "enum": list(EAT_TYPE_VALUES)},
                {"type": "null"},
            ],
            "description": "Venue type if stated, otherwise null.",
        },
        "food": {
            "anyOf": [
                {"type": "string", "enum": list(FOOD_VALUES)},
                {"type": "null"},
            ],
            "description": "Cuisine type if stated, otherwise null.",
        },
        "priceRange": {
            "anyOf": [
                {"type": "string", "enum": list(PRICE_RANGE_VALUES)},
                {"type": "null"},
            ],
            "description": "Price range label if stated, otherwise null.",
        },
        "customerRating": {
            "anyOf": [
                {"type": "string", "enum": list(CUSTOMER_RATING_VALUES)},
                {"type": "null"},
            ],
            "description": "Customer rating (mapped from 'customer rating') if stated, else null.",
        },
        "area": {
            "anyOf": [
                {"type": "string", "enum": list(AREA_VALUES)},
                {"type": "null"},
            ],
            "description": "City area if stated, otherwise null.",
        },
        "familyFriendly": {
            "anyOf": [
                {"type": "boolean"},
                {"type": "null"},
            ],
            "description": "Whether the venue is family/kid-friendly (true/false), or null.",
        },
        "near": {
            "anyOf": [
                {"type": "string"},
                {"type": "null"},
            ],
            "description": "Nearby landmark if stated, otherwise null.",
        },
    },
}

_E2E_VALIDATOR = Draft202012Validator(E2E_JSON_SCHEMA)

E2E_SYSTEM_PROMPT = (
    "Extract restaurant attributes from the description into a JSON object with all 8 required "
    "keys (use null when an attribute is not stated in the text).\n"
    "Keys and exact allowed values:\n"
    '- "name": non-empty string\n'
    '- "eatType": "coffee shop" | "pub" | "restaurant" | null\n'
    '- "food": "Chinese" | "English" | "Fast food" | "French" | "Indian" | "Italian" | '
    '"Japanese" | null\n'
    '- "priceRange": "cheap" | "moderate" | "high" | "less than £20" | "£20-25" | '
    '"more than £30" | null\n'
    '- "customerRating" (from customer rating): "low" | "average" | "high" | '
    '"1 out of 5" | "3 out of 5" | "5 out of 5" | null\n'
    '- "area": "city centre" | "riverside" | null\n'
    '- "familyFriendly": true | false | null\n'
    '- "near": string | null\n'
    "Output ONE JSON object, no markdown fences, no extra text."
)

E2E_SOURCE: dict[str, str] = {
    "dataset": "Cleaned E2E NLG Challenge dataset (test split, test-fixed.csv)",
    "citation": (
        "Dušek, Howcroft & Rieser (2019), Semantic Noise Matters for Neural Natural Language "
        "Generation, INLG 2019; original E2E data: Novikova, Dušek & Rieser (2017)"
    ),
    "license": "CC BY-SA 4.0",
    "url": "https://github.com/tuetschek/e2e-cleaning",
    "commit": "164acdf986146d76f18893b3de9488725deda4c2",
    "raw_sha256": "99b43c2769a09d62fc5d37dcffaa59d4092bcffdc611f226258681df61269b17",
    "sample": "120 unique MRs, 1 reference each, random.Random(20261210)",
}


def _normalize_string(value: str) -> str:
    """Strip, collapse internal whitespace, and casefold a string value."""
    return re.sub(r"\s+", " ", value.strip()).casefold()


def _values_equal(predicted: Any, expected: Any) -> bool:
    """Compare a single E2E field value after string normalization."""
    if predicted is None and expected is None:
        return True
    if predicted is None or expected is None:
        return False
    if isinstance(expected, bool) or isinstance(predicted, bool):
        return isinstance(predicted, bool) and isinstance(expected, bool) and predicted is expected
    if isinstance(predicted, str) and isinstance(expected, str):
        return _normalize_string(predicted) == _normalize_string(expected)
    return bool(predicted == expected)


def load_e2e_examples(filename: str = "e2e_restaurant_120.jsonl") -> tuple[TaskExample, ...]:
    """Load a packaged 120-example Cleaned E2E restaurant subset via importlib.resources."""
    resource = importlib.resources.files("llm_bench.data").joinpath(filename)
    raw_content = resource.read_text(encoding="utf-8")
    examples: list[TaskExample] = []
    for line in raw_content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        examples.append(
            TaskExample(
                example_id=str(row["example_id"]),
                source_format=str(row["source_format"]),
                raw_text=str(row["raw_text"]),
                expected=dict(row["expected"]),
            )
        )
    return tuple(examples)


class E2ERestaurantTask:
    """Cleaned E2E restaurant attribute extraction task.

    In `ExtractionScore`, `list_f1` denotes **non-null slot F1**: micro-averaged
    F1 over non-null predicted vs. gold attribute slots.
    """

    name: str = "e2e_restaurant"
    description: str = (
        "120-example restaurant attribute extraction from the Cleaned E2E NLG Challenge "
        "test split (8 required nullable/enum/boolean fields)."
    )
    system_prompt: str = E2E_SYSTEM_PROMPT
    json_schema: dict[str, Any] = E2E_JSON_SCHEMA
    field_names: tuple[str, ...] = E2E_FIELD_NAMES
    source: dict[str, str] = E2E_SOURCE

    def __init__(self) -> None:
        self.examples: tuple[TaskExample, ...] = load_e2e_examples()

    def user_prompt(self, example: TaskExample) -> str:
        """Build the user message for an E2E restaurant description."""
        return f"Restaurant description:\n{example.raw_text}"

    def validate(self, raw_text: str) -> ValidationResult:
        """Strictly parse and validate raw text against the E2E Draft 2020-12 JSON Schema."""
        return validate_against_json_schema(raw_text, _E2E_VALIDATOR)

    def score(self, raw_text: str, expected: dict[str, Any]) -> ExtractionScore:
        """Validate and score all 8 E2E fields plus non-null slot F1 (`list_f1`)."""
        validation = self.validate(raw_text)
        if not validation.schema_valid or validation.parsed_dict is None:
            return ExtractionScore(
                schema_valid=False,
                error_type=validation.error_type,
                error_messages=validation.error_messages,
                field_accuracy=0.0,
                list_f1=0.0,
                exact_record_match=False,
                per_field_scores=dict.fromkeys(self.field_names, 0.0),
                parsed_output=validation.parsed_dict,
            )

        pred = validation.parsed_dict
        per_field: dict[str, float] = {}
        tp = 0
        pred_non_null = 0
        gold_non_null = 0

        for field_name in self.field_names:
            p_val = pred.get(field_name)
            g_val = expected.get(field_name)
            matched = _values_equal(p_val, g_val)
            per_field[field_name] = 1.0 if matched else 0.0

            if p_val is not None:
                pred_non_null += 1
            if g_val is not None:
                gold_non_null += 1
            if p_val is not None and g_val is not None and matched:
                tp += 1

        field_accuracy = sum(per_field.values()) / len(self.field_names)
        exact_match = all(score == 1.0 for score in per_field.values())

        if pred_non_null == 0 and gold_non_null == 0:
            slot_f1 = 1.0
        elif tp == 0:
            slot_f1 = 0.0
        else:
            precision = tp / pred_non_null
            recall = tp / gold_non_null
            slot_f1 = (2.0 * precision * recall) / (precision + recall)

        return ExtractionScore(
            schema_valid=True,
            error_type=None,
            error_messages=[],
            field_accuracy=field_accuracy,
            list_f1=slot_f1,
            exact_record_match=exact_match,
            per_field_scores=per_field,
            parsed_output=pred,
        )

    def dataset_sha256(self) -> str:
        """Return the deterministic SHA-256 hex digest of the 120 E2E examples."""
        return compute_dataset_sha256(self.examples)

    def schema_sha256(self) -> str:
        """Return the deterministic SHA-256 hex digest of the E2E JSON Schema."""
        return compute_schema_sha256(self.json_schema)
