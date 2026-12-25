"""Unseen-values split of the Cleaned E2E restaurant extraction task (`e2e_unseen`)."""

from __future__ import annotations

import copy
from typing import Any

from jsonschema import Draft202012Validator

from llm_bench.tasks.base import TaskExample, ValidationResult, validate_against_json_schema
from llm_bench.tasks.e2e import (
    E2E_JSON_SCHEMA,
    E2E_SOURCE,
    E2E_SYSTEM_PROMPT,
    FOOD_VALUES,
    E2ERestaurantTask,
    load_e2e_examples,
)

UNSEEN_FOOD_VALUES: tuple[str, ...] = (
    "Austrian",
    "Belgian",
    "Ethiopian",
    "Irish",
    "Korean",
    "Street food",
    "Thai",
)
E2E_UNSEEN_FOOD_VALUES: tuple[str, ...] = FOOD_VALUES + UNSEEN_FOOD_VALUES

E2E_UNSEEN_JSON_SCHEMA: dict[str, Any] = copy.deepcopy(E2E_JSON_SCHEMA)
E2E_UNSEEN_JSON_SCHEMA["properties"]["food"]["anyOf"][0]["enum"] = list(E2E_UNSEEN_FOOD_VALUES)
_E2E_UNSEEN_VALIDATOR = Draft202012Validator(E2E_UNSEEN_JSON_SCHEMA)


def _build_unseen_system_prompt(base_prompt: str, food_values: tuple[str, ...]) -> str:
    old_line = '- "food": ' + " | ".join(f'"{v}"' for v in FOOD_VALUES) + " | null"
    new_line = '- "food": ' + " | ".join(f'"{v}"' for v in food_values) + " | null"
    assert old_line in base_prompt, "Expected food enum line not found in E2E_SYSTEM_PROMPT"
    updated = base_prompt.replace(old_line, new_line, 1)
    assert updated != base_prompt and new_line in updated
    return updated


E2E_UNSEEN_SYSTEM_PROMPT: str = _build_unseen_system_prompt(
    E2E_SYSTEM_PROMPT, E2E_UNSEEN_FOOD_VALUES
)

E2E_UNSEEN_SOURCE: dict[str, str] = {
    **E2E_SOURCE,
    "dataset": (
        "Cleaned E2E NLG Challenge dataset (test split, test-fixed.csv) with "
        "venue names, nearby landmarks, and foods replaced by unseen values"
    ),
    "derivation": (
        "Derived from e2e_restaurant_120.jsonl via scripts/build_e2e_unseen.py; "
        "all name, near, and food values replaced one-to-one with values absent "
        "from data/finetune/e2e_train.jsonl and e2e_dev.jsonl."
    ),
}


class E2EUnseenTask(E2ERestaurantTask):
    """Unseen-values variant of the 120-example Cleaned E2E restaurant extraction task."""

    name: str = "e2e_unseen"
    description: str = (
        "120-example restaurant attribute extraction derived from e2e_restaurant with "
        "venue names, nearby landmarks, and foods replaced by unseen values."
    )
    system_prompt: str = E2E_UNSEEN_SYSTEM_PROMPT
    json_schema: dict[str, Any] = E2E_UNSEEN_JSON_SCHEMA
    source: dict[str, str] = E2E_UNSEEN_SOURCE

    def __init__(self) -> None:
        self.examples: tuple[TaskExample, ...] = load_e2e_examples("e2e_unseen_120.jsonl")

    def validate(self, raw_text: str) -> ValidationResult:
        """Strictly parse and validate raw text against the e2e_unseen JSON Schema."""
        return validate_against_json_schema(raw_text, _E2E_UNSEEN_VALIDATOR)
