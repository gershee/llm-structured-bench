"""Task registry and public exports for benchmark tasks."""

from __future__ import annotations

from collections.abc import Callable

from llm_bench.tasks.base import (
    ExtractionScore,
    Task,
    TaskExample,
    ValidationResult,
    compute_dataset_sha256,
    compute_schema_sha256,
    lenient_extract_json,
    validate_against_json_schema,
)

DEFAULT_TASK = "e2e_restaurant"


def _build_e2e_task() -> Task:
    from llm_bench.tasks.e2e import E2ERestaurantTask

    return E2ERestaurantTask()


def _build_e2e_unseen_task() -> Task:
    from llm_bench.tasks.e2e_unseen import E2EUnseenTask

    return E2EUnseenTask()


def _build_incident_task() -> Task:
    from llm_bench.tasks.incident import IncidentSyntheticTask

    return IncidentSyntheticTask()


TASKS: dict[str, Callable[[], Task]] = {
    "e2e_restaurant": _build_e2e_task,
    "e2e_unseen": _build_e2e_unseen_task,
    "incident_synthetic": _build_incident_task,
}


def get_task(name: str) -> Task:
    """Instantiate and return a registered benchmark task by name."""
    factory = TASKS.get(name)
    if factory is None:
        available = ", ".join(sorted(TASKS.keys()))
        raise KeyError(f"Unknown task '{name}'. Available tasks: {available}")
    return factory()


__all__ = [
    "DEFAULT_TASK",
    "ExtractionScore",
    "TASKS",
    "Task",
    "TaskExample",
    "ValidationResult",
    "compute_dataset_sha256",
    "compute_schema_sha256",
    "get_task",
    "lenient_extract_json",
    "validate_against_json_schema",
]
