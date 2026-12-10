"""Open-weights LLM inference and structured JSON extraction benchmark."""

from llm_bench.dataset import BENCHMARK_DATASET, DatasetExample, dataset_sha256
from llm_bench.schemas import (
    INCIDENT_JSON_SCHEMA,
    ImpactMetrics,
    IncidentRecord,
    IncidentStatus,
    OwnershipInfo,
    RootCauseCategory,
    Severity,
    score_extraction,
)

__all__ = [
    "BENCHMARK_DATASET",
    "DatasetExample",
    "INCIDENT_JSON_SCHEMA",
    "ImpactMetrics",
    "IncidentRecord",
    "IncidentStatus",
    "OwnershipInfo",
    "RootCauseCategory",
    "Severity",
    "dataset_sha256",
    "score_extraction",
]
__version__ = "0.1.0"
