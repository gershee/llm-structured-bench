"""Open-weights LLM inference and structured JSON extraction benchmark."""

from llm_bench.backends import (
    AttemptMetrics,
    LLMClient,
    OllamaNativeClient,
    OpenAICompatibleClient,
    collect_backend_info,
    create_client,
)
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
from llm_bench.tasks import (
    DEFAULT_TASK,
    TASKS,
    ExtractionScore,
    Task,
    TaskExample,
    ValidationResult,
    get_task,
    lenient_extract_json,
)

__all__ = [
    "AttemptMetrics",
    "BENCHMARK_DATASET",
    "DEFAULT_TASK",
    "DatasetExample",
    "ExtractionScore",
    "INCIDENT_JSON_SCHEMA",
    "ImpactMetrics",
    "IncidentRecord",
    "IncidentStatus",
    "LLMClient",
    "OllamaNativeClient",
    "OpenAICompatibleClient",
    "OwnershipInfo",
    "RootCauseCategory",
    "Severity",
    "TASKS",
    "Task",
    "TaskExample",
    "ValidationResult",
    "collect_backend_info",
    "create_client",
    "dataset_sha256",
    "get_task",
    "lenient_extract_json",
    "score_extraction",
]
__version__ = "0.1.0"
