"""Inference backend clients and metadata collectors."""

from __future__ import annotations

import httpx

from llm_bench.backends.base import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENAI_BASE_URL,
    VALID_BACKENDS,
    AttemptMetrics,
    LLMClient,
    collect_backend_info,
    compute_decode_tps,
    default_base_url_for_backend,
    is_loopback_url,
    make_http_client,
)
from llm_bench.backends.ollama import OllamaNativeClient
from llm_bench.backends.openai import OpenAICompatibleClient


def create_client(
    *,
    backend: str = "openai",
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float = 120.0,
    http_client: httpx.Client | None = None,
) -> LLMClient:
    """Instantiate the configured streaming LLM client."""
    resolved_url = base_url if base_url is not None else default_base_url_for_backend(backend)
    if backend == "openai":
        return OpenAICompatibleClient(
            base_url=resolved_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            client=http_client,
        )
    if backend == "ollama":
        return OllamaNativeClient(
            base_url=resolved_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            client=http_client,
        )
    raise ValueError(f"Unknown backend '{backend}'. Choose from: {', '.join(VALID_BACKENDS)}")


__all__ = [
    "AttemptMetrics",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OPENAI_BASE_URL",
    "LLMClient",
    "OllamaNativeClient",
    "OpenAICompatibleClient",
    "VALID_BACKENDS",
    "collect_backend_info",
    "compute_decode_tps",
    "create_client",
    "default_base_url_for_backend",
    "is_loopback_url",
    "make_http_client",
]
