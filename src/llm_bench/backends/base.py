"""Shared backend protocol, attempt metrics, HTTP client helpers, and metadata collection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self, runtime_checkable
from urllib.parse import urlparse

import httpx

DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
VALID_BACKENDS: tuple[str, ...] = ("openai", "ollama")


def default_base_url_for_backend(backend: str) -> str:
    """Return the default base URL for the specified backend name."""
    if backend == "ollama":
        return DEFAULT_OLLAMA_BASE_URL
    if backend == "openai":
        return DEFAULT_OPENAI_BASE_URL
    raise ValueError(f"Unknown backend '{backend}'. Choose from: {', '.join(VALID_BACKENDS)}")


def is_loopback_url(url: str) -> bool:
    """Return True if the URL points to a loopback host."""
    parsed_host = (urlparse(url).hostname or "").lower()
    return parsed_host in {"127.0.0.1", "localhost", "::1"}


def make_http_client(base_url: str, timeout_seconds: float = 120.0) -> httpx.Client:
    """Create an httpx.Client that bypasses env proxies for loopback hosts."""
    return httpx.Client(
        trust_env=not is_loopback_url(base_url),
        timeout=httpx.Timeout(
            connect=15.0,
            read=timeout_seconds,
            write=30.0,
            pool=15.0,
        ),
    )


def compute_decode_tps(
    completion_tokens: int,
    decode_seconds: float,
    total_latency_ms: float,
) -> float | None:
    """Compute decode throughput (tokens / second) honestly without division-by-zero."""
    if completion_tokens <= 0:
        return None
    if decode_seconds > 1e-6:
        return completion_tokens / decode_seconds
    total_seconds = total_latency_ms / 1000.0
    if total_seconds > 1e-6:
        return completion_tokens / total_seconds
    return None


@dataclass(frozen=True)
class AttemptMetrics:
    """Raw timing, token, and response metrics for a single LLM streaming call."""

    attempt: int
    ttft_ms: float | None
    total_latency_ms: float
    decode_seconds: float
    prompt_tokens: int | None
    completion_tokens: int
    token_count_source: str
    decode_tps: float | None
    raw_output: str
    http_status: int | None
    transport_error: str | None
    server_decode_tps: float | None = None
    server_prompt_tps: float | None = None
    server_load_ms: float | None = None
    finish_reason: str | None = None


@runtime_checkable
class LLMClient(Protocol):
    """Protocol implemented by all streaming LLM inference backends."""

    base_url: str

    def close(self) -> None:
        """Close underlying network resources if owned."""
        ...

    def __enter__(self) -> Self:
        ...

    def __exit__(self, *args: object) -> None:
        ...

    def stream_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "structured_output",
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = 42,
        include_stream_usage: bool = True,
        attempt: int = 1,
    ) -> AttemptMetrics:
        """Execute a streaming chat completion call and collect timing/token metrics."""
        ...


def collect_backend_info(
    backend: str,
    base_url: str,
    models: Sequence[str],
    *,
    api_key: str | None = None,
    timeout_seconds: float = 10.0,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Best-effort backend version and model metadata collection. Never raises."""
    base = base_url.rstrip("/")
    owns_client = http_client is None
    client = http_client or make_http_client(base, timeout_seconds=timeout_seconds)
    try:
        if backend == "ollama":
            return _collect_ollama_info(client, base, models)
        if backend == "openai":
            return _collect_openai_info(client, base, models, api_key=api_key)
        return {"backend": backend, "error": f"Unknown backend '{backend}'"}
    except Exception as exc:  # noqa: BLE001
        return {"backend": backend, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if owns_client:
            client.close()


def _collect_ollama_info(
    client: httpx.Client,
    base: str,
    models: Sequence[str],
) -> dict[str, Any]:
    info: dict[str, Any] = {"backend": "ollama", "models": {}}

    try:
        ver_resp = client.get(f"{base}/api/version")
        if ver_resp.status_code < 400:
            ver_data = ver_resp.json()
            if isinstance(ver_data, dict) and "version" in ver_data:
                info["version"] = str(ver_data["version"])
        else:
            info["version_error"] = f"HTTP {ver_resp.status_code}"
    except Exception as exc:  # noqa: BLE001
        info["version_error"] = f"{type(exc).__name__}: {exc}"

    digests_by_name: dict[str, str] = {}
    try:
        tags_resp = client.get(f"{base}/api/tags")
        if tags_resp.status_code < 400:
            tags_data = tags_resp.json()
            if isinstance(tags_data, dict) and isinstance(tags_data.get("models"), list):
                for item in tags_data["models"]:
                    if isinstance(item, dict):
                        name = item.get("name")
                        digest = item.get("digest")
                        if isinstance(name, str) and isinstance(digest, str):
                            digests_by_name[name] = digest
        else:
            info["tags_error"] = f"HTTP {tags_resp.status_code}"
    except Exception as exc:  # noqa: BLE001
        info["tags_error"] = f"{type(exc).__name__}: {exc}"

    models_info: dict[str, dict[str, Any]] = {}
    for model in models:
        model_entry: dict[str, Any] = {}
        digest = digests_by_name.get(model) or digests_by_name.get(f"{model}:latest")
        if digest is not None:
            model_entry["digest"] = digest
        try:
            show_resp = client.post(f"{base}/api/show", json={"model": model})
            if show_resp.status_code < 400:
                show_data = show_resp.json()
                details = show_data.get("details") if isinstance(show_data, dict) else None
                if isinstance(details, dict):
                    for key in ("family", "parameter_size", "quantization_level", "format"):
                        val = details.get(key)
                        if val is not None:
                            model_entry[key] = val
            else:
                model_entry["error"] = f"HTTP {show_resp.status_code}"
        except Exception as exc:  # noqa: BLE001
            model_entry["error"] = f"{type(exc).__name__}: {exc}"
        models_info[model] = model_entry

    info["models"] = models_info
    return info


def _collect_openai_info(
    client: httpx.Client,
    base: str,
    models: Sequence[str],
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    info: dict[str, Any] = {"backend": "openai", "requested_models": list(models)}
    try:
        resp = client.get(f"{base}/models", headers=headers)
        if resp.status_code >= 400:
            info["error"] = f"HTTP {resp.status_code}"
            return info
        payload = resp.json()
        available: list[str] = []
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            for item in payload["data"]:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    available.append(item["id"])
        info["available_models"] = available
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info
