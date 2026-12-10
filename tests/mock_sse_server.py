"""Local httptest-style mock OpenAI SSE + Ollama native NDJSON server for offline tests."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass(frozen=True)
class MockSSEResponse:
    """Scripted response returned by the mock OpenAI / Ollama streaming server."""

    chunks: list[str]
    status_code: int = 200
    error_body: str = ""
    pre_first_chunk_delay_s: float = 0.0
    inter_chunk_delay_s: float = 0.0
    leading_empty_deltas: int = 0
    usage: dict[str, int] | None = None
    finish_reason: str | None = "stop"
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    prompt_eval_duration_ns: int | None = 50_000_000
    eval_duration_ns: int | None = 200_000_000
    load_duration_ns: int | None = 12_500_000
    total_duration_ns: int | None = 262_500_000


@dataclass
class RecordedRequest:
    """Captured HTTP request received by the mock server."""

    path: str
    body: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)


ResponseFactory = Callable[[dict[str, Any], int], MockSSEResponse]

DEFAULT_OLLAMA_MODEL_DETAILS: dict[str, Any] = {
    "family": "qwen2",
    "parameter_size": "494.03M",
    "quantization_level": "Q4_K_M",
    "format": "gguf",
    "digest": "sha256:abcdef0123456789abcdef0123456789",
}


class MockOpenAIServer:
    """Context-managed local HTTP server serving both OpenAI SSE and Ollama NDJSON endpoints."""

    def __init__(
        self,
        handler_fn: ResponseFactory,
        *,
        ollama_version: str = "0.9.4",
        ollama_models: dict[str, dict[str, Any]] | None = None,
        openai_models: list[str] | None = None,
    ) -> None:
        self._handler_fn = handler_fn
        self.ollama_version = ollama_version
        self.ollama_models = ollama_models or {}
        self.openai_models = openai_models or ["mock-model-a", "qwen2.5:0.5b"]
        self.requests: list[RecordedRequest] = []
        self.meta_requests: list[RecordedRequest] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""
        self.ollama_base_url: str = ""

    def __enter__(self) -> MockOpenAIServer:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _write_json(self, status: int, obj: dict[str, Any]) -> None:
                data = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                with parent._lock:
                    parent.meta_requests.append(
                        RecordedRequest(
                            path=self.path,
                            body={},
                            headers={k.lower(): v for k, v in self.headers.items()},
                        )
                    )
                if self.path == "/api/version":
                    self._write_json(200, {"version": parent.ollama_version})
                    return
                if self.path == "/api/tags":
                    tag_models = []
                    for name, meta in parent.ollama_models.items():
                        tag_models.append(
                            {
                                "name": name,
                                "digest": meta.get(
                                    "digest", DEFAULT_OLLAMA_MODEL_DETAILS["digest"]
                                ),
                            }
                        )
                    self._write_json(200, {"models": tag_models})
                    return
                if self.path == "/v1/models":
                    self._write_json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": m, "object": "model"} for m in parent.openai_models],
                        },
                    )
                    return
                self._write_json(404, {"error": f"Unknown GET path: {self.path}"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                parsed_body = json.loads(raw_body.decode("utf-8"))
                headers_lower = {k.lower(): v for k, v in self.headers.items()}

                if self.path == "/api/show":
                    with parent._lock:
                        parent.meta_requests.append(
                            RecordedRequest(
                                path=self.path,
                                body=parsed_body,
                                headers=headers_lower,
                            )
                        )
                    model_name = str(parsed_body.get("model", ""))
                    meta = parent.ollama_models.get(model_name, DEFAULT_OLLAMA_MODEL_DETAILS)
                    details = {
                        k: meta.get(k, DEFAULT_OLLAMA_MODEL_DETAILS[k])
                        for k in ("family", "parameter_size", "quantization_level", "format")
                    }
                    self._write_json(200, {"details": details})
                    return

                with parent._lock:
                    call_index = len(parent.requests)
                    parent.requests.append(
                        RecordedRequest(
                            path=self.path,
                            body=parsed_body,
                            headers=headers_lower,
                        )
                    )

                spec = parent._handler_fn(parsed_body, call_index)
                if spec.status_code >= 400:
                    err_bytes = spec.error_body.encode("utf-8")
                    self.send_response(spec.status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err_bytes)
                    return

                if self.path == "/api/chat":
                    self._serve_ollama_ndjson(parsed_body, spec)
                else:
                    self._serve_openai_sse(spec)

            def _serve_ollama_ndjson(
                self,
                parsed_body: dict[str, Any],
                spec: MockSSEResponse,
            ) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                model_name = str(parsed_body.get("model", "mock-ollama"))

                def _send_line(obj: dict[str, Any]) -> None:
                    self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))
                    self.wfile.flush()

                for _ in range(spec.leading_empty_deltas):
                    _send_line(
                        {
                            "model": model_name,
                            "message": {"role": "assistant", "content": ""},
                            "done": False,
                        }
                    )

                if spec.pre_first_chunk_delay_s > 0:
                    time.sleep(spec.pre_first_chunk_delay_s)

                for idx, piece in enumerate(spec.chunks):
                    if idx > 0 and spec.inter_chunk_delay_s > 0:
                        time.sleep(spec.inter_chunk_delay_s)
                    _send_line(
                        {
                            "model": model_name,
                            "message": {"role": "assistant", "content": piece},
                            "done": False,
                        }
                    )

                prompt_cnt = spec.prompt_eval_count
                if prompt_cnt is None and spec.usage is not None:
                    prompt_cnt = spec.usage.get("prompt_tokens")
                eval_cnt = spec.eval_count
                if eval_cnt is None and spec.usage is not None:
                    eval_cnt = spec.usage.get("completion_tokens")

                final_obj: dict[str, Any] = {
                    "model": model_name,
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                }
                if spec.finish_reason is not None:
                    final_obj["done_reason"] = spec.finish_reason
                if prompt_cnt is not None:
                    final_obj["prompt_eval_count"] = prompt_cnt
                if spec.prompt_eval_duration_ns is not None:
                    final_obj["prompt_eval_duration"] = spec.prompt_eval_duration_ns
                if eval_cnt is not None:
                    final_obj["eval_count"] = eval_cnt
                if spec.eval_duration_ns is not None:
                    final_obj["eval_duration"] = spec.eval_duration_ns
                if spec.load_duration_ns is not None:
                    final_obj["load_duration"] = spec.load_duration_ns
                if spec.total_duration_ns is not None:
                    final_obj["total_duration"] = spec.total_duration_ns
                _send_line(final_obj)

            def _serve_openai_sse(self, spec: MockSSEResponse) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _send_event(obj: dict[str, Any] | str) -> None:
                    payload = obj if isinstance(obj, str) else json.dumps(obj)
                    self.wfile.write(f"data: {payload}\n\n".encode())
                    self.wfile.flush()

                for _ in range(spec.leading_empty_deltas):
                    _send_event(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "choices": [
                                {"index": 0, "delta": {"role": "assistant", "content": ""}}
                            ],
                        }
                    )

                if spec.pre_first_chunk_delay_s > 0:
                    time.sleep(spec.pre_first_chunk_delay_s)

                for idx, piece in enumerate(spec.chunks):
                    if idx > 0 and spec.inter_chunk_delay_s > 0:
                        time.sleep(spec.inter_chunk_delay_s)
                    _send_event(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {"content": piece}}],
                        }
                    )

                if spec.finish_reason is not None:
                    _send_event(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "choices": [
                                {"index": 0, "delta": {}, "finish_reason": spec.finish_reason}
                            ],
                        }
                    )

                if spec.usage is not None:
                    _send_event(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "choices": [],
                            "usage": spec.usage,
                        }
                    )

                _send_event("[DONE]")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self.ollama_base_url = f"http://127.0.0.1:{port}"
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
