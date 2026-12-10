"""Local httptest-style mock OpenAI-compatible SSE server for offline tests."""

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
    """Scripted response returned by the mock OpenAI SSE server."""

    chunks: list[str]
    status_code: int = 200
    error_body: str = ""
    pre_first_chunk_delay_s: float = 0.0
    inter_chunk_delay_s: float = 0.0
    leading_empty_deltas: int = 0
    usage: dict[str, int] | None = None


@dataclass
class RecordedRequest:
    """Captured HTTP request received by the mock server."""

    path: str
    body: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)


ResponseFactory = Callable[[dict[str, Any], int], MockSSEResponse]


class MockOpenAIServer:
    """Context-managed local HTTP server emitting OpenAI-compatible SSE streams."""

    def __init__(self, handler_fn: ResponseFactory) -> None:
        self._handler_fn = handler_fn
        self.requests: list[RecordedRequest] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def __enter__(self) -> MockOpenAIServer:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                parsed_body = json.loads(raw_body.decode("utf-8"))
                with parent._lock:
                    call_index = len(parent.requests)
                    parent.requests.append(
                        RecordedRequest(
                            path=self.path,
                            body=parsed_body,
                            headers={k.lower(): v for k, v in self.headers.items()},
                        )
                    )

                spec = parent._handler_fn(parsed_body, call_index)
                if spec.status_code >= 400:
                    err_bytes = spec.error_body.encode("utf-8")
                    self.send_response(spec.status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.end_headers()
                    self.wfile.write(err_bytes)
                    return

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
