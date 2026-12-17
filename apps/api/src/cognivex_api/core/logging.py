"""Structured JSON logging with a per-request correlation id."""

import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar

from fastapi import Request, Response

from cognivex_api.core.observability import Metrics, end_trace, server_timing, start_trace

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", as_json: bool = True) -> None:
    handler = logging.StreamHandler()
    if as_json:
        handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


access_log = logging.getLogger("cognivex.access")


async def request_context_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Attach a request id (reuse a safe incoming one), time the request, log one line."""
    incoming = request.headers.get("x-request-id", "")
    rid = incoming if incoming.isalnum() and len(incoming) <= 64 else uuid.uuid4().hex
    token = request_id_var.set(rid)
    trace = start_trace()
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        request_id_var.reset(token)
        spans = end_trace(trace)
        seconds = time.perf_counter() - start
        route = getattr(request.scope.get("route"), "path", "unmatched")  # template, not raw path
        metrics: Metrics | None = getattr(request.app.state, "metrics", None)
        if metrics is not None:
            metrics.observe_request(route, request.method, status, seconds)
    elapsed_ms = round(seconds * 1000, 2)
    response.headers["x-request-id"] = rid
    response.headers["server-timing"] = server_timing(spans, elapsed_ms)
    access_log.info(
        "request",
        extra={
            "fields": {
                "request_id": rid,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": elapsed_ms,
                "spans": {s.name: s.ms for s in spans},
            }
        },
    )
    return response
