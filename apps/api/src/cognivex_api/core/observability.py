"""Metrics and tracing without external dependencies.

Metrics (Prometheus text exposition format)
* Counter: only goes up (requests by route/method/status). Rates come from the scraper:
  rate(cognivex_http_requests_total[5m]).
* Histogram: counts per latency bucket + sum + count. Percentiles are estimated on the server
  side from buckets (histogram_quantile), so many replicas can be aggregated, which averaging
  per-replica p99s cannot do.
* Labels use the ROUTE TEMPLATE (/v1/agents/runs/{run_id}), never the raw path: raw ids
  would create one time series per id (cardinality explosion).

Tracing
* A span is a named, timed unit of work inside a request (model load, predict, search).
  Spans are collected per request in a ContextVar, logged with the request id, and returned in
  the `Server-Timing` header so browser dev tools show where the time went. OpenTelemetry
  adds cross-service propagation (traceparent header) and exporters on the same idea.
"""

import logging
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

BUCKETS_S = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()  # FastAPI runs sync endpoints in a thread pool
        self.requests: dict[tuple[str, str, int], int] = defaultdict(int)
        self.buckets: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0] * len(BUCKETS_S))
        self.sums: dict[tuple[str, str], float] = defaultdict(float)
        self.counts: dict[tuple[str, str], int] = defaultdict(int)
        self.model_predictions: dict[tuple[str, str], int] = defaultdict(int)

    def observe_request(self, route: str, method: str, status: int, seconds: float) -> None:
        with self._lock:
            self.requests[(route, method, status)] += 1
            key = (route, method)
            for i, b in enumerate(BUCKETS_S):
                if seconds <= b:
                    self.buckets[key][i] += 1  # stored per bucket; made cumulative on export
                    break
            self.sums[key] += seconds
            self.counts[key] += 1

    def count_prediction(self, model: str, version: str) -> None:
        with self._lock:
            self.model_predictions[(model, version)] += 1

    def render(self) -> str:
        lines = [
            "# HELP cognivex_http_requests_total HTTP requests by route, method and status.",
            "# TYPE cognivex_http_requests_total counter",
        ]
        h = "cognivex_http_request_duration_seconds"
        with self._lock:
            for (route, method, status), n in sorted(self.requests.items()):
                lines.append(
                    _line(
                        "cognivex_http_requests_total",
                        {"route": route, "method": method, "status": str(status)},
                        n,
                    )
                )
            lines += [f"# HELP {h} Request latency.", f"# TYPE {h} histogram"]
            for (route, method), counts in sorted(self.buckets.items()):
                lbl = {"route": route, "method": method}
                cum = 0
                for b, c in zip(BUCKETS_S, counts, strict=True):
                    cum += c
                    lines.append(_line(f"{h}_bucket", {**lbl, "le": str(b)}, cum))
                lines.append(
                    _line(f"{h}_bucket", {**lbl, "le": "+Inf"}, self.counts[(route, method)])
                )
                lines.append(_line(f"{h}_sum", lbl, round(self.sums[(route, method)], 6)))
                lines.append(_line(f"{h}_count", lbl, self.counts[(route, method)]))
            lines += [
                "# HELP cognivex_model_predictions_total Predictions served per model version.",
                "# TYPE cognivex_model_predictions_total counter",
            ]
            for (model, version), n in sorted(self.model_predictions.items()):
                lines.append(
                    _line(
                        "cognivex_model_predictions_total", {"model": model, "version": version}, n
                    )
                )
        return "\n".join(lines) + "\n"


def _line(name: str, labels: dict[str, str], value: float) -> str:
    def esc(v: str) -> str:  # label values are quoted strings: escape \, " and newlines
        return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

    body = ",".join(f'{k}="{esc(v)}"' for k, v in labels.items())
    return f"{name}{{{body}}} {value}"


@dataclass(frozen=True)
class Span:
    name: str
    ms: float


_spans: ContextVar[list[Span] | None] = ContextVar("spans", default=None)
trace_log = logging.getLogger("cognivex.trace")


def start_trace() -> object:
    return _spans.set([])


def end_trace(token: object) -> list[Span]:
    spans = _spans.get() or []
    _spans.reset(token)  # type: ignore[arg-type]
    return spans


@contextmanager
def span(name: str) -> Iterator[None]:
    """Time a block. Outside a request (no active trace) it is a cheap no-op."""
    start = time.perf_counter()
    try:
        yield
    finally:
        spans = _spans.get()
        if spans is not None:
            spans.append(Span(name, round((time.perf_counter() - start) * 1000, 3)))


def server_timing(spans: list[Span], total_ms: float) -> str:
    parts = [f"{s.name.replace(' ', '_')};dur={s.ms}" for s in spans]
    return ", ".join([*parts, f"total;dur={total_ms}"])
