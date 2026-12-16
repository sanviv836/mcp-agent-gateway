"""Observability: structured per-request tracing and metrics summary."""
from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Optional


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    start_ts: float
    end_ts: Optional[float] = None
    status: str = "ok"
    attributes: dict = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        end = self.end_ts if self.end_ts is not None else time.time()
        return round((end - self.start_ts) * 1000, 3)

    def to_log_record(self) -> dict:
        return {"trace_id": self.trace_id, "span_id": self.span_id,
                "name": self.name, "status": self.status,
                "duration_ms": self.duration_ms, **self.attributes}


class Tracer:
    """Minimal structured tracer: one trace per request, spans per step
    (retrieval, guardrail check, tool call, model call)."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._trace_id: Optional[str] = None

    def start_trace(self) -> str:
        self._trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        return self._trace_id

    @contextmanager
    def span(self, name: str, **attributes) -> Iterator[Span]:
        if self._trace_id is None:
            self.start_trace()
        span = Span(name=name, trace_id=self._trace_id,
                    span_id=f"sp_{uuid.uuid4().hex[:12]}",
                    start_ts=time.time(), attributes=dict(attributes))
        try:
            yield span
        except Exception:
            span.status = "error"
            raise
        finally:
            span.end_ts = time.time()
            self.spans.append(span)

    def structured_logs(self) -> list[str]:
        return [json.dumps(s.to_log_record(), default=str) for s in self.spans]


class MetricsCollector:
    """Aggregates request metrics: counts, error rate, latency, tokens, cost."""

    def __init__(self) -> None:
        self._events: list[dict] = []
        self._counters: Counter = Counter()

    def record_request(self, route: str, latency_ms: float, status: str = "ok",
                       input_tokens: int = 0, output_tokens: int = 0,
                       cost_usd: float = 0.0) -> None:
        self._events.append({
            "route": route, "latency_ms": latency_ms, "status": status,
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cost_usd": cost_usd})
        self._counters[f"requests:{route}"] += 1
        if status != "ok":
            self._counters[f"errors:{route}"] += 1

    def summary(self) -> dict:
        total = len(self._events)
        errors = sum(1 for e in self._events if e["status"] != "ok")
        latencies = sorted(e["latency_ms"] for e in self._events)
        p95 = latencies[min(total - 1, int(total * 0.95))] if total else 0.0
        return {
            "total_requests": total,
            "error_rate": round(errors / total, 4) if total else 0.0,
            "mean_latency_ms": round(sum(latencies) / total, 2) if total else 0.0,
            "p95_latency_ms": round(p95, 2),
            "total_input_tokens": sum(e["input_tokens"] for e in self._events),
            "total_output_tokens": sum(e["output_tokens"] for e in self._events),
            "total_cost_usd": round(sum(e["cost_usd"] for e in self._events), 6),
            "counters": dict(self._counters),
        }
