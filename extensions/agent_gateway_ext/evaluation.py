"""Evaluation harness: golden-dataset runner, retrieval precision@k,
groundedness (citation presence + source overlap), latency/cost tracking."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from .rag import tokenize

_CITATION = re.compile(r"\[([^\]]+):(\d+)\]")


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    return sum(1 for doc_id in top if doc_id in relevant_ids) / k


def groundedness_score(answer: str, source_texts: list[str]) -> float:
    """0..1: half credit for carrying citations, half for token overlap
    between the answer and its cited sources. Flags uncited claims."""
    if not answer.strip():
        return 0.0
    citation_part = 0.5 if _CITATION.search(answer) else 0.0
    answer_terms = set(tokenize(_CITATION.sub("", answer)))
    source_terms: set[str] = set()
    for text in source_texts:
        source_terms.update(tokenize(text))
    if not answer_terms:
        return citation_part
    overlap = len(answer_terms & source_terms) / len(answer_terms)
    return round(citation_part + 0.5 * overlap, 4)


@dataclass
class GoldenCase:
    case_id: str
    query: str
    relevant_doc_ids: set[str] = field(default_factory=set)
    expected_substrings: list[str] = field(default_factory=list)


@dataclass
class CaseResult:
    case_id: str
    precision_at_k: float
    groundedness: float
    substring_hits: int
    substring_total: int
    latency_ms: float
    cost_usd: float
    answer: str


@dataclass
class EvaluationReport:
    results: list[CaseResult]
    k: int

    @property
    def mean_precision_at_k(self) -> float:
        return _mean([r.precision_at_k for r in self.results])

    @property
    def mean_groundedness(self) -> float:
        return _mean([r.groundedness for r in self.results])

    @property
    def mean_latency_ms(self) -> float:
        return _mean([r.latency_ms for r in self.results])

    @property
    def total_cost_usd(self) -> float:
        return round(sum(r.cost_usd for r in self.results), 6)

    def to_markdown(self) -> str:
        lines = [
            f"# Evaluation Report (k={self.k}, cases={len(self.results)})",
            "",
            f"- Mean precision@{self.k}: {self.mean_precision_at_k:.3f}",
            f"- Mean groundedness: {self.mean_groundedness:.3f}",
            f"- Mean latency: {self.mean_latency_ms:.1f} ms",
            f"- Total cost: ${self.total_cost_usd:.4f}",
            "",
            "| Case | P@k | Groundedness | Substrings | Latency ms | Cost $ |",
            "|---|---|---|---|---|---|",
        ]
        for r in self.results:
            lines.append(
                f"| {r.case_id} | {r.precision_at_k:.2f} | {r.groundedness:.2f} | "
                f"{r.substring_hits}/{r.substring_total} | {r.latency_ms:.1f} | {r.cost_usd:.4f} |")
        return "\n".join(lines)


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


class EvaluationHarness:
    """Runs a system-under-test callable over golden cases.

    system_fn(query) -> dict with keys:
      answer: str, retrieved_doc_ids: list[str],
      source_texts: list[str], cost_usd: float (optional)
    """

    def __init__(self, k: int = 5) -> None:
        self.k = k

    def run(self, cases: list[GoldenCase],
            system_fn: Callable[[str], dict]) -> EvaluationReport:
        results = []
        for case in cases:
            start = time.perf_counter()
            output = system_fn(case.query)
            latency_ms = (time.perf_counter() - start) * 1000
            answer = output.get("answer", "")
            hits = sum(1 for s in case.expected_substrings
                       if s.lower() in answer.lower())
            results.append(CaseResult(
                case_id=case.case_id,
                precision_at_k=precision_at_k(
                    output.get("retrieved_doc_ids", []), case.relevant_doc_ids, self.k),
                groundedness=groundedness_score(answer, output.get("source_texts", [])),
                substring_hits=hits,
                substring_total=len(case.expected_substrings),
                latency_ms=round(latency_ms, 3),
                cost_usd=float(output.get("cost_usd", 0.0)),
                answer=answer,
            ))
        return EvaluationReport(results=results, k=self.k)
