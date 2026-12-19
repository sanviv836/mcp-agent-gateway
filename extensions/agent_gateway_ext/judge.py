"""Judge comparison: heuristic groundedness vs an external judge callable.

The heuristic in evaluation.py (citation presence + token overlap) is cheap
and deterministic, but it rewards copying source words and penalises correct
paraphrases. Before trusting either signal, score the *same* answers with
both and look at where they disagree — disagreement cases are the ones worth
human review, and neither scorer is treated as ground truth.

The judge is any callable with this shape, so a real LLM-as-judge (or a
human-label lookup) can be plugged in without changing the harness:

    judge_fn(answer: str, source_texts: list[str]) -> float | dict
        float in [0, 1], or {"score": float, "reason": str}

Out-of-range scores are rejected rather than clamped: a judge returning 7
(on a 1-10 scale) is a wiring bug, and silently clamping it to 1.0 would
hide exactly the failures this comparison exists to surface.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Union

from .evaluation import groundedness_score

JudgeResult = Union[float, dict]
JudgeFn = Callable[[str, list[str]], JudgeResult]


@dataclass
class JudgeCase:
    """One answer to score both ways."""
    case_id: str
    answer: str
    source_texts: list[str] = field(default_factory=list)


@dataclass
class JudgeCaseResult:
    case_id: str
    heuristic_score: float
    judge_score: float
    judge_reason: str = ""

    @property
    def abs_diff(self) -> float:
        return round(abs(self.heuristic_score - self.judge_score), 4)


@dataclass
class JudgeComparisonReport:
    results: list[JudgeCaseResult]
    disagreement_threshold: float

    @property
    def disagreements(self) -> list[JudgeCaseResult]:
        """Cases where the two scorers differ by more than the threshold,
        worst first — the human-review queue."""
        flagged = [r for r in self.results
                   if r.abs_diff > self.disagreement_threshold]
        return sorted(flagged, key=lambda r: r.abs_diff, reverse=True)

    @property
    def agreement_rate(self) -> float:
        if not self.results:
            return 0.0
        agreed = len(self.results) - len(self.disagreements)
        return round(agreed / len(self.results), 4)

    @property
    def mean_abs_diff(self) -> float:
        if not self.results:
            return 0.0
        return round(sum(r.abs_diff for r in self.results)
                     / len(self.results), 4)

    def to_markdown(self) -> str:
        lines = [
            f"# Judge Comparison (cases={len(self.results)}, "
            f"threshold={self.disagreement_threshold})",
            "",
            f"- Agreement rate: {self.agreement_rate:.3f}",
            f"- Mean |heuristic - judge|: {self.mean_abs_diff:.3f}",
            f"- Disagreements to review: {len(self.disagreements)}",
            "",
            "| Case | Heuristic | Judge | |Diff| | Judge reason |",
            "|---|---|---|---|---|",
        ]
        for r in self.results:
            flag = " ⚠" if r.abs_diff > self.disagreement_threshold else ""
            lines.append(
                f"| {r.case_id}{flag} | {r.heuristic_score:.2f} | "
                f"{r.judge_score:.2f} | {r.abs_diff:.2f} | "
                f"{r.judge_reason} |")
        return "\n".join(lines)


def _parse_judge_result(raw: JudgeResult, case_id: str) -> tuple[float, str]:
    if isinstance(raw, dict):
        if "score" not in raw:
            raise ValueError(
                f"judge result for {case_id!r} is a dict without 'score'")
        score, reason = raw["score"], str(raw.get("reason", ""))
    else:
        score, reason = raw, ""
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(
            f"judge score for {case_id!r} is not a number: {score!r}")
    if not 0.0 <= float(score) <= 1.0:
        raise ValueError(
            f"judge score for {case_id!r} out of [0, 1]: {score!r} "
            "(check the judge's scale instead of clamping)")
    return round(float(score), 4), reason


def compare_groundedness_judges(
    cases: list[JudgeCase],
    judge_fn: JudgeFn,
    disagreement_threshold: float = 0.25,
) -> JudgeComparisonReport:
    """Score every case with the heuristic and with judge_fn; report both."""
    if not 0.0 <= disagreement_threshold <= 1.0:
        raise ValueError("disagreement_threshold must be in [0, 1]")
    results = []
    for case in cases:
        judge_score, reason = _parse_judge_result(
            judge_fn(case.answer, case.source_texts), case.case_id)
        results.append(JudgeCaseResult(
            case_id=case.case_id,
            heuristic_score=groundedness_score(case.answer, case.source_texts),
            judge_score=judge_score,
            judge_reason=reason,
        ))
    return JudgeComparisonReport(
        results=results, disagreement_threshold=disagreement_threshold)
