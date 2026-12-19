"""Compare heuristic groundedness against a judge on the same answers.

No network or API key: the judge here is a small scripted stand-in that
scores by meaning keywords, labelled as such. Swap in a real LLM-as-judge
callable (answer, source_texts) -> {"score": 0..1, "reason": str} to run
the same comparison against a model. The point is the disagreement queue:
cases where the cheap heuristic and the judge diverge are the ones a human
should review before either signal is trusted as a gate.

Run: python examples/compare_judges.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "extensions"))

from agent_gateway_ext.judge import JudgeCase, compare_groundedness_judges

SOURCES = ["Refunds are issued within 30 days of approval."]

CASES = [
    JudgeCase("cited-grounded",
              "Refunds are issued within 30 days [refund-policy:0].",
              SOURCES),
    JudgeCase("paraphrase",
              "You will get your money back about a month after approval.",
              SOURCES),
    JudgeCase("hallucinated",
              "Refunds arrive instantly by wire transfer.",
              SOURCES),
]

# Scripted stand-in for an LLM judge — scores meaning, not word overlap.
_SCRIPTED = {
    "cited-grounded": (0.95, "matches source, cited"),
    "paraphrase": (0.90, "same meaning, no citation"),
    "hallucinated": (0.05, "contradicts source timeline"),
}
_BY_ANSWER = {case.answer: _SCRIPTED[case.case_id] for case in CASES}


def scripted_judge(answer, source_texts):
    score, reason = _BY_ANSWER[answer]
    return {"score": score, "reason": reason}


if __name__ == "__main__":
    report = compare_groundedness_judges(CASES, scripted_judge)
    print(report.to_markdown())
    print()
    print("Review queue (heuristic vs judge disagree):")
    for result in report.disagreements:
        print(f"- {result.case_id}: heuristic={result.heuristic_score:.2f} "
              f"judge={result.judge_score:.2f} — {result.judge_reason}")
