"""Tests for heuristic-vs-judge groundedness comparison.

A scripted fake judge stands in for an LLM-as-judge, so the suite stays
dependency-free and deterministic.
"""
import pytest

from agent_gateway_ext.judge import JudgeCase, compare_groundedness_judges

SOURCES = ["Refunds are issued within 30 days of approval."]

CASES = [
    # Cited, overlapping: heuristic scores high.
    JudgeCase("cited-grounded",
              "Refunds are issued within 30 days [refund-policy:0].",
              SOURCES),
    # Correct paraphrase, no citation, low overlap: heuristic scores low,
    # a semantic judge should score it high -> disagreement.
    JudgeCase("paraphrase",
              "You will get your money back about a month after approval.",
              SOURCES),
    # Uncited invention: both should score low.
    JudgeCase("hallucinated",
              "Refunds arrive instantly by wire transfer.",
              SOURCES),
]

FAKE_SCORES = {
    "Refunds are issued within 30 days [refund-policy:0].": 0.95,
    "You will get your money back about a month after approval.": 0.9,
    "Refunds arrive instantly by wire transfer.": 0.05,
}


def fake_judge(answer, source_texts):
    return {"score": FAKE_SCORES[answer], "reason": "scripted"}


def test_flags_paraphrase_disagreement():
    report = compare_groundedness_judges(CASES, fake_judge)
    flagged = [r.case_id for r in report.disagreements]
    assert flagged == ["paraphrase"]


def test_agreement_rate_and_mean_diff():
    report = compare_groundedness_judges(CASES, fake_judge)
    assert report.agreement_rate == round(2 / 3, 4)
    assert report.mean_abs_diff > 0
    by_id = {r.case_id: r for r in report.results}
    assert by_id["cited-grounded"].judge_reason == "scripted"
    assert by_id["hallucinated"].heuristic_score < 0.5


def test_plain_float_judge_accepted():
    report = compare_groundedness_judges(
        CASES[:1], lambda answer, sources: 1)
    assert report.results[0].judge_score == 1.0
    assert report.results[0].judge_reason == ""


def test_out_of_range_score_rejected_not_clamped():
    with pytest.raises(ValueError, match="out of"):
        compare_groundedness_judges(CASES[:1], lambda a, s: 7)


def test_dict_without_score_rejected():
    with pytest.raises(ValueError, match="without 'score'"):
        compare_groundedness_judges(CASES[:1], lambda a, s: {"reason": "x"})


def test_non_numeric_and_bool_scores_rejected():
    with pytest.raises(ValueError, match="not a number"):
        compare_groundedness_judges(CASES[:1], lambda a, s: "high")
    with pytest.raises(ValueError, match="not a number"):
        compare_groundedness_judges(CASES[:1], lambda a, s: True)


def test_threshold_validation_and_empty_cases():
    with pytest.raises(ValueError, match="threshold"):
        compare_groundedness_judges(CASES, fake_judge,
                                    disagreement_threshold=1.5)
    empty = compare_groundedness_judges([], fake_judge)
    assert empty.agreement_rate == 0.0
    assert empty.mean_abs_diff == 0.0
    assert empty.disagreements == []


def test_markdown_report_flags_disagreements():
    md = compare_groundedness_judges(CASES, fake_judge).to_markdown()
    assert "Agreement rate: 0.667" in md
    assert "paraphrase ⚠" in md
    assert "cited-grounded ⚠" not in md
