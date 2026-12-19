# Evaluation

How the evaluation harness in `extensions/agent_gateway_ext/evaluation.py`
works, what each metric does and does not prove, and how to use it to gate a
change (a new chunk size, an embedding model, a prompt edit) before adopting
it.

## The idea

Retrieval and prompt changes are easy to make and hard to judge by eye. The
harness turns "this feels better" into a repeatable measurement: a fixed set
of **golden cases** runs against the system under test, and every case is
scored the same way every time. A change that improves the mean scores
without hurting latency or cost is a candidate to keep; one that regresses
is caught before it ships.

## Golden cases

```python
GoldenCase(
    case_id="refund-timeline",
    query="refund timeline",
    relevant_doc_ids={"refund-policy"},   # documents that should be retrieved
    expected_substrings=["30 days"],       # facts the answer should contain
)
```

Cases are deliberately small and factual. Each one names the documents a
good retriever should surface and the substrings a correct answer should
contain, so a failure points at retrieval, generation, or both.

## System-under-test contract

The harness takes any callable with this shape, so the same cases can score
the local retriever today and a full agent pipeline later:

```python
def system(query: str) -> dict:
    return {
        "answer": str,                  # final answer text, with citations
        "retrieved_doc_ids": list[str], # in ranked order
        "source_texts": list[str],      # text of the retrieved chunks
        "cost_usd": float,              # optional; provider cost for this case
    }
```

Latency is measured by the harness around the call, so systems cannot
under-report it.

## Metrics

| Metric | Definition | What it catches |
|---|---|---|
| Precision@k | Fraction of the top-k retrieved documents that are in the case's relevant set | Retriever returning plausible-but-wrong documents |
| Groundedness | 0.5 for carrying a `[doc:chunk]` citation + 0.5 × token overlap between answer and sources | Uncited claims and answers that drift from the retrieved text |
| Substring hits | Expected facts present in the answer (case-insensitive) | Correct retrieval but the key fact dropped in generation |
| Latency | Wall-clock milliseconds per case, averaged | A quality gain bought with unacceptable slowness |
| Cost | Sum of per-case `cost_usd` | A change that quietly multiplies provider spend |

`EvaluationReport.to_markdown()` renders the means plus a per-case table, so
a report can be pasted into a pull request or an issue for review.

## Comparing embedding backends

`compare_embedding_backends()` in `extensions/agent_gateway_ext/embeddings.py`
runs the same golden cases through several retrieval backends and renders
one Markdown table (mean precision@k, groundedness, latency per backend):

```python
from agent_gateway_ext.embeddings import (
    SentenceTransformerEmbedder, compare_embedding_backends)

print(compare_embedding_backends(
    documents, cases,
    {"TF-IDF (default)": None,
     "sentence-transformers": SentenceTransformerEmbedder()},
    k=1))
```

`python examples/compare_embeddings.py` runs this on a small hand-written
corpus; the sentence-transformers row appears only when the optional
dependency is installed (`pip install -r requirements-embeddings.txt`).
That corpus is a method demonstration, not a benchmark: with a handful of
cases the means move in coarse steps, so neither backend is recommended
from it. The point is that the swap is measured on labelled cases —
including paraphrase queries with no keyword overlap, where TF-IDF scores
zero by construction — before it is adopted.

Measured on that example corpus (5 documents, 6 cases, k=1, Dec 19, 2026,
`all-MiniLM-L6-v2` on CPU): TF-IDF mean precision@1 = 0.500 at 0.2 ms mean
latency; sentence-transformers = 1.000 at 30.7 ms. Six cases prove the
method and show the paraphrase gap, nothing more — a recommendation would
need a larger labelled set from real failure examples.

## Comparing the heuristic against a judge

`compare_groundedness_judges()` in `extensions/agent_gateway_ext/judge.py`
scores the same answers with the citation/overlap heuristic and with any
external judge callable — an LLM-as-judge, or a lookup of human labels:

```python
from agent_gateway_ext.judge import JudgeCase, compare_groundedness_judges

report = compare_groundedness_judges(
    [JudgeCase("paraphrase", answer, source_texts)],
    judge_fn,  # (answer, source_texts) -> float in [0, 1] or {"score", "reason"}
)
print(report.to_markdown())       # agreement rate, mean |diff|, per-case table
print(report.disagreements)       # worst-first human-review queue
```

`python examples/compare_judges.py` runs it with a scripted judge (no
network): a correct paraphrase with no citation scores 0.05 on the heuristic
and 0.90 with the judge, so it lands in the review queue — exactly the
failure mode the heuristic is known for. Out-of-range judge scores (e.g. 7
on a 1–10 scale) raise instead of being clamped, because a scale mismatch
is a wiring bug the comparison should surface, not hide. Neither scorer is
ground truth; agreement is a reason to trust the cheap signal a little
more, and disagreement is a reason to look, not a verdict.

## Honest limits

- **Groundedness is a heuristic, not a judge.** Citation presence plus token
  overlap will reward an answer that copies source words without being
  correct, and penalise a correct paraphrase. It is useful as a regression
  signal across runs of the *same* system; it is not evidence of factuality
  on its own. The judge comparison above measures where it diverges from
  an external judge; validating either against human labels still needs
  labelled data this personal project does not have.
- **Precision@k needs labelled relevance.** With a handful of golden cases
  the mean moves in coarse steps. The metric gets more trustworthy as cases
  are added from real failure examples.
- **Substring checks are brittle by design.** They verify a specific fact
  survived generation; they say nothing about tone, completeness, or
  reasoning.

## Using it as a gate

1. Add a golden case for every retrieval or answer failure you find.
2. Run the harness before and after a change (`python examples/demo.py`
   shows the report format end to end).
3. Keep the change only if precision@k and groundedness do not regress and
   latency/cost stay within budget.
4. Paste the Markdown report into the commit or PR description so the
   decision is reviewable later.
