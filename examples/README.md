# Examples

Small, runnable scripts that exercise the gateway layers locally — no
network calls and no API keys required.

## `demo.py`

End-to-end walkthrough of the extension layers in `extensions/`:

1. **Input guardrails** — a prompt-injection attempt is blocked and PII in a
   normal question is redacted before it reaches the model.
2. **Hybrid RAG** — BM25 + TF-IDF retrieval fused with reciprocal-rank
   fusion, returning chunks with `[doc_id:chunk]` citations.
3. **Evaluation harness** — golden cases scored for precision@k,
   groundedness, expected-substring hits, latency, and cost, printed as a
   Markdown report.
4. **Human-in-the-loop** — a low-risk read auto-approves while a high-risk
   refund pauses for a human decision, with both written to the audit log.

Run from the repository root:

```bash
python examples/demo.py
```

Expected output ends with an evaluation report table and
`Demo complete. Run \`pytest -v\` for the full test suite.`

## `compare_embeddings.py`

Scores TF-IDF (default) and, when the optional dependency is installed
(`pip install -r requirements-embeddings.txt`), the sentence-transformers
backend on the same golden cases with the evaluation harness, printing a
Markdown comparison table. Small hand-written corpus — a method
demonstration, not a benchmark claim.

```bash
python examples/compare_embeddings.py
```

## `compare_judges.py`

Scores the same answers with the citation/overlap groundedness heuristic and
a scripted stand-in judge, printing the agreement report and the
disagreement review queue. Swap the scripted judge for a real LLM-as-judge
callable to run the identical comparison against a model.

```bash
python examples/compare_judges.py
```

The documents and tool calls in the demo are synthetic. This is a personal
project demonstrating production patterns with mock providers — see the
"Honest scope" section of the main [README](../README.md).
