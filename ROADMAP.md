# Roadmap

Planned work for this personal project, in rough priority order. Each item is
tracked as a GitHub issue; this file is the readable summary. Items move to
"Done" only when the code and tests actually land — nothing here is claimed
before it exists.

## Next

- [ ] **CI workflow** — run the full `pytest -v` suite on push and pull
  request so the test count in the README is enforced, not just stated.

## Later

- [ ] **Persistent vector store** — optional on-disk index so retrieval
  survives restarts, with the in-memory index kept for tests.
- [ ] **Per-tenant cost dashboard data** — export the observability metrics
  summary as JSON for charting route-level latency and cost.
- [ ] **More golden cases** — grow the evaluation set from failure examples,
  including adversarial queries (injection attempts, out-of-scope questions).

## Done

- [x] MCP server with strict validation, role-authorization gateway,
  streaming PII redaction, token-aware model router with fallback.
- [x] Extension layers: guardrails, hybrid RAG with citations, evaluation
  harness, human-in-the-loop approvals with audit log, observability.
- [x] Runnable end-to-end demo (`examples/demo.py`) and architecture /
  evaluation documentation (`docs/`).
- [x] Judge comparison — `compare_groundedness_judges()` in
  `extensions/agent_gateway_ext/judge.py` scores the same answers with the
  citation/overlap heuristic and any external judge callable (LLM-as-judge
  or human labels), reporting agreement rate and a disagreement queue for
  human review; neither scorer is treated as ground truth, and out-of-range
  judge scores are rejected instead of clamped. Demo:
  `python examples/compare_judges.py` (scripted judge, no network).
- [x] Sentence-transformers embedding option — optional backend in
  `extensions/agent_gateway_ext/embeddings.py` behind the `embed_fn`
  interface, TF-IDF kept as the dependency-free default, with
  `compare_embedding_backends()` and `examples/compare_embeddings.py` to
  score both on the same golden cases before recommending either.
- [x] Structured audit-log viewer — `extensions/agent_gateway_ext/audit_viewer.py`
  filters the HITL audit JSONL by tool, risk level, and decision
  (`--tool/--risk/--decision/--event`, `--json`, `--summary`). Decided
  entries carry no risk field, so risk filtering joins on `request_id`
  with the submitted entry instead of dropping human decisions;
  malformed lines fail with a line number rather than being skipped.
- [x] Docker Compose demo — `docker compose up --build` starts all three
  gateways plus their mock upstreams on the `DEMO.md` ports, healthcheck-
  gated (`/healthz` on every service, `depends_on: service_healthy`),
  upstream URLs via the same env vars the code reads locally.
  `tests/test_docker_compose.py` checks the wiring against the code so it
  cannot rot silently when a module or env var is renamed.
