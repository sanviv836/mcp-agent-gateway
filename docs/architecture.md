# Architecture

This is a personal project that demonstrates the production patterns that sit
*around* an LLM agent: validation, authorization, guardrails, retrieval,
evaluation, human approval, routing, and observability. Providers are mocked
and credentials in the code are clearly labelled demo values — it is not a
shipped product and has no external end users.

## Request flow

```mermaid
flowchart LR
    C[Client] --> G1[Guardrails<br/>input validation, injection, PII]
    G1 --> R[Hybrid RAG<br/>BM25 + TF-IDF, RRF, citations]
    R --> MCP[MCP Gateway<br/>role authorization]
    MCP --> H{HITL gate<br/>high-risk tool?}
    H -->|approved / low-risk| MR[Model Router<br/>rate limit, fallback]
    H -->|rejected| A[(Audit log)]
    MR --> P[Primary provider]
    MR -->|429 / timeout| B[Backup provider]
    P --> G2[Guardrails<br/>output policy, PII]
    B --> G2
    G2 --> C
    MR -.-> O[Observability<br/>spans, p95, cost]
    R -.-> E[Evaluation harness<br/>precision@k, groundedness]
```

The ordering is deliberate. Cheap, deterministic checks run before anything
expensive or irreversible:

1. **Validate and authorize before side effects.** A blocked tool call never
   reaches the downstream service, so it cannot create a partial side effect.
2. **Retrieve before generating.** The model answers from cited chunks, which
   makes the answer checkable by the evaluation harness and by a human.
3. **Pause before high-risk actions.** Refunds, deletes, transfers, and
   admin tools wait for a human decision; reads do not.
4. **Route with a budget.** Token reservation happens before the provider
   call, and fallback is limited to transient failures (429/timeout) so a
   real upstream error is surfaced instead of silently retried elsewhere.

## Layers

| Layer | Code | Responsibility | Failure mode it guards |
|---|---|---|---|
| MCP server | `task1_mcp_server/server.py` | Strict Pydantic validation over stdio JSON-RPC | Malformed tool arguments reaching business logic (`-32602`) |
| Security gateway | `task2_mcp_gateway/gateway.py` | Role authorization for `admin_*` tools | Privileged tools invoked by a viewer-role caller |
| Streaming guardrail | `task3_llm_guardrail/redactor.py` | PII redaction across streamed chunks | An email/SSN/card split across two chunks leaking through |
| Model router | `task4_model_router/` | Per-tenant token budget, provider fallback | One tenant exhausting quota; retrying non-transient errors |
| Guardrails | `extensions/agent_gateway_ext/guardrails.py` | Injection detection, PII redaction, output policy, agent state machine | Prompt injection, secret leakage, invalid workflow transitions |
| Hybrid RAG | `extensions/agent_gateway_ext/rag.py` | Chunking, BM25 + TF-IDF, reciprocal-rank fusion, citations | Keyword-only or vector-only retrieval missing relevant chunks |
| Evaluation | `extensions/agent_gateway_ext/evaluation.py` | Golden cases, precision@k, groundedness, latency/cost | Shipping a retrieval or prompt change with no regression signal |
| HITL | `extensions/agent_gateway_ext/hitl.py` | Risk-tiered approval gate, append-only audit log | High-risk tool executing with no human decision or record |
| Observability | `extensions/agent_gateway_ext/observability.py` | Spans, structured logs, latency/cost metrics | No way to attribute latency or cost to a route |

## Key design choices

- **Dependency-free retrieval by default.** TF-IDF vectors keep the project
  runnable anywhere; `HybridRetriever` accepts an `embed_fn`, and
  `embeddings.py` provides an optional sentence-transformers backend behind
  that interface (lazy import, so the heavy dependency stays optional).
  The original query text is passed to the embedder, not tokenized terms,
  and inconsistent embedding dimensions fail loudly at index/query time.
  See [evaluation.md](evaluation.md) for how backends are compared on the
  same golden cases before either is recommended.
- **Reciprocal-rank fusion instead of score blending.** BM25 and TF-IDF
  scores live on different scales; fusing ranks avoids hand-tuned weights
  that break when the corpus changes.
- **Bounded carry buffer for streaming redaction.** Holding back a fixed
  tail of each chunk catches PII split across chunk boundaries while keeping
  the stream incremental; a Luhn check avoids redacting random digit runs.
- **Atomic token reservation.** The router checks and reserves a tenant's
  token budget in one SQLite transaction, so concurrent requests cannot
  overshoot the limit between check and spend.
- **Heuristic groundedness, stated plainly.** The score rewards citations
  plus source-token overlap. It is a regression signal, not a trained judge;
  validating it against human labels is on the [roadmap](../ROADMAP.md).

## What production would add

Real authentication and secret management, a distributed rate limiter,
provider-native tokenizers, persistent vector storage, and alerting on the
metrics the observability layer already emits. The roadmap tracks these as
issues rather than pretending they are done.
