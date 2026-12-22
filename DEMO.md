# 5-Minute Demo — MCP Agent Gateway

Personal project, mock providers, local demo credentials only.
Run from repo root after: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`


## One-command alternative — Docker Compose

Instead of starting each service in its own terminal below:

```bash
docker compose up --build
```

That builds one image (`Dockerfile`, non-root user) and starts all seven
services — the three gateways (8000/8100/8200) and their mock upstreams
(9000/9100/9200/9300) — on the same ports this guide uses, so every curl
example below works unchanged. Gateways wait for their upstreams'
`/healthz` healthchecks (`depends_on: condition: service_healthy`) and
find them through the same env vars the code reads locally
(`MCP_DOWNSTREAM_URL`, `LLM_PROVIDER_URL`, `PRIMARY_MODEL_URL`,
`BACKUP_MODEL_URL`); only the hostnames change. The model router's
SQLite rate-limit DB lives in the container's `/tmp` and resets when the
container is recreated. Stop with `docker compose down`.
`tests/test_docker_compose.py` guards the wiring (service names, env
vars, ports) without needing Docker.

## 0:00–0:45 — Tests first (credibility)
```bash
pytest -v
```
Expected: 89 tests pass (gateway/router suites + 38 extension tests + 20 Compose wiring tests).
Say: "Every layer — validation, authorization, redaction, rate limiting, fallback, RAG, eval, HITL — has tests for its failure mode, not just the happy path."

## 0:45–1:30 — MCP server validation (Task 1)
```bash
python task1_mcp_server/manual_test.py
```
Expected: initialize + `tools/list` succeed; valid `get_customer_record` returns; invalid ID and negative refund rejected with JSON-RPC `-32602`.
Say: "Low-level MCP Server for exact schema/validation control; logs go to stderr so stdout stays pure protocol."

## 1:30–2:15 — Authorization before side effects (Task 2)
```bash
uvicorn task2_mcp_gateway.mock_downstream:app --port 9000   # terminal 1
uvicorn task2_mcp_gateway.gateway:app --port 8000           # terminal 2
curl -s -X POST http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer viewer-secret-token' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"admin_reset_key","arguments":{}}}'
```
Expected: `{"jsonrpc":"2.0","error":{"code":-32001,"message":"Unauthorized Tool Call"}}` — downstream never contacted. Re-run with `admin-secret-token` to see it forwarded.
Say: "Demo tokens only. The point is ordering: authorize before forwarding, so a blocked call can't create a side effect."

## 2:15–3:15 — Streaming PII redaction (Task 3)
```bash
uvicorn task3_llm_guardrail.mock_provider:app --port 9100   # terminal 1
uvicorn task3_llm_guardrail.gateway:app --port 8100         # terminal 2
curl -N -X POST http://127.0.0.1:8100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"demo"}],"stream":true}'
```
Expected: incremental SSE; content equivalent to `Hello. Email me at [REDACTED]. My SSN is [REDACTED]. Test card: [REDACTED]. Thanks.` — even though the mock splits PII across chunks.
Say: "Bounded 64-char carry buffer: catches split patterns, still streams, Luhn check avoids false card positives."

## 3:15–4:15 — Routing, fallback, rate limit (Task 4)
```bash
uvicorn task4_model_router.primary_provider:app --port 9200  # terminal 1
uvicorn task4_model_router.backup_provider:app --port 9300   # terminal 2
uvicorn task4_model_router.gateway:app --port 8200           # terminal 3
# normal
curl -s -X POST http://127.0.0.1:8200/v1/chat/completions -H 'Content-Type: application/json' \
  -H 'X-API-Key: tenant-demo' -d '{"messages":[{"role":"user","content":"hello"}],"max_tokens":100}'
# simulate primary 429 -> backup
curl -s -X POST http://127.0.0.1:8200/v1/chat/completions -H 'Content-Type: application/json' \
  -H 'X-API-Key: tenant-demo' -d '{"messages":[{"role":"user","content":"hello"}],"max_tokens":100,"_mock_primary":"429"}'
```
Expected: first `"_gateway":{"route":"primary"}`, second `"_gateway":{"route":"backup"}`. (`"500"` instead returns sanitized `UPSTREAM_UNAVAILABLE`, no fallback; overspend returns `TOKEN_RATE_LIMIT_EXCEEDED`.)
Say: "Fallback only on 429/timeout. Tenant limit 50k tokens/min, check-and-reserve in one SQLite transaction so concurrency can't overshoot."

## 4:15–5:00 — Extensions: RAG, eval, HITL (show code + tests)
```bash
pytest extensions/tests -v -k "retrieval or harness or approval or metrics"
```
Expected: hybrid retrieval finds relevant doc with citations; harness reports precision@k/groundedness/latency/cost; high-risk tool waits for approval; metrics summary shows p95/cost.
Say: "BM25 + TF-IDF fused with reciprocal-rank fusion; groundedness is a citation/overlap heuristic — honest scope, next step is judge-vs-human validation. HITL gate + append-only audit log for high-risk tools."

## Close (15s)
"Personal project, mock providers — the value is the production patterns and failure-mode tests around the agent, which is the same layer I work on professionally. Happy to go deep on any tradeoff."
