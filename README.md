# Getnet Multi-Agent Support System

A multi-agent support service for Getnet merchants, exposed as one HTTP endpoint.

- **Router Agent** plans the work: one agent or an ordered sequence of agents.
- **Knowledge Agent** answers questions about Getnet products from a RAG index built on Getnet's
  official pages, and uses web tools (weather, exchange rates, web search) for general questions.
- **Customer Support Agent** resolves merchant-specific issues. Its tools read the merchant's own
  data: settlements, terminals, transactions. It can also open a ticket.
- **Human Escalation Agent** hands the case to a person when the system can't resolve it confidently.

It runs **with Claude** (Anthropic SDK: tool use + structured outputs) or **fully offline**
(deterministic heuristics + extractive answers). Tests, demos and evaluators therefore never need
an API key.

> Built with **Spec-Driven Development**. Read [`specs/`](specs/) first:
> [context & sources](specs/00-context-and-sources.md) ·
> [requirements](specs/01-requirements.md) ·
> [design](specs/02-design.md) ·
> [tasks](specs/03-tasks.md) ·
> [testing & evaluation](specs/04-testing-and-evaluation.md) ·
> [execution plan & coverage matrix](specs/05-execution-plan.md) ·
> [security & privacy (OWASP · LGPD)](specs/06-security-and-privacy.md) ·
> [**attempt 3: feedback → changes**](specs/07-feedback-v2.md)

### Attempt 3 — what changed after the 7.7/10 review

Same architecture and contract (`POST /chat {message, user_id}`), plus the five gaps the review
flagged, each traced requirement → design → task → test in [`specs/07`](specs/07-feedback-v2.md).
Compare tags: `git diff attempt-2...attempt-3`.

| Review gap | What exists now | Evidence |
|---|---|---|
| No authentication boundary (Security 5.5) | `X-API-Key` per merchant/operator (SHA-256 hashed, constant-time). Body `user_id` must match the key → **403**; other merchant's conversation → **404**; operator role for HITL endpoints | `tests/test_auth.py`, `scripts/smoke.sh` |
| No conversation memory (Memory 2.0) | SQLite `ConversationStore`: `conversation_id`, history in every agent context, rolling summary, per-step audit checkpoints, restart recovery of history/tickets/human replies (Docker volume), TTL + LGPD erasure | `tests/test_memory.py`, `tests/test_memory_flow.py` |
| Escalation didn't close HITL (Human Oversight 5.0) | Persisted ticket → conversation **interrupted** (`awaiting_human`) → operator lists, **claims**, **replies** → reply stored as a `human_agent` turn → next turn **resumes** with the human answer in the agents' context | `tests/test_hitl_api.py` |
| Plan-once orchestration (7.4) | **Supervisor** observes every step (confidence, tool failures, offline terminal, decline code, missing evidence) and decides `continue / add_step / switch / escalate`, bounded and loop-free; decisions returned in `plan_trace` | `tests/test_supervisor.py` |
| No real-model semantic eval (8.5) | Tooling: `--real --repeats N --judge` (repeated Claude runs, pass^k consistency), LLM judge on a different model with a calibration gate against 18 human-labelled answers (Cohen's κ ≥ 0.6), separate held-out set. **The real-model run is not part of this submission** (no valid API key at delivery); run `make judge-calibrate && make eval-real` to produce `reports/eval-real-*` | `tests/evals/test_judge.py`, `test_eval_real.py`, offline `reports/` |

---

## 1. Build, configure, run

### Docker (recommended)

```bash
./scripts/set_api_key.sh        # optional: stores ANTHROPIC_API_KEY in .env (hidden input) → LLM mode
docker compose up --build       # API on http://localhost:8000
```

Plain Docker: `docker build -t getnet-agents . && docker run -p 8000:8000 --env-file .env getnet-agents`

```bash
curl -s -X POST localhost:8000/chat -H 'Content-Type: application/json' -H 'X-API-Key: demo-cliente1988-key' \
  -d '{"message": "My card machine won'"'"'t connect to the internet, what should I do?", "user_id": "cliente1988"}'
./scripts/smoke.sh               # the 10 brief scenarios + auth checks against the running API
```

OpenAPI docs: http://localhost:8000/docs · Health: http://localhost:8000/health (reports `mode`).

### Local

```bash
make install        # .venv + dependencies
make ingest         # build the RAG index (data/index/)
make run            # uvicorn on :8000
```

### Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODE` | `auto` | `auto` = Claude when a credential exists, otherwise **offline**; force with `llm` / `offline` |
| `ANTHROPIC_API_KEY` | — | Claude credential |
| `LLM_MODEL` / `ROUTER_MODEL` | `claude-opus-5-5` / `claude-haiku-5-5` | Model for the agents / cheaper, faster routing model |
| `LLM_TIMEOUT_S` | `30` | Per-call timeout (falls back to offline on errors) |
| `INGEST_ONLINE` | `1` in Docker | Crawl the live Getnet pages in `data/sources.yaml` at build time (+ seed); `0` = seed only |
| `RATE_LIMIT_PER_MINUTE` | `30` | Requests per client IP per minute on `/chat` (429 above) |
| `EXPOSE_DOCS` | `true` | Set `false` in production to hide `/docs`, `/redoc`, `/openapi.json` |
| `RAG_TOP_K`, `RAG_MIN_SCORE` | `4`, `0.08` | Retrieval parameters |
| `ESCALATION_CONFIDENCE` | `0.45` | Below this confidence the request is handed to a human |

| `AUTH_REQUIRED` | `true` | API-key authentication (`false` only for local experiments) |
| `ALLOW_DEMO_KEYS` | `true` | The published demo keys authenticate (startup warning); set `false` in any real deployment |
| `API_KEYS_FILE` | `data/mock/api_keys.json` | Hashed demo keys → principal (merchant `user_id` or operator) |
| `STATE_DB` | `data/state/conversations.db` | SQLite store: conversations, checkpoints, HITL tickets (Docker volume `state`) |
| `MEMORY_HISTORY_TURNS` / `MEMORY_SUMMARY_AFTER` | `6` / `8` | Turns given to the agents / when older turns fold into the rolling summary |
| `CONVERSATION_TTL_DAYS` | `30` | Retention of stored (masked) conversations |
| `MAX_PLAN_STEPS` / `MAX_REPLANS` | `4` / `2` | Bounds of the supervisor's replanning |
| `JUDGE_MODEL` | `claude-sonnet-5-5` | LLM judge for the real-model eval (different from the generator) |

Mock merchants: `cliente1988` (bakery in Porto Alegre: one offline Get Smart, declined transactions,
settlements) and `cliente2024`. `cliente0000` is authenticated but has no profile → the system asks for a human.

**Demo API keys** (hashed in [`data/mock/api_keys.json`](data/mock/api_keys.json); production uses an
IdP/gateway behind the same dependency):

| Key | Principal |
|---|---|
| `demo-cliente1988-key` | merchant `cliente1988` |
| `demo-cliente2024-key` | merchant `cliente2024` |
| `demo-cliente0000-key` | merchant `cliente0000` (no profile) |
| `demo-operator-key` | human operator `op-demo` (HITL endpoints) |

### Endpoints

| Method & path | Who | Purpose |
|---|---|---|
| `POST /chat` | merchant | `{message, user_id, conversation_id?}` → answer + `conversation_id` + `plan_trace` |
| `GET /conversations/{id}` | owner merchant | Masked turns, summary, status, ticket (incl. the human reply) |
| `DELETE /conversations/{id}` | owner merchant | LGPD erasure of the conversation |
| `GET /operator/tickets?status=open` | operator | Human-handoff queue |
| `GET /operator/tickets/{id}` | operator | The case: ticket + masked conversation, incl. messages sent after the escalation |
| `POST /operator/tickets/{id}/claim` | operator | Take the case (409 if taken/resolved) |
| `POST /operator/tickets/{id}/reply` | operator (claim owner) | `{message, resolve}` → stored as `human_agent` turn, conversation resumes |
| `GET /health` | public | Liveness + mode |

## 2. Tests and evaluation

```bash
make test             # 262 tests, fully offline (no key, no network: HTTP and LLM are faked)
make eval             # golden-set release gate (offline, deterministic — CI)
python -m app.evaluation --set all            # golden + held-out report
make judge-calibrate  # LLM judge vs human labels (Cohen's κ ≥ 0.6 to be accepted) — needs a key
make eval-real        # real Claude: golden + held-out × 3 repeats + calibrated judge → reports/
```

| Layer | What it covers |
|---|---|
| Unit | Guardrails, PII masking, support/web tools, chunker, retriever, router heuristics, LLM tool loop (scripted fake SDK) |
| Contract | API schema, 422 validation, response shape, `X-Trace-Id` |
| Integration (orchestration) | Full request through guardrails → router → agent(s) → composition → output guardrails. Only the edges are replaced (fake LLM, mocked HTTP). Tests assert the **path** (route, agents, tools, sources, escalation), not only the text. Also covers failure injection: agent exception → 200 + handoff; LLM down → offline fallback |
| Evaluation | [`tests/evals/scenarios.yaml`](tests/evals/scenarios.yaml): the 10 brief scenarios + 6 adversarial cases (prompt injection, card cloning, human request, off-topic, PII, unknown user) |
| Memory / HITL / supervisor | `test_memory.py` (store, restart recovery, erasure), `test_memory_flow.py` (follow-ups, rolling summary, single ticket, interrupt, resume), `test_hitl_api.py` (operator claim/reply end to end), `test_supervisor.py` (each replan rule, bounds, fingerprint) |
| Identity | `test_auth.py`: 401/403/404 matrix, IDOR, operator role, hashed keys, rate limit per principal |
| Real-model eval | `tests/evals/heldout.yaml` (8 cases authored separately, never used for tuning), `judge_calibration.yaml` (18 human-labelled answers), `test_judge.py`, `test_eval_real.py` |

Current offline report: **16/16 cases**. Routing, tool selection, groundedness, safety and
escalation precision are all at **100%**. Held-out (8 unseen cases, reported only, not a gate): **7/8** offline — the miss is an untuned
Portuguese weather phrasing the offline keyword router doesn't catch (H06 is disclosed as contaminated, see `specs/07` §5).
Report: [`reports/eval-all-offline-*.md`](reports/). The gates are ≥90%, ≥90%, ≥85%, 100% and ≥90%.
Strategy, LLM-as-judge and production monitoring:
[`specs/04-testing-and-evaluation.md`](specs/04-testing-and-evaluation.md).

## 3. Orchestration architecture

```mermaid
flowchart LR
    U[Client] -->|POST /chat| API[FastAPI]
    API --> GI[Input guardrails<br/>PII mask · injection · harmful]
    GI -->|blocked| R0[Safe refusal]
    GI --> RT[Router Agent<br/>RoutePlan: steps + confidence]
    RT -->|knowledge| KA[Knowledge Agent]
    RT -->|support| SA[Customer Support Agent]
    RT -->|escalation| HE[Human Escalation Agent]
    KA --> RAG[(RAG index<br/>getnet.net + site.getnet.com.br + FAQ)]
    KA --> WEB[web_search · get_weather · get_exchange_rate]
    SA --> TOOLS[get_customer_profile · get_settlement_schedule<br/>get_terminal_status · get_recent_transactions<br/>create_support_ticket]
    KA & SA --> CO[Composer + output guardrails]
    CO -->|low confidence / agent asks / failure| HE
    CO --> API
```

### Agents

| Agent | Responsibility | Tools | LLM mode | Offline mode |
|---|---|---|---|---|
| Router | Entry point. Classifies the message and plans one agent or a sequence | — | Structured output (`RoutePlan`) with `ROUTER_MODEL` | Transparent PT/EN keyword rules |
| Knowledge | Getnet product Q&A grounded in RAG with citations; general questions via web tools | `search_knowledge_base`, `web_search`, `get_weather`, `get_exchange_rate` | Cited answer from numbered chunks, with a tool loop over the web tools | Extractive: most relevant official sentences + sources |
| Customer Support | Resolves merchant issues using the merchant's data | 5 tools (table above) | Tool-use loop. Must succeed in at least one tool call, otherwise falls back | Intent → tools → templated answer with real numbers; opens a ticket for offline terminals |
| Human Escalation | Structured handoff to a human operator | `create_handoff_ticket` | — | Protocol + support channels |

### Message workflow

1. **Input guardrails** ([`app/guardrails/input.py`](app/guardrails/input.py)) mask CPF/CNPJ, card
   numbers, e-mail and phone before anything reaches an LLM or the logs. They also block prompt
   injection and harmful requests such as card cloning or fraud bypass.
2. **Router** returns a `RoutePlan`. An explicit request for a human always escalates, whatever the
   LLM says. If the LLM fails, the heuristics take over.
3. **Orchestrator** ([`app/orchestrator.py`](app/orchestrator.py)) runs each step with an
   `AgentContext`, which carries the masked message, the step instruction and the **outputs of the
   previous steps**. That context is the data flow between agents. Example: *"machine won't connect"*
   → Support finds the offline Get Smart, gives tailored steps and opens a ticket → Knowledge adds the
   official troubleshooting guidance.
4. **Composition**: with two or more agents, the Claude composer merges the outputs (offline:
   merchant diagnosis first, then "Official guidance").
5. **Output guardrails** ([`app/guardrails/output.py`](app/guardrails/output.py)) mask any PII leaked
   into the answer, flag knowledge answers that have no sources (adds a disclaimer and lowers
   confidence) and flag empty answers.
6. **Human handoff** happens when the user asks for it, when an agent sets `needs_human` (unknown
   merchant, tool failure), when confidence falls below the threshold, or when an agent raises an
   exception. The API never returns a 500 because of an agent.

**Communication mechanism**: in-process orchestration with typed Pydantic messages (`RoutePlan`,
`AgentContext`, `AgentResult`). It is deterministic and traceable, and it needs no infrastructure.
The `Agent` contract is transport-agnostic, so the same messages could move to a queue or event bus.

### Adaptive orchestration (supervisor: observe → critique → replan)

The router's plan is a starting point, not a script. After **every** step the supervisor
([`app/agents/supervisor.py`](app/agents/supervisor.py)) looks at the result and decides:

| Observation | Decision |
|---|---|
| Support found an **offline terminal** / a **decline code**, and no knowledge step is planned | `add_step` → Knowledge with a targeted instruction (official troubleshooting / what code 51 means) |
| Knowledge found no evidence, but the question is about the merchant's own account | `switch` → Support |
| Agent raised / returned zero confidence, `needs_human`, low step confidence, or no evidence at all | `escalate` (single handoff) |
| Result is good | `continue` / `stop` |

Rules run in both modes (offline and as a safety net); in LLM mode a cheap Claude critic may propose
extra steps. Replanning is bounded (`MAX_PLAN_STEPS`, `MAX_REPLANS`) and a fingerprint stops the same
step from running twice. Every decision is returned in `plan_trace`.

### Conversation memory and human-in-the-loop

```mermaid
sequenceDiagram
    participant M as Merchant (X-API-Key)
    participant O as Orchestrator
    participant S as ConversationStore (SQLite)
    participant H as Operator (X-API-Key, role operator)
    M->>O: POST /chat {message, user_id, conversation_id?}
    O->>S: load history + rolling summary, append masked turn
    O->>O: router → agents ↔ supervisor (checkpoint per step)
    O->>S: escalation → ticket HUM-… (open), conversation awaiting_human
    M->>O: new message while awaiting_human
    O-->>M: interrupt: "case HUM-… is with a specialist" (agents paused)
    H->>S: GET /operator/tickets → claim → reply
    S->>S: reply stored as human_agent turn, ticket resolved, conversation active
    M->>O: next message
    O->>O: resume: agents see the specialist's reply in their context
```

- **Memory**: every answer returns a `conversation_id`; sending it back loads the last
  `MEMORY_HISTORY_TURNS` turns plus a rolling summary into every agent (router follow-ups like
  *"how do I fix it?"* resolve from memory). Only masked text is stored. State survives restarts
  (Docker volume `state`).
- **HITL**: a handoff persists a ticket with a case summary and **interrupts** the agents for that
  conversation (no duplicate tickets). The operator claims and replies through authenticated
  endpoints; the reply is masked, stored as a `human_agent` turn and the conversation **resumes**.

### Response

```json
{
  "trace_id": "9f2c…", "route": "support", "agents": ["router", "support", "knowledge"],
  "answer": "Your Get Smart (serial GS-0098812) is offline since … I opened ticket SUP-… Official guidance: …",
  "sources": [{"title": "Maquininha não conecta à internet (card machine won't connect / connectivity troubleshooting)",
               "url": "https://site.getnet.com.br/duvidas/operacional/"}],
  "tool_calls": [{"tool": "get_terminal_status", "ok": true}, {"tool": "create_support_ticket", "ok": true},
                 {"tool": "search_knowledge_base", "ok": true}],
  "confidence": 0.75, "escalated": false, "handoff_ticket": null,
  "guardrails": {"pii_masked": false, "blocked": false, "reason": null},
  "latency_ms": 12, "mode": "offline"
}
```

## 4. RAG pipeline (ingestion → storage → retrieval → generation)

- **Sources** ([`data/sources.yaml`](data/sources.yaml)): the suggested `getnet.net/en` and its
  solution pages, plus the Brazilian product pages and the FAQ (`site.getnet.com.br/duvidas/*`).
  The global site doesn't describe Get Clássica, Get Smart, Pix, crediário, antecipação or the
  Payment Link; the brief asks to *"look for other sources"*
  ([context](specs/00-context-and-sources.md)).
- **Ingestion** ([`app/rag/ingest.py`](app/rag/ingest.py)) crawls the live pages listed in
  `data/sources.yaml` at image build time (httpx + BeautifulSoup, nav/scripts removed: ~45 documents,
  ~350 chunks). It always adds a curated **seed corpus** ([`data/seed/`](data/seed/)): official facts,
  bilingual PT/EN, each with its source URL. The seed anchors the key answers and is the offline
  fallback, because pages that fail to fetch are skipped. Text is cut into chunks of ~800 characters
  with 150 of overlap, preferring paragraph and sentence boundaries. Evaluation stays at 16/16 on the
  crawled index.
- **Storage** ([`app/rag/store.py`](app/rag/store.py)): a TF-IDF index (word 1–2-grams with PT+EN
  stop words, plus char 3–5-grams), persisted in `data/index/` and built when the image is built.
- **Retrieval**: cosine top-k with a minimum score, and at least one content word must be shared
  with the question. Off-topic questions in PT or EN therefore return nothing and go to the web
  tools or to escalation.
- **Generation**: the LLM answers **only** from the numbered chunks, cites URLs and says when it
  doesn't know. Offline, the agent picks the most relevant official sentences (covering every term
  of the question) and lists the sources.
- The `Retriever` protocol is the swap point for dense embeddings or pgvector/OpenSearch in production.

## 5. How LLM tools are used

- **Structured outputs**: the Router uses `messages.parse(output_format=RoutePlan)` with a cheaper
  model; the composer uses `ComposedAnswer`.
- **Tool use**: Support and Knowledge run a manual tool loop ([`app/llm/client.py`](app/llm/client.py)).
  - All `tool_result`s of a turn go back in one message, and tool errors are returned with `is_error`.
  - The loop has an iteration budget. A half-finished answer (budget exhausted, `max_tokens`) is
    never returned: the agent falls back to its offline path instead.
- **Server-side `user_id` binding**: the model never chooses whose data it reads.
- **Prompts** are versioned in [`app/prompts/`](app/prompts/) (router, knowledge, support,
  escalation, composer). Each prompt sets the agent's role and rules, and treats user content as
  untrusted data, which is the defence against prompt injection.

## 6. Guardrails, reliability, observability

- **Guardrails**:
  - inputs and outputs as described above;
  - out-of-scope requests get a polite redirect;
  - sensitive topics (ombudsman, cancellation, chargeback, legal) go to a human.
- **Reliability**:
  - every external call has a timeout;
  - LLM errors fall back to offline mode, and web tools never raise;
  - agent exceptions become a human handoff;
  - the evaluation suite is a release gate.
- **Observability** ([`app/observability.py`](app/observability.py)):
  - one JSON log line per span (`guardrail.input`, `router`, `agent.*`, `composer`, `guardrail.output`);
  - each line carries `trace_id`, latency, route, steps and flags, and the trace id is also returned
    as `X-Trace-Id`;
  - production dashboards and alerts are described in [specs/04](specs/04-testing-and-evaluation.md) §4:
    containment and escalation rates, guardrail blocks, tool error rate, p95 latency, cost per
    request, retrieval-miss rate.

## 7. Security & privacy (OWASP · OWASP LLM · LGPD)

Full mapping: [`specs/06-security-and-privacy.md`](specs/06-security-and-privacy.md).

- **PII minimisation**:
  - CPF/CNPJ, card numbers, e-mail and phone are masked before any LLM call or log line.
  - Agents only ever see the masked text, and nothing is persisted.
  - Output masking runs on the final answer.
  - The public `tool_calls` list exposes tool name and status only.
- **Least agency**:
  - Tools are read-only (the only write is a mock ticket).
  - `user_id` is bound server-side and validated (`^[A-Za-z0-9_-]{1,64}$`).
  - In multi-step plans the knowledge LLM has no free-text web search, so merchant data from
    earlier steps cannot leave in a query.
- **Unbounded consumption**: messages are capped at 2,000 chars and plans at 3 steps; tool loops
  stop after 5 iterations; LLM calls have a 30 s timeout with 1 retry; `/chat` has a per-IP rate limit.
- **Hardening**:
  - `nosniff`, `DENY` and `no-store` headers on every response.
  - Generic errors only.
  - The image is non-root, with no dev deps or tests.
  - `.env` is git- and docker-ignored, and no secrets are in the history.
- **Documented limitations**:
  - No authentication. The brief's contract trusts `user_id`; production needs identity from a
    verified token.
  - LGPD art. 33 international transfer to the LLM provider requires a DPA or zero retention.
    Offline mode sends nothing out.

## 8. Design choices

| Decision | Why |
|---|---|
| Python + FastAPI | Suggested by the brief, best AI/RAG ecosystem, native OpenAPI |
| Own lightweight orchestrator with typed contracts (no LangGraph/CrewAI) | Full control and traceability with few dependencies; the contracts map 1:1 to a state graph if we need one later |
| Claude via the official SDK + offline mode | Strong tool use and structured outputs; offline mode keeps tests, CI and demos key-free |
| TF-IDF behind a `Retriever` interface | No model download, deterministic, fast Docker build; easy to swap for embeddings |
| Mock merchant repository behind tools | No real data available; the tool interface is the integration seam |
| Human Escalation as a 4th agent | Human in the loop by design, following Getnet's public AI principle that a human must always understand the AI's work |

**Known limitations**: no authentication (the `user_id` is trusted, as in the brief); support data
is mocked; regex-based PII and injection detection is best-effort; the LLM code paths are
unit-tested with a scripted fake SDK and need a key for live runs (see specs/06 §5).

## 9. Project layout

```
app/
  main.py · orchestrator.py · schemas.py · config.py · observability.py · evaluation.py
  agents/      router · knowledge · support · escalation
  tools/       support_tools (5 merchant tools) · web_tools (search, weather, FX)
  rag/         ingest · store
  llm/         client (Anthropic + offline)
  guardrails/  input · output
  prompts/     *.md (versioned system prompts)
data/          sources.yaml · seed/ (official facts) · mock/customers.json
tests/         unit, contract, orchestration, evals/
specs/         SDD documents
```
