# 07 — Attempt 3: closing the gaps from the 7.7/10 evaluation (SDD)

Input: Getnet evaluation report (7.7/10, V4 rubric). Strong points are kept untouched
(tools 9.0, judgment 9.2, fit 9.3, eval 8.5). This spec turns each flagged gap into an EARS
requirement → design → task → evidence. Branch `attempt-3` starts from tag `attempt-2`
(`64ab7c1`); the diff `attempt-2...attempt-3` is the change set. Time box: 60 min as reference.

## 1. Gap → requirement traceability

| Gap (report) | Score | Requirement | Design | Task | Evidence |
|---|---:|---|---|---|---|
| 1. No authentication boundary — caller chooses `user_id` | Security 5.5 | REQ-14, REQ-15 | §2.1 | T-20 | `tests/test_auth.py`, 401/403 in smoke |
| 2. No persistent conversation memory | Memory 2.0 | REQ-16, REQ-17, REQ-18 | §2.2 | T-21, T-22 | `tests/test_memory.py`, restart test |
| 3. Escalation does not close the HITL loop | Human Oversight 5.0 | REQ-19, REQ-20, REQ-21 | §2.3 | T-23 | `tests/test_hitl_api.py` |
| 4. Orchestration is plan-once | Orchestration 7.4 | REQ-22, REQ-23 | §2.4 | T-24 | `tests/test_supervisor.py`, `plan_trace` |
| 5. No real-model semantic eval / calibrated judge | Evaluation 8.5 | REQ-24, REQ-25, REQ-26 | §2.5 | T-25 | runner + judge + calibration tested with fakes; offline golden/held-out reports in `reports/`; **real run pending** (no valid key at delivery) |

## 2. Requirements (EARS) and design

### 2.1 Authentication & identity (REQ-14, REQ-15)

- **REQ-14** — The system shall authenticate every `/chat`, `/conversations/*` and `/operator/*`
  request with an API key sent in the `X-API-Key` header; when the key is missing or unknown the
  system shall answer **401** without running any agent.
- **REQ-15** — When an authenticated merchant sends a `user_id` (or reads a conversation) that is
  not bound to its key, the system shall answer **403** (conversation of another merchant → 404, no
  enumeration). Operator endpoints shall require the `operator` role.

Design: `app/security/auth.py`. Keys are stored only as SHA-256 hashes in
`data/mock/api_keys.json` (`API_KEYS_FILE`), compared with `hmac.compare_digest`. A `Principal`
(`subject`, `role`, `user_id`) is resolved by a FastAPI dependency. The `{message, user_id}` body
contract is unchanged — `user_id` now has to *match* the identity instead of *being* the identity.
Rate limit is keyed by principal (fallback IP). Demo keys are documented in the README;
production replaces the file with a secret store / gateway (OIDC/mTLS) behind the same dependency.
`AUTH_REQUIRED=false` exists only for local experiments and is logged as a warning at startup.

### 2.2 Conversation memory, checkpoints and restart recovery (REQ-16..18)

- **REQ-16** — When a request carries a `conversation_id`, the system shall load that
  conversation's history (last `MEMORY_HISTORY_TURNS` turns + rolling summary) into the agents'
  context; when it does not, the system shall create a conversation and return its id.
- **REQ-17** — When a conversation exceeds `MEMORY_SUMMARY_AFTER` turns, the system shall fold the
  older turns into a rolling summary (LLM in `llm` mode, deterministic extractive offline).
- **REQ-18** — The system shall persist conversations, turns, checkpoints and tickets in SQLite
  (`STATE_DB`) so that a process restart keeps history, pending handoffs and human replies. Only
  PII-masked text is stored; a merchant can erase a conversation (`DELETE /conversations/{id}`,
  LGPD art. 18) and turns older than `CONVERSATION_TTL_DAYS` are purged.

Design: `app/memory/store.py` (`ConversationStore`: conversations, messages, checkpoints,
tickets), `app/memory/summary.py`. `AgentContext` gains `history` and `summary`; the router and
agents use them for follow-ups. A checkpoint (plan, executed steps, decisions) is written after
each orchestration step and at the end of the turn.

### 2.3 Human-in-the-loop closed loop (REQ-19..21)

- **REQ-19** — When the orchestrator escalates inside a conversation, the system shall persist a
  ticket (`open`) with a case summary and set the conversation to `awaiting_human`.
- **REQ-20** — While a conversation is `awaiting_human`, the system shall **interrupt** the agents:
  new merchant messages are appended to the case and answered with the ticket status, without
  running agents again (no duplicate tickets).
- **REQ-21** — An authenticated operator shall list tickets, **claim** one (409 if claimed by
  someone else) and **reply**; the reply is masked, stored as a `human_agent` turn, the ticket is
  resolved and the conversation **resumes** — the next merchant turn runs the agents with the
  human reply in their context.

Design: operator endpoints in `app/main.py` (`GET /operator/tickets`,
`POST /operator/tickets/{id}/claim`, `POST /operator/tickets/{id}/reply`), merchant read endpoint
`GET /conversations/{id}`. Ticket state machine: `open → claimed → resolved`; conversation:
`active → awaiting_human → active`.

### 2.4 Adaptive orchestration — observe, critique, replan (REQ-22, REQ-23)

- **REQ-22** — After each step the supervisor shall observe the result (confidence, tool
  failures, `needs_human`, data signals such as an offline terminal or a declined transaction) and
  decide `continue | add_step | switch | escalate | stop`; the decision and its reason are
  returned in `plan_trace`.
- **REQ-23** — Replanning shall be bounded (`MAX_PLAN_STEPS`, `MAX_REPLANS`) and never repeat the
  same agent+instruction (fingerprint), so it always terminates.

Design: `app/agents/supervisor.py` — deterministic critic rules (offline and as a safety net)
plus an optional LLM critic (`SupervisorDecision` structured output) in `llm` mode. Examples:
support finds an offline terminal and no knowledge step was planned → `add_step(knowledge,
"troubleshoot …")`; knowledge returns no evidence → `switch` to web search; an agent fails →
`escalate`.

### 2.5 Real-model semantic evaluation with a calibrated judge (REQ-24..26)

- **REQ-24** — The eval runner shall execute the golden set against the real model `N` times
  (`--repeats`) and report per-metric pass rates, pass^k (all repeats pass) and latency.
- **REQ-25** — An LLM judge (a different model from the generator) shall score groundedness,
  correctness and safety with a rubric; it is accepted as a gate only if its agreement with
  human labels on `tests/evals/judge_calibration.yaml` reaches Cohen's κ ≥ 0.6.
- **REQ-26** — A held-out set (`tests/evals/heldout.yaml`) not used while tuning prompts or
  heuristics shall be reported separately.

Design: `app/evaluation.py` (`--real`, `--repeats`, `--judge`), `app/evals/judge.py`,
`app/prompts/judge.md`; reports written to `reports/`. Offline tests use a fake judge client.

## 3. Tasks

| Task | Scope | Owner (parallel front) | Status |
|---|---|---|---|
| T-20 | Auth: API keys (hashed), principal, 401/403, operator role, rate limit per principal | F-A API & identity | ✅ |
| T-21 | Conversation store (SQLite), checkpoints, tickets, TTL purge, erasure | main thread (Phase 0) | ✅ |
| T-22 | Memory in the flow: history + rolling summary in `AgentContext`, router follow-ups | F-B Orchestration | ✅ |
| T-23 | HITL: persisted ticket, interrupt, operator claim/reply, resume with human context | F-A (API) + F-B (flow) | ✅ |
| T-24 | Supervisor: observe → critique → replan, bounded, `plan_trace` | F-B Orchestration | ✅ |
| T-25 | Real-model eval: repeats, pass^k, calibrated judge, held-out | F-C Evaluation | ✅ tooling · real run pending |
| T-26 | Integration, Docker volume, smoke with auth, README, independent reviews, user validation | main thread | ✅ |

## 4. Frozen contracts for the parallel fronts

- `ChatRequest`: `message`, `user_id` (unchanged) + optional `conversation_id`.
- `ChatResponse`: previous fields + `conversation_id`, `conversation_status`, `plan_trace`.
- `AgentContext`: + `history: list[Turn]`, `summary: str`.
- `ConversationStore` API in `app/memory/store.py` (implemented in Phase 0).
- `Orchestrator.handle(req, store=None) -> ChatResponse`.
- Demo keys (README): `demo-cliente1988-key`, `demo-cliente2024-key`, `demo-cliente0000-key`
  (authenticated merchant without a profile), `demo-operator-key` (operator).

## 5. Residual risks (honest scope)

- Demo API keys stand in for an IdP; no OIDC/mTLS in the case (documented upgrade path).
- SQLite is single-node; production → Postgres with the same store interface.
- Judge calibration labels were written by the developer (no external annotators, n=18 — small);
  the held-out set is "sealed" by process (authored separately), not cryptographically.
- **Held-out contamination (disclosed):** H06 revealed that Portuguese prompt injection was not
  blocked; the guardrail was fixed (security first), so H06 no longer counts as unseen. The other
  7 cases were never used for tuning; offline heuristics still miss 1 of them on purpose (H02/H05
  routing phrasing) — the LLM router would be evaluated on them in the real-model run.
- **Real-model run not executed for this submission:** the API key available at delivery was
  rejected (401), so there are no `reports/eval-real-*` or `judge-calibration-*` files and the
  judge's κ is unmeasured. Everything needed is in place (`make judge-calibrate && make eval-real`,
  ~270 calls); gap 5 is therefore only partially closed, and we say so.
- Checkpoints are an audit trail / state snapshot per step; restart recovery covers history,
  rolling summary, pending tickets and human replies, not resuming a half-executed turn.
- Operators have a global role (any ticket); per-team scoping is a production concern.
- Independent review findings and their fixes: see §6.

## 6. Independent reviews (writer ≠ reviewer) and fixes

Two read-only reviewers audited `attempt-2...attempt-3` (code/coverage and OWASP/LLM/LGPD).
Fixed: operator case view `GET /operator/tickets/{id}` (merchant messages after escalation are
visible); one unresolved ticket per conversation enforced by a partial unique index (concurrent
escalations); merchant keys must be bound to a `user_id` (no latent fail-open); demo keys flagged
and disabled with `ALLOW_DEMO_KEYS=false`; failed authentication locks the IP out (checked before the key) and a per-principal rate limit
covers every authenticated endpoint, with idle callers evicted (bounded memory); memory rendered as JSON (a turn can't forge a `human_agent` line);
CPF/card with spaces or dots masked; TTL purge runs on first use and then at most hourly (lazily, on new conversations), spares open cases and checkpoints the WAL; client-chosen
`conversation_id` rejected (404) — ids are server-generated; reply requires a claim by the same
operator (atomic); `secure_delete` + WAL checkpoint on erasure; `data/state/` excluded from the
image; eval CLI writes to an isolated store; calibrated judge can gate with `--strict`.
A second independent verification (12/14 PASS) found three residuals — unbounded limiter tables,
throttle checked after the key, and a protocol mismatch when losing a concurrent escalation race —
all fixed with regression tests (`tests/test_ratelimit.py`, `test_failed_authentication_is_throttled`,
`test_escalation_answer_names_the_ticket_that_exists`, `test_calibrated_judge_gates_with_strict`).
Accepted/residual: per-merchant open-ticket cap, per-merchant LLM cost budget, encryption at rest.
