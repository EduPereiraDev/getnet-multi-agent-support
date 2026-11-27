"""Orchestrator: memory → guardrails → HITL interrupt → router plan → supervised agent steps
(execute → observe → critique → replan) → composition → output guardrails → single handoff → memory."""

import json
import time

from pydantic import BaseModel

from app.agents.escalation import EscalationAgent
from app.agents.knowledge import KnowledgeAgent
from app.agents.router import RouterAgent
from app.agents.supervisor import PlanState, Supervisor, fingerprint
from app.agents.support import SupportAgent
from app.config import get_settings
from app.guardrails.input import check_input
from app.guardrails.output import check_output, has_content
from app.llm.client import get_llm, load_prompt
from app.memory.store import ConversationStore, get_store
from app.memory.summary import BLOCKED_PLACEHOLDER, last_human_reply, maybe_summarize, render_memory
from app.observability import new_trace_id, span
from app.schemas import (
    AgentContext,
    AgentResult,
    ChatRequest,
    ChatResponse,
    ConversationStatus,
    GuardrailReport,
    PlanDecision,
    Route,
    Ticket,
    ToolCall,
)

BLOCKED_ANSWER = (
    "I can't help with that request. I can answer questions about Getnet products and services "
    "or help with your account, card machine, sales and settlements."
)
OUT_OF_SCOPE_ANSWER = (
    "I'm Getnet's assistant. I can help with Getnet products (card machines, Pix, Payment Link, "
    "crediário, receivables advance), your account and sales, or general questions like weather and "
    "exchange rates. Could you rephrase your question?"
)
RESUME_PREFIX = "Your Getnet specialist replied: "
RESUME_OUT_OF_SCOPE = "Is there anything else I can help you with?"


def interrupt_answer(ticket: Ticket) -> str:
    status = (
        "A specialist has already picked it up and is working on it."
        if ticket.status == "claimed"
        else "It is in the queue for the next available specialist."
    )
    return (
        f"Your case {ticket.id} is with a Getnet specialist. {status} I've added your message to the case; "
        "the specialist's reply will appear in this conversation. "
        "Urgent? 4002-4000 (capitals) or 0800-648-8000, 6am–10pm."
    )


class ComposedAnswer(BaseModel):
    answer: str


def compose_offline(results: list[AgentResult]) -> str:
    """Merchant-specific diagnosis first, then official guidance from the knowledge agent."""
    support = [r.answer for r in results if r.agent != "knowledge" and r.answer.strip()]
    knowledge = [r.answer for r in results if r.agent == "knowledge" and has_content(r.answer)]
    parts = list(support)
    if knowledge:
        guidance = "\n\n".join(knowledge)
        # The knowledge agent already titles follow-up guidance; only add a heading when it didn't.
        parts.append(guidance if guidance.startswith("Official") else "Official guidance:\n" + guidance)
    return "\n\n".join(parts)


class Orchestrator:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.router = RouterAgent()
        self.supervisor = Supervisor()
        self.agents = {
            Route.KNOWLEDGE: KnowledgeAgent(),
            Route.SUPPORT: SupportAgent(),
            Route.ESCALATION: EscalationAgent(),
        }

    def handle(self, req: ChatRequest, store: ConversationStore | None = None) -> ChatResponse:
        start = time.perf_counter()
        trace_id = new_trace_id()
        mode = self.settings.resolved_mode
        store = store or get_store()
        # Ownership first: ConversationForbidden propagates before any agent runs (API maps it to 404).
        conv = store.get_or_create(req.conversation_id, req.user_id)

        with span("guardrail.input", trace_id) as s:
            check = check_input(req.message)
            s.update(blocked=check.blocked, reason=check.reason, pii=check.pii_found)
        guard = GuardrailReport(pii_masked=bool(check.pii_found), blocked=check.blocked, reason=check.reason)

        # History excludes the current message (it travels as `masked_message`). Only masked text is stored.
        history = store.history(conv.id, self.settings.memory_history_turns)
        store.append(conv.id, "user", BLOCKED_PLACEHOLDER if check.blocked else check.masked_message, trace_id)

        def respond(answer: str, route: Route, agents: list[str], results: list[AgentResult],
                    confidence: float, trace: list[PlanDecision], escalated: bool = False,
                    ticket: str | None = None, status: ConversationStatus = "active") -> ChatResponse:
            store.append(conv.id, "assistant", answer, trace_id)
            maybe_summarize(store, conv.id, req.user_id)
            return ChatResponse(
                trace_id=trace_id,
                answer=answer,
                route=route,
                agents=agents,
                sources=list({src.url: src for r in results for src in r.sources}.values()),
                # Public trace = tool name + status only. Model-written args and raw exception text may carry
                # PII or internals (LLM02/LGPD), so they stay out of the response (raw text stays in span logs).
                tool_calls=[
                    tc.model_copy(update={"args": {}, "error": "tool_error" if tc.error else None})
                    for r in results
                    for tc in r.tool_calls
                ],
                confidence=round(confidence, 2),
                escalated=escalated,
                handoff_ticket=ticket,
                guardrails=guard,
                latency_ms=int((time.perf_counter() - start) * 1000),
                mode=mode,
                conversation_id=conv.id,
                conversation_status=status,
                plan_trace=trace,
            )

        if check.blocked:
            trace = [PlanDecision(step=0, agent="guardrails", observation=f"input blocked ({check.reason})",
                                  decision="stop", reason="request refused before any agent ran")]
            return respond(BLOCKED_ANSWER, Route.BLOCKED, ["guardrails"], [], 1.0, trace, status=conv.status)

        # HITL interrupt: while a specialist owns the case, agents do not run and no new ticket is created.
        open_ticket = store.open_ticket_for(conv.id)
        if open_ticket is not None:
            trace = [PlanDecision(step=0, agent="supervisor", decision="interrupt",
                                  observation=f"case {open_ticket.id} is "
                                  + ("claimed by a specialist" if open_ticket.status == "claimed" else "queued for a specialist"),
                                  reason="conversation awaiting human: message added to the case, agents paused")]
            with span("supervisor", trace_id, step=0, decision="interrupt", ticket=open_ticket.id):
                pass
            self._checkpoint(store, conv.id, trace_id, [], None, trace, "interrupted")
            return respond(interrupt_answer(open_ticket), Route.ESCALATION, ["hitl"], [], 1.0, trace,
                           escalated=True, ticket=open_ticket.id, status="awaiting_human")

        trace: list[PlanDecision] = []
        human_reply = last_human_reply(history)
        if human_reply is not None:
            trace.append(PlanDecision(step=0, agent="supervisor", decision="resume",
                                      observation="a Getnet specialist replied and resolved the case",
                                      reason="agents resume with the specialist's reply in their context"))

        with span("router", trace_id) as s:
            plan = self.router.plan(check.masked_message, history, conv.summary)
            s.update(steps=[st.agent.value for st in plan.steps], confidence=plan.confidence,
                     follow_up=plan.rationale.endswith("conversation memory"))

        if plan.primary == Route.OUT_OF_SCOPE:
            trace.append(PlanDecision(step=0, agent="router", observation="no supported intent",
                                      decision="stop", reason="out of scope"))
            answer = OUT_OF_SCOPE_ANSWER
            if human_reply is not None:
                answer = f"{RESUME_PREFIX}{human_reply}\n\n{RESUME_OUT_OF_SCOPE}"
            return respond(check_output(answer, []).answer, Route.OUT_OF_SCOPE, ["router"], [],
                           plan.confidence, trace)

        def context(instruction: str = "", previous: list[AgentResult] | None = None) -> AgentContext:
            return AgentContext(trace_id=trace_id, user_id=req.user_id, masked_message=check.masked_message,
                                instruction=instruction, previous=previous or [], history=history,
                                summary=conv.summary)

        state = PlanState(pending=list(plan.steps))
        handoff: list[AgentResult] = []  # at most one escalation result per turn (single ticket path)
        triggers: list[str] = []

        def escalate(trigger: str) -> None:
            if handoff:
                return
            ctx = context(f"handoff trigger: {trigger}", state.active_results())
            handoff.append(self._run_agent(Route.ESCALATION, ctx, trigger=trigger))
            triggers.append(trigger)

        while state.pending:
            if len(state.executed) >= self.settings.max_plan_steps:
                trace.append(PlanDecision(step=len(state.executed), agent="supervisor", decision="stop",
                                          observation=f"{len(state.pending)} step(s) left unexecuted",
                                          reason="step budget exhausted (max_plan_steps)"))
                break
            step = state.pending.pop(0)
            if fingerprint(step) in state.fingerprints:
                continue  # the same agent+instruction never runs twice
            state.fingerprints.add(fingerprint(step))
            if step.agent == Route.ESCALATION:
                trace.append(PlanDecision(step=len(state.executed) + 1, agent="router", decision="escalate",
                                          observation="the plan asks for a human handoff",
                                          reason="explicit human/sensitive request", next_agent="escalation"))
                escalate("explicit")
                break
            result = self._run_agent(step.agent, context(step.instruction, state.active_results()))
            state.executed.append((step, result))
            review = self.supervisor.review(state, step, result, check.masked_message, trace_id)
            trace.append(review.decision)
            Supervisor.apply(state, review)
            self._checkpoint(store, conv.id, trace_id, plan.steps, state, trace, "running")
            if review.decision.decision == "escalate":
                escalate(review.trigger or "handoff")
                break
            if review.decision.decision == "stop":
                break

        results = state.active_results()
        # Safety net: low router/step confidence still hands off even if no rule fired.
        confidence = min(plan.confidence, *(r.confidence for r in results)) if results else plan.confidence
        if not handoff and confidence < self.settings.escalation_confidence:
            trace.append(PlanDecision(step=len(state.executed), agent="supervisor", decision="escalate",
                                      observation=f"overall confidence {confidence:.2f}",
                                      reason="below the handoff threshold", next_agent="escalation"))
            escalate("handoff")

        answer = ""
        if results:
            answer, by_llm = self._compose(results, check.masked_message, trace_id, history, conv.summary)
            if human_reply is not None and not by_llm:
                # The human answer visibly returns into the agent flow (the LLM composer gets it via history).
                answer = f"{RESUME_PREFIX}{human_reply}\n\n{answer}"
            with span("guardrail.output", trace_id) as s:
                out = check_output(answer, results)
                s.update(flags=out.flags, pii_masked=out.pii_masked, penalty=out.confidence_penalty)
            answer = out.answer
            confidence = max(0.0, confidence - out.confidence_penalty)
            if not handoff and confidence < self.settings.escalation_confidence:
                trace.append(PlanDecision(step=len(state.executed), agent="supervisor", decision="escalate",
                                          observation=f"output guardrail flags: {', '.join(out.flags) or 'none'}",
                                          reason="confidence below threshold after output checks",
                                          next_agent="escalation"))
                escalate("output_guardrail")

        all_results = [r for _, r in state.executed] + handoff
        answer = "\n\n".join(part for part in [answer, *(r.answer for r in handoff if r.answer)] if part)
        ticket_id = next((r.data["handoff_ticket"] for r in handoff if "handoff_ticket" in r.data), None)
        status: ConversationStatus = "active"
        if ticket_id:
            stored_id = store.create_ticket(ticket_id, conv.id, req.user_id, reason=triggers[0],
                                            summary=handoff[0].data.get("case_summary", check.masked_message)).id
            if stored_id != ticket_id:  # lost a concurrent escalation race: show the case that really exists
                answer = answer.replace(ticket_id, stored_id)
                ticket_id = stored_id
            store.set_status(conv.id, "awaiting_human")
            status = "awaiting_human"
        self._checkpoint(store, conv.id, trace_id, plan.steps, state, trace, "escalated" if ticket_id else "done")
        return respond(
            answer,
            plan.primary,
            ["router", *[r.agent for r in all_results]],
            all_results,
            confidence,
            trace,
            escalated=ticket_id is not None,
            ticket=ticket_id,
            status=status,
        )

    @staticmethod
    def _checkpoint(store: ConversationStore, conversation_id: str, trace_id: str, plan: list,
                    state: PlanState | None, trace: list[PlanDecision], status: str) -> None:
        """Resumable snapshot of the turn: plan, executed steps (no answers/PII) and supervisor decisions."""
        store.save_checkpoint(conversation_id, trace_id, {
            "plan": [{"agent": s.agent.value, "instruction": s.instruction} for s in plan],
            "pending": [s.agent.value for s in state.pending] if state else [],
            "executed": [
                {"agent": r.agent, "confidence": r.confidence, "superseded": i in state.superseded,
                 "tools": [{"tool": tc.tool, "ok": tc.ok} for tc in r.tool_calls]}
                for i, (_, r) in enumerate(state.executed)
            ] if state else [],
            "decisions": [d.model_dump() for d in trace],
            "status": status,
        })

    def _run_agent(self, route: Route, ctx: AgentContext, **fields: str) -> AgentResult:
        """Runs one agent step; any failure becomes a zero-confidence result that forces a handoff."""
        with span(f"agent.{route.value}", ctx.trace_id, **fields) as s:
            try:
                return self.agents[route].run(ctx)
            except Exception as exc:  # noqa: BLE001 - an agent failure must never 500 the API
                s.update(agent_error=repr(exc))
                return AgentResult(
                    agent=route.value,
                    answer="",
                    confidence=0.0,
                    needs_human=True,
                    tool_calls=[ToolCall(tool=f"agent.{route.value}", ok=False, error=repr(exc))],
                )

    def _compose(self, results: list[AgentResult], masked_message: str, trace_id: str,
                 history: list | None = None, summary: str = "") -> tuple[str, bool]:
        """Returns (answer, composed_by_llm)."""
        if len(results) < 2:
            return (results[0].answer if results else ""), False
        if self.settings.resolved_mode == "llm":
            payload = json.dumps(
                {
                    "question": masked_message,
                    "conversation_memory": render_memory(history or [], summary),
                    "steps": [r.model_dump(include={"agent", "answer", "sources"}) for r in results],
                },
                ensure_ascii=False,
            )
            with span("composer", trace_id) as s:
                try:
                    composed = get_llm().structured(load_prompt("composer"), payload, ComposedAnswer)
                    if isinstance(composed, ComposedAnswer) and composed.answer.strip():
                        s.update(path="llm")
                        return composed.answer, True
                except Exception as exc:  # noqa: BLE001 - fall back to deterministic composition
                    s.update(path="offline", llm_error=repr(exc))
        return compose_offline(results), False
