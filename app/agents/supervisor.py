"""Supervisor: observes every executed step, critiques it and adapts the plan (REQ-22, REQ-23).

execute → observe → critique → replan. Deterministic critic rules are always available (offline and
as a safety net); in `llm` mode an optional LLM critic may propose an extra step when the rules see
nothing to fix. Replanning is bounded by `max_plan_steps`, `max_replans` and a fingerprint of
(agent, instruction) so the same step never runs twice and every turn terminates.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm.client import get_llm, load_prompt
from app.observability import span
from app.schemas import AgentResult, PlanDecision, Route, RouteStep

# The merchant talks about their own account/sales/machine: their data (support) is the right source.
OWN_DATA_RE = re.compile(
    r"\b(my|minha|meu|minhas|meus)\s+(card machine|machine|terminal|maquininha|account|conta|sales?|vendas?|"
    r"money|dinheiro|deposits?|dep[oó]sitos?|transactions?|transa[cç][oõ]es|transa[cç][aã]o)\b",
    re.IGNORECASE,
)
RAG_TOOL = "search_knowledge_base"
INSTRUCTION_CHARS = 200


class SupervisorDecision(BaseModel):
    """LLM critic output. Only `add_step`/`switch` change the plan; anything else keeps the rule result."""

    decision: Literal["continue", "add_step", "switch", "stop"]
    next_agent: Literal["knowledge", "support"] | None = None
    instruction: str = Field("", max_length=INSTRUCTION_CHARS)
    reason: str = ""


@dataclass
class PlanState:
    """Mutable plan of one turn: what is pending, what ran, and the replanning budget used."""

    pending: list[RouteStep]
    executed: list[tuple[RouteStep, AgentResult]] = field(default_factory=list)
    decisions: list[PlanDecision] = field(default_factory=list)
    fingerprints: set[tuple[str, str]] = field(default_factory=set)
    superseded: set[int] = field(default_factory=set)  # indexes of executed results replaced by a switch
    replans: int = 0

    def has(self, agent: Route) -> bool:
        return any(s.agent == agent for s, _ in self.executed) or any(s.agent == agent for s in self.pending)

    def active_results(self) -> list[AgentResult]:
        return [r for i, (_, r) in enumerate(self.executed) if i not in self.superseded]


@dataclass
class Review:
    decision: PlanDecision
    step: RouteStep | None = None  # step to add / switch to
    trigger: str | None = None  # escalation trigger for the ticket: agent_error | handoff


def fingerprint(step: RouteStep) -> tuple[str, str]:
    return step.agent.value, step.instruction.strip().lower()


def observe(result: AgentResult) -> str:
    """Human-readable, PII-free observation of one step."""
    ok = [tc.tool for tc in result.tool_calls if tc.ok]
    failed = [tc.tool for tc in result.tool_calls if not tc.ok]
    parts = [f"{result.agent}: confidence {result.confidence:.2f}"]
    if ok:
        parts.append(f"tools ok: {', '.join(ok)}")
    if failed:
        parts.append(f"tools failed: {', '.join(failed)}")
    parts.append(f"{len(result.sources)} source(s)")
    if result.needs_human:
        parts.append("asked for a human")
    if offline := offline_models(result):
        parts.append(f"offline terminal: {', '.join(offline)}")
    if codes := decline_codes(result):
        parts.append(f"decline code(s): {', '.join(codes)}")
    return "; ".join(parts)


def offline_models(result: AgentResult) -> list[str]:
    terminals = result.data.get("terminals") or []
    return sorted({str(t.get("model", "card machine")) for t in terminals if t.get("status") != "online"})


def decline_codes(result: AgentResult) -> list[str]:
    declined = result.data.get("declined") or []
    return sorted({str(tx["decline_code"]) for tx in declined if tx.get("decline_code")})


def has_evidence(result: AgentResult) -> bool:
    return bool(result.sources) or any(tc.ok and tc.tool != RAG_TOOL for tc in result.tool_calls)


def is_agent_error(result: AgentResult) -> bool:
    agent_failed = any(tc.tool == f"agent.{result.agent}" and not tc.ok for tc in result.tool_calls)
    return agent_failed or (result.confidence == 0 and any(not tc.ok for tc in result.tool_calls))


class Supervisor:
    name = "supervisor"

    def __init__(self) -> None:
        self.settings = get_settings()

    def review(
        self, state: PlanState, step: RouteStep, result: AgentResult, message: str, trace_id: str
    ) -> Review:
        """Critiques the step that just ran and returns how the plan should change."""
        number = len(state.executed)
        observation = observe(result)
        review = self._rules(state, step, result, message, number, observation)
        if review.decision.decision in ("continue", "stop") and self.settings.resolved_mode == "llm":
            review = self._llm_critic(state, message, number, observation, trace_id) or review
        with span(
            "supervisor", trace_id, step=number, agent=result.agent, decision=review.decision.decision,
            next_agent=review.decision.next_agent, reason=review.decision.reason,
        ):
            pass
        return review

    # Deterministic critic -----------------------------------------------------------------
    def _rules(
        self, state: PlanState, step: RouteStep, result: AgentResult, message: str, number: int, observation: str
    ) -> Review:
        def decide(kind: str, reason: str, next_step: RouteStep | None = None, trigger: str | None = None) -> Review:
            next_agent = next_step.agent.value if next_step else ("escalation" if kind == "escalate" else None)
            return Review(
                PlanDecision(step=number, agent=result.agent, observation=observation, decision=kind,  # type: ignore[arg-type]
                             reason=reason, next_agent=next_agent),
                step=next_step,
                trigger=trigger,
            )

        if is_agent_error(result):
            return decide("escalate", "the agent failed; a specialist must take over", trigger="agent_error")
        if result.needs_human:
            return decide("escalate", "the agent could not resolve it with the merchant's data", trigger="handoff")

        if result.agent == Route.SUPPORT.value and not state.has(Route.KNOWLEDGE):
            if models := offline_models(result):
                extra = RouteStep(
                    agent=Route.KNOWLEDGE,
                    instruction=f"official troubleshooting for an offline card machine ({', '.join(models)})",
                )
                if self._can_add(state, extra):
                    return decide("add_step", "offline terminal found: add official troubleshooting", extra)
            if codes := decline_codes(result):
                extra = RouteStep(
                    agent=Route.KNOWLEDGE,
                    instruction=f"what decline code {', '.join(codes)} means and how the merchant should proceed",
                )
                if self._can_add(state, extra):
                    return decide("add_step", "declined transaction found: explain the decline code", extra)

        rag_attempted = any(tc.tool == RAG_TOOL for tc in result.tool_calls)
        if result.agent == Route.KNOWLEDGE.value and rag_attempted and not has_evidence(result):
            if OWN_DATA_RE.search(message) and not state.has(Route.SUPPORT):
                target = RouteStep(agent=Route.SUPPORT, instruction="Use the merchant's data to diagnose/resolve")
                if self._can_add(state, target):
                    return decide("switch", "no official evidence and the merchant asks about their own data", target)
            return decide("escalate", "no official evidence to ground an answer", trigger="handoff")

        if result.confidence < self.settings.escalation_confidence:
            return decide("escalate", "confidence below the handoff threshold", trigger="handoff")
        if state.pending:
            return decide("continue", f"result is usable; next planned step: {state.pending[0].agent.value}")
        return decide("stop", "plan complete")

    def _can_add(self, state: PlanState, step: RouteStep) -> bool:
        return (
            state.replans < self.settings.max_replans
            and len(state.executed) + len(state.pending) < self.settings.max_plan_steps
            and fingerprint(step) not in state.fingerprints
            and all(fingerprint(step) != fingerprint(p) for p in state.pending)
        )

    # Optional LLM critic -------------------------------------------------------------------
    def _llm_critic(
        self, state: PlanState, message: str, number: int, observation: str, trace_id: str
    ) -> Review | None:
        if state.replans >= self.settings.max_replans:
            return None
        payload = json.dumps(
            {
                "message": message,
                "executed": [
                    {"agent": r.agent, "confidence": r.confidence, "answer": r.answer[:600],
                     "tools": [tc.tool for tc in r.tool_calls if tc.ok], "sources": len(r.sources)}
                    for _, r in state.executed
                ],
                "pending": [s.agent.value for s in state.pending],
            },
            ensure_ascii=False,
        )
        with span("supervisor.llm", trace_id) as s:
            try:
                out = get_llm().structured(
                    load_prompt("supervisor"), payload, SupervisorDecision, model=self.settings.router_model
                )
            except Exception as exc:  # noqa: BLE001 - the rule result stands
                s.update(path="rules", llm_error=repr(exc))
                return None
            if not isinstance(out, SupervisorDecision) or out.decision not in ("add_step", "switch") or not out.next_agent:
                s.update(path="rules")
                return None
            step = RouteStep(agent=Route(out.next_agent), instruction=out.instruction.strip()[:INSTRUCTION_CHARS])
            if not self._can_add(state, step) or (out.decision == "add_step" and state.has(step.agent)):
                s.update(path="rules", rejected=out.decision)
                return None
            s.update(path="llm", decision=out.decision)
        agent = state.executed[-1][1].agent
        return Review(
            PlanDecision(step=number, agent=agent, observation=observation, decision=out.decision,
                         reason=f"llm critic: {out.reason}"[:300], next_agent=step.agent.value),
            step=step,
        )

    # Applying a review ----------------------------------------------------------------------
    @staticmethod
    def apply(state: PlanState, review: Review) -> None:
        """Mutates the pending plan for add_step / switch; escalate/stop are handled by the caller."""
        kind = review.decision.decision
        if kind == "add_step" and review.step:
            state.pending.insert(0, review.step)
            state.replans += 1
        elif kind == "switch" and review.step:
            failed_agent = state.executed[-1][0].agent
            state.superseded.add(len(state.executed) - 1)
            state.pending = [review.step, *(s for s in state.pending if s.agent != failed_agent)]
            state.replans += 1
