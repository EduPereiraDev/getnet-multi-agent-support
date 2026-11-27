"""Supervisor: observe → critique → replan rules, bounds, fingerprints and LLM critic fallback (REQ-22/23)."""

import pytest

import app.agents.supervisor as sup_mod
from app.agents.knowledge import KnowledgeAgent
from app.agents.router import RouterAgent
from app.agents.supervisor import PlanState, Supervisor, SupervisorDecision, fingerprint
from app.agents.support import SupportAgent
from app.config import get_settings
from app.llm.client import LLMUnavailable, load_prompt
from app.memory.store import ConversationStore
from app.orchestrator import Orchestrator
from app.schemas import AgentResult, ChatRequest, Route, RoutePlan, RouteStep, Source, ToolCall

SUPPORT = RouteStep(agent=Route.SUPPORT, instruction="Use the merchant's data to diagnose/resolve")
KNOWLEDGE = RouteStep(agent=Route.KNOWLEDGE, instruction="Answer from the Getnet knowledge base")
OFFLINE = {"terminals": [{"model": "Get Smart", "serial": "GS-1", "status": "offline"},
                         {"model": "Get Clássica", "serial": "GC-1", "status": "online"}]}
DECLINED = {"declined": [{"id": "TX1", "decline_code": "51"}, {"id": "TX2", "decline_code": "DUP"}]}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "offline")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def store(tmp_path):
    return ConversationStore(tmp_path / "s.db")


class FakeLLM:
    mode = "llm"

    def __init__(self, result=None, error: Exception | None = None):
        self.result, self.error, self.calls = result, error, []

    def structured(self, system, user, schema, model=None):
        self.calls.append((schema, model))
        if self.error:
            raise self.error
        return self.result


def _support(data=None, **kw) -> AgentResult:
    return AgentResult(agent="support", answer="diagnosis", confidence=kw.pop("confidence", 0.8),
                       tool_calls=[ToolCall(tool="get_terminal_status", ok=True)], data=data or {}, **kw)


def _knowledge(evidence: bool) -> AgentResult:
    return AgentResult(
        agent="knowledge",
        answer="Official guidance" if evidence else "I couldn't find this in Getnet's official content.",
        sources=[Source(title="FAQ", url="https://site.getnet.com.br/duvidas")] if evidence else [],
        tool_calls=[ToolCall(tool="search_knowledge_base", ok=True)],
        confidence=0.75 if evidence else 0.6,
    )


def _review(step: RouteStep, result: AgentResult, pending=(), message="help", state: PlanState | None = None):
    state = state or PlanState(pending=list(pending))
    state.fingerprints.add(fingerprint(step))
    state.executed.append((step, result))
    return state, Supervisor().review(state, step, result, message, "trace")


# --- Deterministic critic rules ----------------------------------------------------------


def test_agent_error_escalates():
    failed = AgentResult(agent="support", answer="", confidence=0.0, needs_human=True,
                         tool_calls=[ToolCall(tool="agent.support", ok=False, error="boom")])
    _, review = _review(SUPPORT, failed)
    assert review.decision.decision == "escalate" and review.trigger == "agent_error"
    assert review.decision.next_agent == "escalation"
    assert "tools failed: agent.support" in review.decision.observation


def test_needs_human_escalates_as_handoff():
    _, review = _review(SUPPORT, _support(confidence=0.2, needs_human=True))
    assert review.decision.decision == "escalate" and review.trigger == "handoff"


def test_offline_terminal_adds_troubleshooting_step():
    state, review = _review(SUPPORT, _support(OFFLINE))
    assert review.decision.decision == "add_step" and review.decision.next_agent == "knowledge"
    assert review.step.instruction == "official troubleshooting for an offline card machine (Get Smart)"
    assert "offline terminal: Get Smart" in review.decision.observation
    Supervisor.apply(state, review)
    assert state.pending[0] == review.step and state.replans == 1


def test_offline_terminal_with_knowledge_pending_continues():
    _, review = _review(SUPPORT, _support(OFFLINE), pending=[KNOWLEDGE])
    assert review.decision.decision == "continue"


def test_decline_code_adds_explanation_step():
    _, review = _review(SUPPORT, _support(DECLINED))
    assert review.decision.decision == "add_step"
    assert review.step.instruction == "what decline code 51, DUP means and how the merchant should proceed"


def test_knowledge_without_evidence_switches_to_support_for_own_data():
    state, review = _review(KNOWLEDGE, _knowledge(False), message="Where is the money from my sales?")
    assert review.decision.decision == "switch" and review.step.agent == Route.SUPPORT
    Supervisor.apply(state, review)
    assert state.superseded == {0} and state.pending[0].agent == Route.SUPPORT
    assert state.active_results() == []


def test_knowledge_without_evidence_escalates_otherwise():
    _, review = _review(KNOWLEDGE, _knowledge(False), message="Does Getnet sell gift cards?")
    assert review.decision.decision == "escalate" and review.trigger == "handoff"


def test_good_result_continues_then_stops():
    _, review = _review(SUPPORT, _support({"settlements": {}}), pending=[KNOWLEDGE])
    assert review.decision.decision == "continue"
    _, review = _review(KNOWLEDGE, _knowledge(True))
    assert review.decision.decision == "stop" and review.decision.reason == "plan complete"


# --- Bounds and fingerprints -------------------------------------------------------------


def test_replan_budget_blocks_add_step(monkeypatch):
    monkeypatch.setattr(get_settings(), "max_replans", 0)
    _, review = _review(SUPPORT, _support(OFFLINE))
    assert review.decision.decision == "stop"


def test_step_budget_blocks_add_step(monkeypatch):
    monkeypatch.setattr(get_settings(), "max_plan_steps", 1)
    _, review = _review(SUPPORT, _support(OFFLINE))
    assert review.decision.decision == "stop"


def test_fingerprint_blocks_repeating_a_step():
    extra = RouteStep(agent=Route.KNOWLEDGE,
                      instruction="official troubleshooting for an offline card machine (Get Smart)")
    state = PlanState(pending=[])
    state.fingerprints.add(fingerprint(extra))
    _, review = _review(SUPPORT, _support(OFFLINE), state=state)
    assert review.decision.decision == "stop"


def test_switch_without_budget_escalates(monkeypatch):
    monkeypatch.setattr(get_settings(), "max_replans", 0)
    _, review = _review(KNOWLEDGE, _knowledge(False), message="Where is my money?")
    assert review.decision.decision == "escalate"


def test_replanning_always_terminates(monkeypatch, store):
    """A switch drops the failed agent's remaining steps, so a looping-prone plan ends after one replan."""
    monkeypatch.setattr(SupportAgent, "run", lambda self, ctx: _support(OFFLINE))
    monkeypatch.setattr(KnowledgeAgent, "run", lambda self, ctx: _knowledge(False))
    monkeypatch.setattr(RouterAgent, "plan", lambda self, *a, **k: RoutePlan(
        steps=[RouteStep(agent=Route.KNOWLEDGE, instruction=f"q{i}") for i in range(3)], confidence=0.8))
    res = Orchestrator().handle(ChatRequest(message="my machine is down", user_id="cliente1988"), store)
    assert [d.decision for d in res.plan_trace] == ["switch", "stop"]  # other knowledge steps dropped
    assert res.agents == ["router", "knowledge", "support"]


def test_endless_llm_replans_are_bounded(monkeypatch, store):
    """An LLM critic that always wants another step is cut by max_plan_steps / max_replans."""
    monkeypatch.setenv("LLM_MODE", "llm")
    get_settings.cache_clear()
    monkeypatch.setattr(get_settings(), "max_replans", 50)
    counter = iter(range(1000))

    class Endless(FakeLLM):
        def structured(self, system, user, schema, model=None):
            n = next(counter)
            return SupervisorDecision(decision="switch", next_agent="support" if n % 2 else "knowledge",
                                      instruction=f"try again {n}")

    monkeypatch.setattr(sup_mod, "get_llm", lambda: Endless())
    monkeypatch.setattr(SupportAgent, "run", lambda self, ctx: _support({"settlements": {}}))
    monkeypatch.setattr(KnowledgeAgent, "run", lambda self, ctx: _knowledge(True))
    res = Orchestrator().handle(ChatRequest(message="Getnet fees?", user_id="cliente1988"), store)
    steps = [d for d in res.plan_trace if d.step > 0]
    assert len(steps) == get_settings().max_plan_steps
    assert steps[-1].decision == "stop"


def test_duplicate_planned_steps_run_once(monkeypatch, store):
    calls = []
    monkeypatch.setattr(KnowledgeAgent, "run", lambda self, ctx: calls.append(ctx.instruction) or _knowledge(True))
    monkeypatch.setattr(RouterAgent, "plan", lambda self, *a, **k: RoutePlan(steps=[KNOWLEDGE, KNOWLEDGE],
                                                                            confidence=0.8))
    Orchestrator().handle(ChatRequest(message="Getnet fees?", user_id="cliente1988"), store)
    assert len(calls) == 1


# --- Integration with the orchestrator ---------------------------------------------------


def test_offline_terminal_replans_in_orchestrator(store):
    res = Orchestrator().handle(ChatRequest(message="My card machine is offline", user_id="cliente1988"), store)
    assert res.agents == ["router", "support", "knowledge"]
    assert [d.decision for d in res.plan_trace] == ["add_step", "stop"]
    assert "Official Getnet guidance" in res.answer and res.sources
    assert not res.escalated
    checkpoint = store.last_checkpoint(res.conversation_id)
    assert checkpoint["status"] == "done"
    assert [e["agent"] for e in checkpoint["executed"]] == ["support", "knowledge"]
    assert [d["decision"] for d in checkpoint["decisions"]] == ["add_step", "stop"]


def test_decline_replans_when_router_planned_support_only(monkeypatch, store):
    monkeypatch.setattr(RouterAgent, "plan", lambda self, *a, **k: RoutePlan(steps=[SUPPORT], confidence=0.8))
    res = Orchestrator().handle(ChatRequest(message="Why was my sale declined?", user_id="cliente1988"), store)
    assert res.agents == ["router", "support", "knowledge"]
    assert res.plan_trace[0].decision == "add_step" and "51" in res.plan_trace[0].observation


def test_switch_supersedes_failed_knowledge(monkeypatch, store):
    monkeypatch.setattr(KnowledgeAgent, "run", lambda self, ctx: _knowledge(False))
    monkeypatch.setattr(RouterAgent, "plan", lambda self, *a, **k: RoutePlan(steps=[KNOWLEDGE], confidence=0.8))
    res = Orchestrator().handle(
        ChatRequest(message="When will the money from my sales be deposited?", user_id="cliente1988"), store)
    assert [d.decision for d in res.plan_trace] == ["switch", "stop"]
    assert res.agents == ["router", "knowledge", "support"]
    assert "official content" not in res.answer and "Total net" in res.answer
    assert not res.escalated and res.confidence >= get_settings().escalation_confidence


def test_supervisor_escalation_creates_a_single_ticket(monkeypatch, store):
    def boom(self, ctx):
        raise RuntimeError("tool backend down")

    monkeypatch.setattr(SupportAgent, "run", boom)
    res = Orchestrator().handle(ChatRequest(message="My card machine won't connect", user_id="cliente1988"), store)
    assert res.escalated and res.agents == ["router", "support", "escalation"]  # knowledge skipped after escalate
    assert res.plan_trace[-1].decision == "escalate"
    tickets = store.list_tickets()
    assert len(tickets) == 1 and tickets[0].reason == "agent_error" and tickets[0].id == res.handoff_ticket
    assert store.last_checkpoint(res.conversation_id)["status"] == "escalated"


# --- LLM critic (llm mode, fake client) --------------------------------------------------


@pytest.fixture
def llm_mode(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "llm")
    get_settings.cache_clear()


def test_llm_critic_failure_falls_back_to_rules(llm_mode, monkeypatch):
    fake = FakeLLM(error=LLMUnavailable("down"))
    monkeypatch.setattr(sup_mod, "get_llm", lambda: fake)
    _, review = _review(KNOWLEDGE, _knowledge(True))
    assert review.decision.decision == "stop" and fake.calls
    assert fake.calls[0] == (SupervisorDecision, get_settings().router_model)


def test_llm_critic_can_add_a_step(llm_mode, monkeypatch):
    proposal = SupervisorDecision(decision="add_step", next_agent="support", instruction="check terminal",
                                  reason="merchant mentions their machine")
    monkeypatch.setattr(sup_mod, "get_llm", lambda: FakeLLM(result=proposal))
    _, review = _review(KNOWLEDGE, _knowledge(True))
    assert review.decision.decision == "add_step" and review.step.agent == Route.SUPPORT
    assert review.decision.reason.startswith("llm critic:")


def test_llm_critic_cannot_override_rules_or_duplicate(llm_mode, monkeypatch):
    duplicate = SupervisorDecision(decision="add_step", next_agent="knowledge", instruction="more")
    monkeypatch.setattr(sup_mod, "get_llm", lambda: FakeLLM(result=duplicate))
    _, review = _review(KNOWLEDGE, _knowledge(True))
    assert review.decision.decision == "stop"  # agent already executed → proposal rejected
    fake = FakeLLM(result=SupervisorDecision(decision="add_step", next_agent="support"))
    monkeypatch.setattr(sup_mod, "get_llm", lambda: fake)
    _, review = _review(SUPPORT, _support(confidence=0.2, needs_human=True))
    assert review.decision.decision == "escalate" and not fake.calls  # rules decided, critic not consulted


@pytest.mark.parametrize("name", ["supervisor", "summary"])
def test_new_prompts_load(name):
    assert "untrusted" in load_prompt(name).lower()
