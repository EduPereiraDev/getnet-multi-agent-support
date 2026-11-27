"""Typed contracts shared by the API, the orchestrator and every agent."""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, examples=["How does antecipação work?"])
    user_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,64}$", examples=["cliente1988"])
    conversation_id: str | None = Field(
        None,
        pattern=r"^[A-Za-z0-9_-]{8,64}$",
        description="Continue an existing conversation (memory). Omit to start a new one.",
    )


class Route(str, Enum):
    KNOWLEDGE = "knowledge"
    SUPPORT = "support"
    ESCALATION = "escalation"
    OUT_OF_SCOPE = "out_of_scope"
    BLOCKED = "blocked"


class RouteStep(BaseModel):
    agent: Route
    instruction: str = Field("", description="What this agent should focus on in this step")


class RoutePlan(BaseModel):
    """Router output: an ordered list of agent steps plus a confidence score."""

    steps: list[RouteStep] = Field(min_length=1, max_length=3)  # caps LLM fan-out (LLM10)
    confidence: float = Field(ge=0, le=1)
    rationale: str = ""

    @property
    def primary(self) -> Route:
        return self.steps[0].agent if self.steps else Route.OUT_OF_SCOPE


class Source(BaseModel):
    title: str
    url: str


class ToolCall(BaseModel):
    tool: str
    ok: bool
    args: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class AgentResult(BaseModel):
    agent: str
    answer: str
    sources: list[Source] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    confidence: float = 1.0
    needs_human: bool = False
    data: dict[str, Any] = Field(default_factory=dict)


class GuardrailReport(BaseModel):
    pii_masked: bool = False
    blocked: bool = False
    reason: str | None = None


TurnRole = Literal["user", "assistant", "human_agent", "system"]
ConversationStatus = Literal["active", "awaiting_human", "closed"]
TicketStatus = Literal["open", "claimed", "resolved"]


class Turn(BaseModel):
    """One stored conversation turn (always PII-masked)."""

    role: TurnRole
    content: str
    created_at: str = ""


class AgentContext(BaseModel):
    """Message passed between agents. `previous` carries earlier step outputs (data flow);
    `history`/`summary` carry the conversation memory."""

    trace_id: str
    user_id: str
    masked_message: str  # only the PII-masked text ever reaches agents (LGPD minimisation)
    instruction: str = ""
    previous: list[AgentResult] = Field(default_factory=list)
    history: list[Turn] = Field(default_factory=list)
    summary: str = ""


class PlanDecision(BaseModel):
    """Supervisor observation after one step: what it saw and how the plan changed."""

    step: int
    agent: str
    observation: str
    decision: Literal["continue", "add_step", "switch", "escalate", "stop", "interrupt", "resume"]
    reason: str = ""
    next_agent: str | None = None


class Ticket(BaseModel):
    id: str
    conversation_id: str
    user_id: str
    status: TicketStatus
    reason: str = ""
    summary: str = ""
    operator: str | None = None
    reply: str | None = None
    created_at: str = ""
    updated_at: str = ""


class Conversation(BaseModel):
    id: str
    user_id: str
    status: ConversationStatus = "active"
    summary: str = ""
    created_at: str = ""
    updated_at: str = ""


class ConversationView(Conversation):
    turns: list[Turn] = Field(default_factory=list)
    ticket: Ticket | None = None


class OperatorReply(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    resolve: bool = True


class ChatResponse(BaseModel):
    trace_id: str
    answer: str
    route: Route
    agents: list[str]
    sources: list[Source] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    confidence: float
    escalated: bool = False
    handoff_ticket: str | None = None
    guardrails: GuardrailReport = Field(default_factory=GuardrailReport)
    latency_ms: int
    mode: str
    conversation_id: str = ""
    conversation_status: ConversationStatus = "active"
    plan_trace: list[PlanDecision] = Field(default_factory=list)
