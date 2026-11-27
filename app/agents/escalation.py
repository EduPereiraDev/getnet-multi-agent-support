"""Human Escalation Agent: structured handoff to a human operator (HITL).

The orchestrator persists the ticket (`ConversationStore.create_ticket`) with the case summary built
here and pauses the conversation until a specialist replies; the reply returns into this conversation.
"""

import uuid

from app.guardrails.output import check_output
from app.schemas import AgentContext, AgentResult, ToolCall

STEP_CHARS = 280
SUMMARY_CHARS = 1500
HISTORY_TURNS = 4
TURN_CHARS = 160


def case_summary(ctx: AgentContext) -> str:
    """Short, masked case summary for the operator: trigger, merchant message and what the agents found."""
    lines = [ctx.instruction or "handoff trigger: handoff", f"Merchant message: {ctx.masked_message[:STEP_CHARS]}"]
    if ctx.summary:
        lines.append(f"Earlier conversation: {ctx.summary[:STEP_CHARS]}")
    for turn in ctx.history[-HISTORY_TURNS:]:
        lines.append(f"Earlier {turn.role}: {' '.join(turn.content.split())[:TURN_CHARS]}")
    for r in ctx.previous:
        text = " ".join(r.answer.split()) or "(no answer)"
        failed = [tc.tool for tc in r.tool_calls if not tc.ok]
        lines.append(
            f"[{r.agent}] confidence {r.confidence:.2f}"
            + (f", failed tools: {', '.join(failed)}" if failed else "")
            + f": {text[:STEP_CHARS]}"
        )
    return check_output("\n".join(lines)[:SUMMARY_CHARS], []).answer


class EscalationAgent:
    name = "escalation"

    def run(self, ctx: AgentContext) -> AgentResult:
        ticket = f"HUM-{uuid.uuid4().hex[:8].upper()}"
        reasons = [r.agent for r in ctx.previous if r.needs_human]
        return AgentResult(
            agent=self.name,
            answer=(
                "I've forwarded your request to a Getnet specialist "
                f"(protocol {ticket}). You can keep writing in this conversation: your messages are added "
                "to the case and the specialist's reply will appear here. "
                "Support hours: 6am–10pm, 4002-4000 (capitals) or 0800-648-8000."
            ),
            tool_calls=[ToolCall(tool="create_handoff_ticket", ok=True, args={"reasons": reasons})],
            confidence=1.0,
            data={"handoff_ticket": ticket, "case_summary": case_summary(ctx)},
        )
