import time
from collections import defaultdict, deque
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Response, status

from app.config import get_settings
from app.guardrails.input import check_input
from app.memory.store import ConversationForbidden, TicketConflict, TicketNotFound, get_store
from app.observability import configure_logging, log_event
from app.orchestrator import Orchestrator
from app.schemas import ChatRequest, ChatResponse, ConversationView, OperatorReply, Ticket
from app.security.auth import DEV_SUBJECT, Principal, require_merchant, require_operator, warn_if_auth_disabled

settings = get_settings()
configure_logging(settings.log_level)
warn_if_auth_disabled(settings)

app = FastAPI(
    title="Getnet Multi-Agent Support",
    version="0.3.0",
    description=(
        "Router → Knowledge (RAG + web) / Customer Support (tools) / Human Escalation agents, with "
        "persistent conversation memory. Every `/chat`, `/conversations/*` and `/operator/*` call "
        "requires an `X-API-Key` (merchant or operator role). Operators close the human-in-the-loop: "
        "list escalated tickets, claim them and reply; the conversation then resumes."
    ),
    docs_url="/docs" if settings.expose_docs else None,
    redoc_url="/redoc" if settings.expose_docs else None,
    openapi_url="/openapi.json" if settings.expose_docs else None,
)
orchestrator = Orchestrator()

ConversationId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{8,64}$")]
TicketId = Annotated[str, Path(pattern=r"^HUM-[A-Z0-9]{8}$")]
NOT_FOUND_CONVERSATION = "Conversation not found"

# In-process sliding-window limiter per principal (OWASP API4 / LLM10: caps LLM cost per caller).
# Production: enforce at the API gateway with the same authenticated identities.
_requests: dict[str, deque[float]] = defaultdict(deque)


def _check_rate_limit(client: str) -> None:
    now = time.monotonic()
    window = _requests[client]
    while window and now - window[0] > 60:
        window.popleft()
    if not window:
        _requests.pop(client, None)  # idle callers don't accumulate keys (bounded memory)
        window = _requests[client]
    if len(window) >= settings.rate_limit_per_minute:
        log_event("rate_limited", client=client)
        raise HTTPException(status_code=429, detail="Too many requests, please retry in a minute.")
    window.append(now)


def _rate_key(principal: Principal, request: Request) -> str:
    if principal.user_id is not None:
        return principal.subject
    return f"ip:{request.client.host if request.client else 'unknown'}"  # dev principal is shared


def _merchant_user_id(principal: Principal, claimed: str | None) -> str:
    """OWASP API1 (BOLA/IDOR): the user_id is bound to the key; the caller can't choose another one."""
    if principal.subject == DEV_SUBJECT:  # AUTH_REQUIRED=false only: trust the request (dev)
        if not claimed:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="user_id is required")
        return claimed
    if claimed is not None and claimed != principal.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="user_id does not match the authenticated merchant"
        )
    return principal.user_id


def _conversation_not_found() -> HTTPException:
    # Same answer for "missing" and "owned by someone else": no conversation-id enumeration.
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND_CONVERSATION)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "mode": settings.resolved_mode}


@app.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    request: Request,
    response: Response,
    principal: Annotated[Principal, Depends(require_merchant)],
) -> ChatResponse:
    _check_rate_limit(_rate_key(principal, request))
    _merchant_user_id(principal, req.user_id)  # 403 before any agent runs
    try:
        result = orchestrator.handle(req)
    except ConversationForbidden:
        raise _conversation_not_found() from None
    response.headers["X-Trace-Id"] = result.trace_id
    return result


@app.get("/conversations/{conversation_id}", response_model=ConversationView)
def get_conversation(
    conversation_id: ConversationId,
    request: Request,
    principal: Annotated[Principal, Depends(require_merchant)],
    user_id: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9_-]{1,64}$")] = None,
) -> ConversationView:
    _check_rate_limit(_rate_key(principal, request))
    owner = _merchant_user_id(principal, user_id)
    try:
        view = get_store().view(conversation_id, owner)
    except ConversationForbidden:
        view = None
    if view is None:
        raise _conversation_not_found()
    return view


@app.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: ConversationId,
    request: Request,
    principal: Annotated[Principal, Depends(require_merchant)],
    user_id: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9_-]{1,64}$")] = None,
) -> Response:
    """LGPD art. 18 erasure: deletes turns, checkpoints and tickets of the merchant's conversation."""
    _check_rate_limit(_rate_key(principal, request))
    owner = _merchant_user_id(principal, user_id)
    if not get_store().delete_conversation(conversation_id, owner):
        raise _conversation_not_found()
    log_event("conversation.erased", conversation_id=conversation_id, subject=principal.subject)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/operator/tickets", response_model=list[Ticket])
def list_tickets(
    request: Request,
    principal: Annotated[Principal, Depends(require_operator)],
    status_filter: Annotated[Literal["open", "claimed", "resolved"] | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Ticket]:
    _check_rate_limit(_rate_key(principal, request))
    return get_store().list_tickets(status_filter, limit=limit, offset=offset)


@app.get("/operator/tickets/{ticket_id}", response_model=ConversationView)
def ticket_case(
    ticket_id: TicketId, request: Request, principal: Annotated[Principal, Depends(require_operator)]
) -> ConversationView:
    """The case as the operator works it: ticket + masked conversation, including messages the merchant
    sent after the escalation (need-to-know: only the conversation tied to this ticket)."""
    _check_rate_limit(_rate_key(principal, request))
    store = get_store()
    ticket = store.get_ticket(ticket_id)
    view = store.view(ticket.conversation_id, ticket.user_id) if ticket else None
    if view is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    log_event("operator.view", ticket_id=ticket_id, operator=principal.subject)
    return view


def _ticket_error(exc: Exception) -> HTTPException:
    if isinstance(exc, TicketNotFound):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="Ticket not claimed by you, claimed by another operator, or already resolved",
    )


@app.post("/operator/tickets/{ticket_id}/claim", response_model=Ticket)
def claim_ticket(
    ticket_id: TicketId, request: Request, principal: Annotated[Principal, Depends(require_operator)]
) -> Ticket:
    _check_rate_limit(_rate_key(principal, request))
    try:
        ticket = get_store().claim_ticket(ticket_id, principal.subject)
    except (TicketNotFound, TicketConflict) as exc:
        raise _ticket_error(exc) from None
    log_event("operator.claim", ticket_id=ticket_id, operator=principal.subject)
    return ticket


@app.post("/operator/tickets/{ticket_id}/reply", response_model=Ticket)
def reply_ticket(
    ticket_id: TicketId,
    body: OperatorReply,
    request: Request,
    principal: Annotated[Principal, Depends(require_operator)],
) -> Ticket:
    _check_rate_limit(_rate_key(principal, request))
    # LGPD minimisation: operator text is PII-masked before storage (never blocked - it's staff).
    masked = check_input(body.message).masked_message
    try:
        ticket = get_store().reply_ticket(ticket_id, principal.subject, masked, resolve=body.resolve)
    except (TicketNotFound, TicketConflict) as exc:
        raise _ticket_error(exc) from None
    log_event("operator.reply", ticket_id=ticket_id, operator=principal.subject, resolved=body.resolve)
    return ticket
