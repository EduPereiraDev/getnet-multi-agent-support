"""REQ-19..21 (API half): operator ticket queue, claim/reply, resume and LGPD erasure."""

import uuid

import pytest

from app.memory.store import get_store
from tests.conftest import auth

OPERATOR = auth("operator")
MERCHANT = auth("cliente1988")
CPF = "123.456.789-09"


def _escalated_conversation(user_id: str = "cliente1988") -> tuple[str, str]:
    """A conversation awaiting a human, created straight in the store (orchestrator-independent)."""
    store = get_store()
    conv = store.get_or_create(None, user_id)
    store.append(conv.id, "user", "I need to talk to a person about my settlement")
    ticket_id = f"HUM-{uuid.uuid4().hex[:8].upper()}"
    store.create_ticket(ticket_id, conv.id, user_id, "user_request", "Merchant asked for a human")
    store.set_status(conv.id, "awaiting_human")
    return conv.id, ticket_id


def _open_ids(client) -> set[str]:
    r = client.get("/operator/tickets", params={"status": "open"}, headers=OPERATOR)
    assert r.status_code == 200
    return {t["id"] for t in r.json()}


def test_operator_claim_reply_resumes_conversation(client):
    conv_id, ticket_id = _escalated_conversation()
    assert ticket_id in _open_ids(client)

    claimed = client.post(f"/operator/tickets/{ticket_id}/claim", headers=OPERATOR)
    assert claimed.status_code == 200
    assert claimed.json()["status"] == "claimed" and claimed.json()["operator"] == "op-demo"
    assert ticket_id not in _open_ids(client)
    claimed_ids = {t["id"] for t in client.get("/operator/tickets?status=claimed", headers=OPERATOR).json()}
    assert ticket_id in claimed_ids
    # Re-claiming by the same operator is idempotent.
    assert client.post(f"/operator/tickets/{ticket_id}/claim", headers=OPERATOR).status_code == 200

    message = "Your settlement is scheduled for tomorrow."
    r = client.post(f"/operator/tickets/{ticket_id}/reply", json={"message": message}, headers=OPERATOR)
    assert r.status_code == 200
    assert r.json()["status"] == "resolved" and r.json()["reply"] == message

    view = client.get(f"/conversations/{conv_id}", headers=MERCHANT)
    assert view.status_code == 200
    body = view.json()
    assert body["status"] == "active"
    assert body["ticket"]["id"] == ticket_id and body["ticket"]["status"] == "resolved"
    assert body["turns"][-1] == {**body["turns"][-1], "role": "human_agent", "content": message}


def test_operator_reply_pii_is_masked_in_storage(client):
    conv_id, ticket_id = _escalated_conversation()
    client.post(f"/operator/tickets/{ticket_id}/claim", headers=OPERATOR)
    r = client.post(
        f"/operator/tickets/{ticket_id}/reply",
        json={"message": f"I checked the account of CPF {CPF}, all good."},
        headers=OPERATOR,
    )
    assert r.status_code == 200
    assert CPF not in r.json()["reply"] and "[CPF_MASKED]" in r.json()["reply"]
    stored = get_store().history(conv_id, limit=10)
    human = [t.content for t in stored if t.role == "human_agent"]
    assert human and CPF not in human[0] and "[CPF_MASKED]" in human[0]
    assert CPF not in (get_store().get_ticket(ticket_id).reply or "")


def test_reply_without_resolve_keeps_waiting(client):
    conv_id, ticket_id = _escalated_conversation()
    client.post(f"/operator/tickets/{ticket_id}/claim", headers=OPERATOR)
    r = client.post(
        f"/operator/tickets/{ticket_id}/reply", json={"message": "Looking into it.", "resolve": False},
        headers=OPERATOR,
    )
    assert r.status_code == 200 and r.json()["status"] == "claimed"
    assert get_store().get(conv_id, "cliente1988").status == "awaiting_human"


def test_resolved_ticket_conflicts(client):
    _, ticket_id = _escalated_conversation()
    client.post(f"/operator/tickets/{ticket_id}/claim", headers=OPERATOR)
    client.post(f"/operator/tickets/{ticket_id}/reply", json={"message": "Done."}, headers=OPERATOR)
    claim = client.post(f"/operator/tickets/{ticket_id}/claim", headers=OPERATOR)
    assert claim.status_code == 409
    again = client.post(f"/operator/tickets/{ticket_id}/reply", json={"message": "x"}, headers=OPERATOR)
    assert again.status_code == 409


def test_ticket_claimed_by_other_operator_conflicts(client):
    _, ticket_id = _escalated_conversation()
    get_store().claim_ticket(ticket_id, "op-other")
    assert client.post(f"/operator/tickets/{ticket_id}/claim", headers=OPERATOR).status_code == 409


def test_unknown_and_malformed_tickets(client):
    assert client.post("/operator/tickets/HUM-ZZZZ9999/claim", headers=OPERATOR).status_code == 404
    reply = client.post("/operator/tickets/HUM-ZZZZ9999/reply", json={"message": "x"}, headers=OPERATOR)
    assert reply.status_code == 404
    assert client.post("/operator/tickets/not-a-ticket/claim", headers=OPERATOR).status_code == 422
    assert client.post("/operator/tickets/HUM-abcd1234/claim", headers=OPERATOR).status_code == 422
    assert client.get("/operator/tickets?status=bogus", headers=OPERATOR).status_code == 422
    empty = client.post("/operator/tickets/HUM-ZZZZ9999/reply", json={"message": ""}, headers=OPERATOR)
    assert empty.status_code == 422


def test_malformed_conversation_id_is_422(client):
    assert client.get("/conversations/short", headers=MERCHANT).status_code == 422
    assert client.get("/conversations/bad%20id%20with%20spaces", headers=MERCHANT).status_code == 422


def test_merchant_can_erase_own_conversation(client):
    conv_id, ticket_id = _escalated_conversation()
    assert client.delete(f"/conversations/{conv_id}", headers=MERCHANT).status_code == 204
    assert client.get(f"/conversations/{conv_id}", headers=MERCHANT).status_code == 404
    assert get_store().get_ticket(ticket_id) is None  # cascade: the case is erased too
    assert client.delete(f"/conversations/{conv_id}", headers=MERCHANT).status_code == 404


def test_end_to_end_escalation_claim_reply_resume(client):
    first = client.post("/chat", json={"message": "Hi there", "user_id": "cliente1988"}, headers=MERCHANT)
    conv_id = first.json()["conversation_id"]
    assert conv_id

    def chat(message: str) -> dict:
        payload = {"message": message, "user_id": "cliente1988", "conversation_id": conv_id}
        r = client.post("/chat", json=payload, headers=MERCHANT)
        assert r.status_code == 200
        return r.json()

    escalated = chat("I want to talk to a human")
    assert escalated["escalated"] is True and escalated["handoff_ticket"]
    assert escalated["conversation_status"] == "awaiting_human"
    ticket_id = escalated["handoff_ticket"]
    assert ticket_id in _open_ids(client)

    waiting = chat("Any news?")  # interrupted: no new agents, no duplicate ticket
    assert waiting["conversation_status"] == "awaiting_human"
    assert any(d["decision"] == "interrupt" for d in waiting["plan_trace"])
    assert [t.id for t in get_store().list_tickets() if t.conversation_id == conv_id] == [ticket_id]

    assert client.post(f"/operator/tickets/{ticket_id}/claim", headers=OPERATOR).status_code == 200
    reply = {"message": "Your settlement was released today."}
    assert client.post(f"/operator/tickets/{ticket_id}/reply", json=reply, headers=OPERATOR).status_code == 200

    resumed = chat("Thanks! How does antecipação work?")
    assert resumed["conversation_status"] == "active"
    assert not any(d["decision"] == "interrupt" for d in resumed["plan_trace"])
    assert len(resumed["agents"]) > 1
    assert resumed["plan_trace"][0]["decision"] == "resume"
    assert reply["message"] in resumed["answer"]  # the human answer flows back into the agent turn


def test_reply_requires_claim(client):
    _, ticket_id = _escalated_conversation()
    r = client.post(f"/operator/tickets/{ticket_id}/reply", json={"message": "hi"}, headers=OPERATOR)
    assert r.status_code == 409
    assert get_store().get_ticket(ticket_id).status == "open"


def test_operator_sees_the_case_including_messages_after_escalation(client):
    conv_id, ticket_id = _escalated_conversation()
    get_store().append(conv_id, "user", "the terminal came back, you can cancel")
    r = client.get(f"/operator/tickets/{ticket_id}", headers=OPERATOR)
    assert r.status_code == 200
    body = r.json()
    assert body["ticket"]["id"] == ticket_id
    assert body["turns"][-1]["content"] == "the terminal came back, you can cancel"
    assert client.get(f"/operator/tickets/{ticket_id}", headers=auth("cliente1988")).status_code == 403
    assert client.get("/operator/tickets/HUM-ZZZZ9999", headers=OPERATOR).status_code == 404


def test_ticket_list_is_paginated(client):
    for _ in range(3):
        _escalated_conversation()
    page = client.get("/operator/tickets?limit=2", headers=OPERATOR)
    assert page.status_code == 200 and len(page.json()) == 2
    assert client.get("/operator/tickets?limit=500", headers=OPERATOR).status_code == 422
