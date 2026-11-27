"""Conversation store: history, ownership, checkpoints, tickets, erasure and restart recovery."""

import pytest

from app.memory.store import ConversationForbidden, ConversationStore, TicketConflict


@pytest.fixture
def store(tmp_path):
    return ConversationStore(tmp_path / "state.db")


def test_history_is_owner_scoped_and_ordered(store):
    conv = store.get_or_create(None, "cliente1988")
    store.append(conv.id, "user", "my card machine is offline")
    store.append(conv.id, "assistant", "Your Get Smart GS-0098812 is offline.")
    assert [t.role for t in store.history(conv.id)] == ["user", "assistant"]
    with pytest.raises(ConversationForbidden):
        store.get(conv.id, "cliente2024")


def test_restart_recovery(tmp_path):
    path = tmp_path / "state.db"
    first = ConversationStore(path)
    conv = first.get_or_create(None, "cliente1988")
    first.append(conv.id, "user", "hello")
    first.create_ticket("HUM-TEST0001", conv.id, "cliente1988", "handoff", "case")
    first.set_status(conv.id, "awaiting_human")
    first.save_checkpoint(conv.id, "t1", {"steps": ["support"]})
    reborn = ConversationStore(path)  # simulates a process restart
    assert reborn.get(conv.id, "cliente1988").status == "awaiting_human"
    assert reborn.history(conv.id)[0].content == "hello"
    assert reborn.open_ticket_for(conv.id).id == "HUM-TEST0001"
    assert reborn.last_checkpoint(conv.id) == {"steps": ["support"]}


def test_ticket_claim_reply_resumes(store):
    conv = store.get_or_create(None, "cliente1988")
    store.create_ticket("HUM-TEST0002", conv.id, "cliente1988", "handoff", "case")
    store.set_status(conv.id, "awaiting_human")
    store.claim_ticket("HUM-TEST0002", "op-ana")
    with pytest.raises(TicketConflict):
        store.claim_ticket("HUM-TEST0002", "op-bruno")
    ticket = store.reply_ticket("HUM-TEST0002", "op-ana", "Reprocessed your settlement.")
    assert ticket.status == "resolved"
    assert store.get(conv.id, "cliente1988").status == "active"
    assert store.history(conv.id)[-1].role == "human_agent"


def test_erasure_and_ttl(store):
    conv = store.get_or_create(None, "cliente1988")
    store.append(conv.id, "user", "hi")
    assert not store.delete_conversation(conv.id, "cliente2024")
    assert store.delete_conversation(conv.id, "cliente1988")
    assert store.get(conv.id, "cliente1988") is None
    store.get_or_create(None, "cliente1988")
    assert store.purge_expired(ttl_days=-1) == 1
