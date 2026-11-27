"""Persistent conversation state (SQLite): conversations, turns, checkpoints and HITL tickets.

Everything stored here is already PII-masked by the input guardrails (LGPD minimisation).
The interface is storage-agnostic so production can swap SQLite for Postgres without touching
the orchestrator or the API.
"""

import json
import sqlite3
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.schemas import Conversation, ConversationView, Ticket, Turn

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    trace_id TEXT,
    summarized INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS checkpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    trace_id TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    reason TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    operator TEXT,
    reply TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(status);
-- At most one unresolved ticket per conversation, even under concurrent requests (REQ-20).
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_open_ticket ON tickets(conversation_id) WHERE status != 'resolved';
"""

PURGE_EVERY_S = 3600


class ConversationForbidden(Exception):
    """The conversation exists but belongs to another merchant (API maps it to 404)."""


class TicketNotFound(Exception):
    pass


class TicketConflict(Exception):
    """Ticket already claimed by another operator or already resolved (API maps it to 409)."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ConversationStore:
    def __init__(self, path: Path | str, ttl_days: int | None = None) -> None:
        self.path = str(path)
        self.ttl_days = ttl_days
        self._last_purge: float | None = None  # first use purges immediately (also right after a restart)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA secure_delete = ON")  # erased conversations don't linger in free pages (LGPD)
        if self.path != ":memory:":
            self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)

    # -- helpers --------------------------------------------------------------------------
    def _one(self, sql: str, *args: Any) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, args).fetchone()

    def _all(self, sql: str, *args: Any) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _exec(self, sql: str, *args: Any) -> int:
        with self._lock:
            return self._db.execute(sql, args).rowcount

    # -- conversations --------------------------------------------------------------------
    def get(self, conversation_id: str, user_id: str) -> Conversation | None:
        """Owner-scoped read: another merchant's conversation raises ConversationForbidden."""
        row = self._one("SELECT * FROM conversations WHERE id = ?", conversation_id)
        if row is None:
            return None
        if row["user_id"] != user_id:
            raise ConversationForbidden(conversation_id)
        return Conversation(**dict(row))

    def get_or_create(self, conversation_id: str | None, user_id: str) -> Conversation:
        """Continue an owned conversation or start a new one. Ids are always server-generated: an
        unknown or foreign id raises ConversationForbidden (API → 404), so ids can't be squatted."""
        self._maybe_purge()
        if conversation_id:
            conv = self.get(conversation_id, user_id)
            if conv is None:
                raise ConversationForbidden(conversation_id)
            return conv
        cid = f"conv_{uuid.uuid4().hex[:16]}"
        now = _now()
        self._exec(
            "INSERT INTO conversations (id, user_id, status, summary, created_at, updated_at) "
            "VALUES (?, ?, 'active', '', ?, ?)",
            cid, user_id, now, now,
        )
        return Conversation(id=cid, user_id=user_id, created_at=now, updated_at=now)

    def set_status(self, conversation_id: str, status: str) -> None:
        self._exec("UPDATE conversations SET status = ?, updated_at = ? WHERE id = ?", status, _now(), conversation_id)

    def set_summary(self, conversation_id: str, summary: str) -> None:
        self._exec("UPDATE conversations SET summary = ?, updated_at = ? WHERE id = ?", summary, _now(), conversation_id)

    def delete_conversation(self, conversation_id: str, user_id: str) -> bool:
        """LGPD art. 18 erasure: removes turns, checkpoints and tickets of the owner's conversation."""
        deleted = self._exec("DELETE FROM conversations WHERE id = ? AND user_id = ?", conversation_id, user_id) > 0
        if deleted and self.path != ":memory:":
            with self._lock:
                self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return deleted

    def purge_expired(self, ttl_days: int) -> int:
        """Retention: drops conversations idle for longer than the TTL, except cases still with a human."""
        cutoff = (datetime.now(UTC) - timedelta(days=ttl_days)).isoformat(timespec="seconds")
        deleted = self._exec(
            "DELETE FROM conversations WHERE updated_at < ? AND id NOT IN "
            "(SELECT conversation_id FROM tickets WHERE status != 'resolved')",
            cutoff,
        )
        if deleted and self.path != ":memory:":
            with self._lock:
                self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # expired data leaves the WAL too
        return deleted

    def _maybe_purge(self) -> None:
        """Runs the TTL purge at most once per hour inside long-lived processes (not only at startup)."""
        now = time.monotonic()
        if self.ttl_days is None or (self._last_purge is not None and now - self._last_purge < PURGE_EVERY_S):
            return
        self._last_purge = now
        self.purge_expired(self.ttl_days)

    def view(self, conversation_id: str, user_id: str) -> ConversationView | None:
        conv = self.get(conversation_id, user_id)
        if conv is None:
            return None
        return ConversationView(
            **conv.model_dump(),
            turns=self.history(conversation_id, limit=1000, include_summarized=True),
            ticket=self.latest_ticket(conversation_id),
        )

    # -- turns ----------------------------------------------------------------------------
    def append(self, conversation_id: str, role: str, content: str, trace_id: str | None = None) -> None:
        now = _now()
        self._exec(
            "INSERT INTO messages (conversation_id, role, content, trace_id, created_at) VALUES (?, ?, ?, ?, ?)",
            conversation_id, role, content, trace_id, now,
        )
        self._exec("UPDATE conversations SET updated_at = ? WHERE id = ?", now, conversation_id)

    def history(self, conversation_id: str, limit: int = 6, include_summarized: bool = False) -> list[Turn]:
        """Most recent `limit` turns in chronological order (summarized turns excluded by default)."""
        flt = "" if include_summarized else "AND summarized = 0"
        rows = self._all(
            f"SELECT role, content, created_at FROM messages WHERE conversation_id = ? {flt} "
            "ORDER BY id DESC LIMIT ?",
            conversation_id, limit,
        )
        return [Turn(**dict(r)) for r in reversed(rows)]

    def unsummarized(self, conversation_id: str) -> list[tuple[int, Turn]]:
        rows = self._all(
            "SELECT id, role, content, created_at FROM messages WHERE conversation_id = ? AND summarized = 0 ORDER BY id",
            conversation_id,
        )
        return [(r["id"], Turn(role=r["role"], content=r["content"], created_at=r["created_at"])) for r in rows]

    def mark_summarized(self, conversation_id: str, up_to_message_id: int) -> None:
        self._exec(
            "UPDATE messages SET summarized = 1 WHERE conversation_id = ? AND id <= ?", conversation_id, up_to_message_id
        )

    # -- checkpoints ----------------------------------------------------------------------
    def save_checkpoint(self, conversation_id: str, trace_id: str, state: dict[str, Any]) -> None:
        self._exec(
            "INSERT INTO checkpoints (conversation_id, trace_id, state, created_at) VALUES (?, ?, ?, ?)",
            conversation_id, trace_id, json.dumps(state, ensure_ascii=False, default=str), _now(),
        )

    def last_checkpoint(self, conversation_id: str) -> dict[str, Any] | None:
        row = self._one(
            "SELECT state FROM checkpoints WHERE conversation_id = ? ORDER BY id DESC LIMIT 1", conversation_id
        )
        return json.loads(row["state"]) if row else None

    # -- tickets (human in the loop) ------------------------------------------------------
    def create_ticket(self, ticket_id: str, conversation_id: str, user_id: str, reason: str, summary: str) -> Ticket:
        """Creates the case, or returns the conversation's unresolved one (concurrent escalations)."""
        now = _now()
        try:
            self._exec(
                "INSERT INTO tickets (id, conversation_id, user_id, status, reason, summary, created_at, updated_at) "
                "VALUES (?, ?, ?, 'open', ?, ?, ?, ?)",
                ticket_id, conversation_id, user_id, reason, summary, now, now,
            )
        except sqlite3.IntegrityError:
            existing = self.latest_ticket(conversation_id)
            if existing is None or existing.status == "resolved":
                raise
            return existing
        return self.get_ticket(ticket_id)  # type: ignore[return-value]

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        row = self._one("SELECT * FROM tickets WHERE id = ?", ticket_id)
        return Ticket(**dict(row)) if row else None

    def list_tickets(self, status: str | None = None, limit: int = 50, offset: int = 0) -> list[Ticket]:
        if status:
            rows = self._all(
                "SELECT * FROM tickets WHERE status = ? ORDER BY created_at LIMIT ? OFFSET ?", status, limit, offset
            )
        else:
            rows = self._all("SELECT * FROM tickets ORDER BY created_at LIMIT ? OFFSET ?", limit, offset)
        return [Ticket(**dict(r)) for r in rows]

    def latest_ticket(self, conversation_id: str) -> Ticket | None:
        row = self._one(
            "SELECT * FROM tickets WHERE conversation_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
            conversation_id,
        )
        return Ticket(**dict(row)) if row else None

    def open_ticket_for(self, conversation_id: str) -> Ticket | None:
        ticket = self.latest_ticket(conversation_id)
        return ticket if ticket and ticket.status != "resolved" else None

    def claim_ticket(self, ticket_id: str, operator: str) -> Ticket:
        with self._lock:  # atomic compare-and-set: two operators can't both claim
            row = self._db.execute("SELECT status, operator FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
            if row is None:
                raise TicketNotFound(ticket_id)
            if row["status"] == "resolved" or (row["status"] == "claimed" and row["operator"] != operator):
                raise TicketConflict(ticket_id)
            self._db.execute(
                "UPDATE tickets SET status = 'claimed', operator = ?, updated_at = ? WHERE id = ?",
                (operator, _now(), ticket_id),
            )
        return self.get_ticket(ticket_id)  # type: ignore[return-value]

    def reply_ticket(self, ticket_id: str, operator: str, message: str, resolve: bool = True) -> Ticket:
        """Stores the human reply as a `human_agent` turn and resumes the conversation when resolved.
        Only the operator who claimed the case can answer it (atomic conditional update)."""
        status = "resolved" if resolve else "claimed"
        with self._lock:
            row = self._db.execute("SELECT conversation_id FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
            if row is None:
                raise TicketNotFound(ticket_id)
            updated = self._db.execute(
                "UPDATE tickets SET status = ?, reply = ?, updated_at = ? "
                "WHERE id = ? AND status = 'claimed' AND operator = ?",
                (status, message, _now(), ticket_id, operator),
            ).rowcount
            if updated == 0:
                raise TicketConflict(ticket_id)
            conversation_id = row["conversation_id"]
        ticket = self.get_ticket(ticket_id)
        assert ticket is not None
        self.append(conversation_id, "human_agent", message)
        if resolve:
            self.set_status(ticket.conversation_id, "active")
        return self.get_ticket(ticket_id)  # type: ignore[return-value]


@lru_cache
def get_store() -> ConversationStore:
    settings = get_settings()
    return ConversationStore(settings.state_db, ttl_days=settings.conversation_ttl_days)
