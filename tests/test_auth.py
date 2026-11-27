"""REQ-14/REQ-15: API-key authentication, identity binding (IDOR) and role checks."""

import hashlib
import json
import re

import pytest

from app import main
from app.config import get_settings
from app.memory.store import ConversationForbidden, get_store
from app.security import auth as auth_module
from tests.conftest import DEMO_KEYS, auth

QUESTION = {"message": "How does antecipação work?", "user_id": "cliente1988"}


@pytest.fixture
def no_agents(monkeypatch):
    """Fails the test if the orchestrator runs: auth errors must short-circuit before any agent."""
    calls: list = []

    def _handle(req, *args, **kwargs):
        calls.append(req)
        raise AssertionError("orchestrator must not run")

    monkeypatch.setattr(main.orchestrator, "handle", _handle)
    return calls


def _patch_settings(monkeypatch, name: str, value) -> None:
    """Patch the module-level settings and the cached instance (other tests may reset the cache)."""
    from app.config import get_settings

    for target in {id(main.settings): main.settings, id(get_settings()): get_settings()}.values():
        monkeypatch.setattr(target, name, value)


def test_missing_key_is_401_without_running_agents(client, no_agents):
    r = client.post("/chat", json=QUESTION)
    assert r.status_code == 401
    assert r.json() == {"detail": "Missing or invalid API key"}
    assert r.headers["WWW-Authenticate"] == "ApiKey"
    assert no_agents == []


def test_bad_key_is_401(client, no_agents):
    r = client.post("/chat", json=QUESTION, headers={"X-API-Key": "demo-cliente1988-key-guess"})
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == "ApiKey"
    assert no_agents == []


@pytest.mark.parametrize("path", ["/conversations/conv_0123456789abcdef", "/operator/tickets"])
def test_protected_reads_require_a_key(client, path):
    assert client.get(path).status_code == 401


def test_user_id_mismatch_is_403(client, no_agents):
    # The classic IDOR from the evaluation: merchant cliente1988 asking for cliente2024's data.
    r = client.post("/chat", json={**QUESTION, "user_id": "cliente2024"}, headers=auth("cliente1988"))
    assert r.status_code == 403
    assert r.json() == {"detail": "user_id does not match the authenticated merchant"}
    assert no_agents == []


def test_merchant_key_on_operator_endpoints_is_403(client):
    headers = auth("cliente1988")
    assert client.get("/operator/tickets", headers=headers).status_code == 403
    assert client.post("/operator/tickets/HUM-0000AAAA/claim", headers=headers).status_code == 403
    reply = client.post("/operator/tickets/HUM-0000AAAA/reply", json={"message": "hi"}, headers=headers)
    assert reply.status_code == 403


def test_operator_key_on_merchant_endpoints_is_403(client, no_agents):
    headers = auth("operator")
    assert client.post("/chat", json=QUESTION, headers=headers).status_code == 403
    assert client.get("/conversations/conv_0123456789abcdef", headers=headers).status_code == 403
    assert no_agents == []


def test_conversation_of_another_merchant_is_404(client):
    conv = get_store().get_or_create(None, "cliente2024")
    r = client.get(f"/conversations/{conv.id}", headers=auth("cliente1988"))
    assert r.status_code == 404
    assert r.json() == {"detail": "Conversation not found"}
    # Same answer as a conversation that does not exist (no enumeration).
    missing = client.get("/conversations/conv_doesnotexist0000", headers=auth("cliente1988"))
    assert missing.status_code == 404 and missing.json() == r.json()
    assert client.delete(f"/conversations/{conv.id}", headers=auth("cliente1988")).status_code == 404
    assert client.get(f"/conversations/{conv.id}", headers=auth("cliente2024")).status_code == 200


def test_chat_on_foreign_conversation_maps_to_404(client, monkeypatch):
    def _handle(req, *args, **kwargs):
        raise ConversationForbidden(req.conversation_id)

    monkeypatch.setattr(main.orchestrator, "handle", _handle)
    body = {**QUESTION, "conversation_id": "conv_0123456789abcdef"}
    r = client.post("/chat", json=body, headers=auth("cliente1988"))
    assert r.status_code == 404
    assert r.json() == {"detail": "Conversation not found"}


def test_conversation_query_user_id_cannot_be_spoofed(client):
    conv = get_store().get_or_create(None, "cliente2024")
    r = client.get(f"/conversations/{conv.id}?user_id=cliente2024", headers=auth("cliente1988"))
    assert r.status_code == 403


def test_keys_file_has_only_hashes():
    path = get_settings().api_keys_file
    text = path.read_text(encoding="utf-8")
    for key in DEMO_KEYS.values():
        assert key not in text
    entries = json.loads(text)
    hashes = {e["key_sha256"] for e in entries}
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)
    assert {hashlib.sha256(k.encode()).hexdigest() for k in DEMO_KEYS.values()} == hashes
    roles = {e["user_id"] or e["subject"]: e["role"] for e in entries}
    assert roles == {"cliente1988": "merchant", "cliente2024": "merchant",
                     "cliente0000": "merchant", "op-demo": "operator"}


def test_authenticate_resolves_principals():
    settings = get_settings()
    p = auth_module.authenticate("demo-cliente2024-key", settings)
    assert p == auth_module.Principal(subject="merchant:cliente2024", role="merchant", user_id="cliente2024")
    op = auth_module.authenticate("demo-operator-key", settings)
    assert op is not None and op.role == "operator" and op.user_id is None
    assert auth_module.authenticate("", settings) is None
    assert auth_module.authenticate(None, settings) is None


def test_missing_keys_file_fails_closed(client, monkeypatch, tmp_path):
    _patch_settings(monkeypatch, "api_keys_file", tmp_path / "absent.json")
    r = client.post("/chat", json=QUESTION, headers=auth("cliente1988"))
    assert r.status_code == 401


def test_rate_limit_is_per_principal(client, monkeypatch):
    _patch_settings(monkeypatch, "rate_limit_per_minute", 2)
    monkeypatch.setattr(main, "_limiter", main.SlidingWindowLimiter())
    codes = [client.post("/chat", json=QUESTION, headers=auth("cliente1988")).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    # Another merchant from the same client IP has its own budget.
    other = {**QUESTION, "user_id": "cliente2024"}
    assert client.post("/chat", json=other, headers=auth("cliente2024")).status_code == 200
    assert set(main._limiter._hits) == {"merchant:cliente1988", "merchant:cliente2024"}


def test_auth_disabled_is_dev_only_and_trusts_body(client, monkeypatch):
    _patch_settings(monkeypatch, "auth_required", False)
    r = client.post("/chat", json={**QUESTION, "user_id": "cliente2024"})
    assert r.status_code == 200
    # A real key still resolves its own principal (and its binding) in dev mode.
    mismatch = client.post("/chat", json={**QUESTION, "user_id": "cliente2024"}, headers=auth("cliente1988"))
    assert mismatch.status_code == 403
    assert client.get("/operator/tickets", headers=auth("operator")).status_code == 200


def test_auth_disabled_logs_a_warning(caplog):
    settings = get_settings().model_copy(update={"auth_required": False})
    logger = auth_module.logger
    logger.addHandler(caplog.handler)
    try:
        auth_module.warn_if_auth_disabled(settings)
        auth_module.warn_if_auth_disabled(get_settings())  # auth on: silent
    finally:
        logger.removeHandler(caplog.handler)
    warnings = [r for r in caplog.records if r.getMessage() == "auth_disabled"]
    assert len(warnings) == 1 and warnings[0].levelname == "WARNING"


def test_openapi_declares_api_key_scheme(client):
    spec = client.get("/openapi.json").json()
    schemes = spec["components"]["securitySchemes"]
    assert any(s.get("type") == "apiKey" and s.get("name") == "X-API-Key" for s in schemes.values())
    assert spec["info"]["version"] == "0.3.0"


def test_api_key_never_logged(client, caplog):
    logger = auth_module.logger
    logger.addHandler(caplog.handler)
    caplog.set_level("DEBUG", logger=logger.name)
    try:
        client.post("/chat", json=QUESTION, headers={"X-API-Key": "leaky-secret-attempt"})
        client.post("/chat", json=QUESTION, headers=auth("cliente1988"))
    finally:
        logger.removeHandler(caplog.handler)
    dump = " ".join(f"{r.getMessage()} {getattr(r, 'fields', '')}" for r in caplog.records)
    assert "leaky-secret-attempt" not in dump and DEMO_KEYS["cliente1988"] not in dump


def test_failed_authentication_is_throttled(client, monkeypatch):
    from app.security import auth as auth_mod

    auth_mod._failures.clear()
    _patch_settings(monkeypatch, "rate_limit_per_minute", 3)
    codes = [client.post("/chat", json=QUESTION, headers={"X-API-Key": f"guess-{i}"}).status_code for i in range(6)]
    assert codes == [401, 401, 401, 429, 429, 429]
    # While locked out, even the right key is refused: the IP learns nothing about key validity.
    assert client.post("/chat", json=QUESTION, headers=auth("cliente1988")).status_code == 429
    auth_mod._failures.clear()


def test_demo_keys_can_be_switched_off(client, monkeypatch):
    _patch_settings(monkeypatch, "allow_demo_keys", False)
    assert client.post("/chat", json=QUESTION, headers=auth("cliente1988")).status_code == 401


def test_merchant_key_without_user_id_is_rejected(tmp_path, monkeypatch):
    import json

    from app.security.auth import _load_entries, hash_key

    bad = tmp_path / "keys.json"
    bad.write_text(json.dumps([{"key_sha256": hash_key("k"), "subject": "m", "role": "merchant", "user_id": None}]))
    _load_entries.cache_clear()
    assert _load_entries(str(bad)) == ()  # fail closed: an unbound merchant key would reopen the IDOR


def test_unknown_conversation_id_is_404_not_created(client):
    payload = {**QUESTION, "conversation_id": "squatted-id-0001"}
    assert client.post("/chat", json=payload, headers=auth("cliente1988")).status_code == 404
