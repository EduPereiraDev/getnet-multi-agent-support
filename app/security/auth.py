"""API-key authentication: resolves the caller's identity (Principal) for every protected route.

Keys are stored only as SHA-256 hex digests (`API_KEYS_FILE`); the plaintext key never touches
disk or logs. Production replaces the file with a secret store / gateway (OIDC, mTLS) behind the
same `get_principal` dependency, so routes do not change.
"""

import hashlib
import hmac
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings, get_settings

logger = logging.getLogger("getnet.agents")

Role = Literal["merchant", "operator"]
UNAUTHORIZED_DETAIL = "Missing or invalid API key"
DEV_SUBJECT = "local-dev"
DEV_WARNING = (
    "AUTH_REQUIRED=false: requests without an API key are accepted as a local merchant. "
    "DEV ONLY - never deploy like this."
)

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,  # we raise our own 401 with WWW-Authenticate and a fixed message
    description="Per-merchant or operator API key (demo keys are listed in the README).",
)


class Principal(BaseModel):
    subject: str
    role: Role
    user_id: str | None = None


class _KeyEntry(BaseModel):
    key_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    subject: str
    role: Role
    user_id: str | None = None


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@lru_cache
def _load_entries(path: str) -> tuple[_KeyEntry, ...]:
    """Fail closed: a missing or malformed keys file means no key authenticates."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return tuple(_KeyEntry(**item) for item in raw)
    except (OSError, ValueError, TypeError, ValidationError) as exc:
        logger.error("api_keys_unavailable", extra={"fields": {"path": path, "error": type(exc).__name__}})
        return ()


def authenticate(key: str | None, settings: Settings) -> Principal | None:
    if not key:
        return None
    digest = hash_key(key)
    match: _KeyEntry | None = None
    # Constant-time comparison against every entry, no early exit: response time does not reveal
    # whether or where a key matched (timing side channel).
    for entry in _load_entries(str(settings.api_keys_file)):
        if hmac.compare_digest(digest, entry.key_sha256) and match is None:
            match = entry
    if match is None:
        return None
    return Principal(subject=match.subject, role=match.role, user_id=match.user_id)


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=UNAUTHORIZED_DETAIL,
        headers={"WWW-Authenticate": "ApiKey"},
    )


def get_principal(api_key: Annotated[str | None, Security(api_key_header)]) -> Principal:
    settings = get_settings()
    principal = authenticate(api_key, settings)
    if principal is not None:
        return principal
    if not settings.auth_required:
        # DEV ONLY (AUTH_REQUIRED=false): permissive merchant without a bound user_id; the endpoint
        # takes the user_id from the request instead. Never enable outside local experiments.
        return Principal(subject=DEV_SUBJECT, role="merchant", user_id=None)
    raise _unauthorized()


def _forbidden() -> HTTPException:
    return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient role for this endpoint")


def require_merchant(principal: Annotated[Principal, Depends(get_principal)]) -> Principal:
    # OWASP API5 (function-level authorization): operators cannot act as merchants and vice versa.
    if principal.role != "merchant":
        raise _forbidden()
    return principal


def require_operator(principal: Annotated[Principal, Depends(get_principal)]) -> Principal:
    if principal.role != "operator":
        raise _forbidden()
    return principal


def warn_if_auth_disabled(settings: Settings) -> None:
    if not settings.auth_required:
        logger.warning(
            "auth_disabled",
            extra={"fields": {"detail": DEV_WARNING}},
        )
