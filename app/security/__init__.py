"""Authentication and identity (API keys → Principal)."""

from app.security.auth import (
    Principal,
    get_principal,
    require_merchant,
    require_operator,
    warn_if_auth_disabled,
)

__all__ = ["Principal", "get_principal", "require_merchant", "require_operator", "warn_if_auth_disabled"]
