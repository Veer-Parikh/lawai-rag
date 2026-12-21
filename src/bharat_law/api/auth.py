"""Demo-grade session tokens and role dependencies.

Tokens are HMAC-SHA256 signed JSON payloads (stdlib only). There is no user database: the demo login
issues a "researcher" token, and the admin login issues an "admin" token after checking the configured
admin password. Replace with a real identity provider before multi-tenant use.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Literal

from fastapi import Depends, Header, HTTPException, Request

from bharat_law.core.config import AuthSettings
from bharat_law.core.logging import get_logger

logger = get_logger(__name__)

Role = Literal["researcher", "admin"]

_PROCESS_SECRET = secrets.token_hex(32)
_warned_no_secret = False


@dataclass(frozen=True)
class Principal:
    subject: str
    name: str
    role: Role
    expires_at: int


def _signing_key(auth: AuthSettings) -> bytes:
    global _warned_no_secret
    if auth.secret is not None:
        return auth.secret.get_secret_value().encode()
    if not _warned_no_secret:
        logger.warning("BL_AUTH__SECRET is not set; using a per-process secret (sessions reset on restart)")
        _warned_no_secret = True
    return _PROCESS_SECRET.encode()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(payload: str, auth: AuthSettings) -> str:
    return _b64(hmac.new(_signing_key(auth), payload.encode(), hashlib.sha256).digest())


def issue_token(
    subject: str, name: str, role: Role, *, auth: AuthSettings, now: float | None = None
) -> tuple[str, Principal]:
    issued = int(now if now is not None else time.time())
    principal = Principal(subject=subject, name=name, role=role, expires_at=issued + auth.token_ttl_hours * 3600)
    payload = _b64(json.dumps(
        {"sub": subject, "name": name, "role": role, "exp": principal.expires_at},
        separators=(",", ":"),
    ).encode())
    return f"{payload}.{_sign(payload, auth)}", principal


def verify_token(token: str, *, auth: AuthSettings, now: float | None = None) -> Principal:
    try:
        payload, signature = token.split(".", 1)
    except ValueError as exc:
        raise ValueError("malformed token") from exc
    if not hmac.compare_digest(_sign(payload, auth), signature):
        raise ValueError("bad signature")
    claims = json.loads(_unb64(payload))
    if claims.get("role") not in ("researcher", "admin"):
        raise ValueError("unknown role")
    if int(claims["exp"]) < int(now if now is not None else time.time()):
        raise ValueError("token expired")
    return Principal(subject=claims["sub"], name=claims["name"], role=claims["role"], expires_at=int(claims["exp"]))


def check_admin_password(candidate: str, *, auth: AuthSettings) -> bool:
    if auth.admin_password is None:
        return False
    return hmac.compare_digest(candidate.encode(), auth.admin_password.get_secret_value().encode())


def _auth_settings(request: Request) -> AuthSettings:
    auth: AuthSettings = request.app.state.settings.auth
    return auth


def _bearer(authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def optional_principal(request: Request, authorization: str | None = Header(None)) -> Principal | None:
    token = _bearer(authorization)
    if not token:
        return None
    try:
        return verify_token(token, auth=_auth_settings(request))
    except ValueError:
        return None


def require_principal(principal: Principal | None = Depends(optional_principal)) -> Principal:
    if principal is None:
        raise HTTPException(status_code=401, detail="Sign in to continue")
    return principal


def require_admin(
    request: Request,
    authorization: str | None = Header(None),
    x_admin_key: str | None = Header(None, alias="X-Admin-Key"),
) -> Principal:
    """Accept an admin bearer token, or the X-Admin-Key header for scripts."""
    auth = _auth_settings(request)
    if x_admin_key is not None:
        expected = auth.admin_api_key.get_secret_value() if auth.admin_api_key else None
        if expected and hmac.compare_digest(x_admin_key, expected):
            return Principal(subject="api-key", name="API key", role="admin", expires_at=0)
        raise HTTPException(status_code=403, detail="Invalid admin key")
    principal = optional_principal(request, authorization)
    if principal is None:
        raise HTTPException(status_code=401, detail="Sign in as an administrator")
    if principal.role != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required")
    return principal
