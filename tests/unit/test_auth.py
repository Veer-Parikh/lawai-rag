from __future__ import annotations

import pytest

from bharat_law.api.auth import issue_token, verify_token
from bharat_law.core.config import AuthSettings

AUTH = AuthSettings(secret="s" * 64)


def test_token_round_trip_preserves_role():
    token, principal = issue_token("demo-1", "Demo researcher", "researcher", now=1_000, auth=AUTH)
    verified = verify_token(token, now=1_001, auth=AUTH)
    assert verified == principal
    assert verified.role == "researcher"


def test_tampered_token_is_rejected():
    token, _ = issue_token("demo-1", "Demo researcher", "researcher", now=1_000, auth=AUTH)
    _payload, signature = token.split(".")
    forged, _ = issue_token("admin", "Administrator", "admin", now=1_000, auth=AUTH)
    with pytest.raises(ValueError, match="bad signature"):
        verify_token(f"{forged.split('.')[0]}.{signature}", now=1_001, auth=AUTH)


def test_expired_token_is_rejected():
    token, principal = issue_token("demo-1", "Demo researcher", "researcher", now=1_000, auth=AUTH)
    with pytest.raises(ValueError, match="expired"):
        verify_token(token, now=principal.expires_at + 1, auth=AUTH)


def test_malformed_token_is_rejected():
    with pytest.raises(ValueError):
        verify_token("not-a-token", auth=AUTH)


def test_tokens_signed_with_another_secret_are_rejected():
    token, _ = issue_token("demo-1", "Demo researcher", "researcher", now=1_000, auth=AUTH)
    with pytest.raises(ValueError, match="bad signature"):
        verify_token(token, now=1_001, auth=AuthSettings(secret="t" * 64))
