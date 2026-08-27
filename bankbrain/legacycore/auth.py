"""Teller login + session handling for LegacyCore.

A real core banking terminal session times out fast (regulatory + shoulder-
surfing concerns). We model that literally: a signed, timestamped cookie with
a 5-minute idle timeout. When it expires mid-flow, LegacyCore renders a
distinct "Session Expired" screen rather than silently redirecting to login --
that's what makes session expiry a *detectable, recoverable condition*
(replay/detectors.py -> RecoveryAction.relogin) instead of an ambiguous
HardFailure.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

SESSION_COOKIE = "lc_session"
SESSION_TIMEOUT_SECONDS = 300  # 5 minutes
_SECRET = "legacycore-dev-secret-do-not-use-in-prod"  # local demo only; never a real secret

TELLERS: dict[str, dict] = {
    "teller1": {"password": "demo", "role": "US", "display_name": "J. Rivera"},
    "tellerfr": {"password": "demo", "role": "FR", "display_name": "M. Dupont"},
}

_serializer = URLSafeTimedSerializer(_SECRET, salt="lc-session")


@dataclass
class Session:
    username: str
    role: str
    tenant: str
    issued_at: float


def authenticate(username: str, password: str) -> dict | None:
    teller = TELLERS.get(username)
    if teller and teller["password"] == password:
        return teller
    return None


def create_session_cookie(username: str, role: str, tenant: str) -> str:
    return _serializer.dumps({"u": username, "r": role, "t": tenant, "iat": time.time()})


def read_session(cookie_value: str | None) -> Session | None:
    """Returns None for a missing/invalid/expired cookie. Callers render the
    'Session Expired' page on None (mid-flow) or redirect to login (fresh)."""
    if not cookie_value:
        return None
    try:
        data = _serializer.loads(cookie_value, max_age=SESSION_TIMEOUT_SECONDS)
    except (BadSignature, SignatureExpired):
        return None
    return Session(username=data["u"], role=data["r"], tenant=data["t"], issued_at=data["iat"])
