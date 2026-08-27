"""Redaction: never persist secrets or raw sensitive data into artifacts or
logs (brief Section 3.4). This module is the single place that decides what
"regulated financial data" means for this system and how it gets masked --
every logger, evidence writer, and transcript writer routes through it rather
than each inventing its own rule.

What we treat as sensitive, and why:

* Surnames (the CSV's only PII field) -- shown on screen to a teller doing
  their job, never written to disk unmasked outside of LegacyCore's own
  request/response cycle.
* Account balances -- not secret in the way a password is, but still
  customer financial data; rounded rather than dropped, because "balance ~
  $84k" is still useful for debugging a run without exposing the exact
  figure.
* Anything that looks like a credential, API key, or session cookie value --
  matched structurally (key=value pairs whose key looks like a secret), not
  by an exhaustive list, because the whole point is to catch things we didn't
  anticipate.
* Long digit runs that could be a customer/account number -- redacted in
  free-text log *messages* (not in structured JSON fields that are supposed
  to carry an ID, like a capability's `outputs`) since a stray literal ID
  embedded in a sentence is the most common accidental-leak shape.
"""

from __future__ import annotations

import re

_SECRET_KEY_RE = re.compile(
    r"(?i)\b(api[_-]?key|password|token|secret|cookie|authorization)\b\s*[:=]\s*(\S+)"
)
_LONG_DIGIT_RE = re.compile(r"\b\d{7,}\b")


def redact_surname(surname: str) -> str:
    if not surname:
        return surname
    return f"{surname[0]}{'*' * max(len(surname) - 1, 3)}"


def redact_balance(balance: float) -> float:
    """Round to the nearest 1000 for logs/evidence. Exact values still flow
    through Capability `outputs` -- see capability/schema.py's OutputSpec --
    because the caller (an AI agent acting on a customer's behalf) needs the
    real number; only the human-facing trail does not."""
    return round(balance / 1000.0) * 1000.0


def redact_secrets_in_text(text: str) -> str:
    text = _SECRET_KEY_RE.sub(lambda m: f"{m.group(1)}=<redacted>", text)
    return text


def redact_ids_in_text(text: str) -> str:
    return _LONG_DIGIT_RE.sub("<id-redacted>", text)


def redact_free_text(text: str) -> str:
    """Applied to anything headed for a log line or a discovery transcript:
    strip secrets, then mask long digit runs. Never applied to a
    Capability's own typed `outputs` -- those are the point of the system."""
    return redact_ids_in_text(redact_secrets_in_text(text))


def redact_customer_dict(customer: dict) -> dict:
    """Used by evidence writers when a full customer record needs to be
    logged for debugging (e.g. alongside a HardFailure) without leaking the
    surname."""
    d = dict(customer)
    if "Surname" in d:
        d["Surname"] = redact_surname(d["Surname"])
    if "Balance" in d and isinstance(d["Balance"], (int, float)):
        d["Balance"] = redact_balance(d["Balance"])
    return d
