"""Process-wide configuration, sourced from environment variables with local
defaults. Nothing here is a real secret -- see safety/redact.py and REPORT.md
Section 6 for what "never persist secrets" actually means in this repo (the
Anthropic API key and LegacyCore's demo teller password are the two values
that must never land in an artifact, log line, or evidence file).
"""

from __future__ import annotations

import os

LEGACYCORE_URL = os.environ.get("LEGACYCORE_URL", "http://127.0.0.1:8000")
CONSOLE_URL = os.environ.get("CONSOLE_URL", "http://127.0.0.1:8001")

# Used only by the replay executor's `relogin` recovery action, to re-establish
# a LegacyCore session after a detected timeout. Deliberately NOT a Capability
# input parameter -- it must never be serialized into an artifact. See
# replay/executor.py::_recover and REPORT.md Section 6 ("Safety").
LEGACYCORE_TELLER_USERNAME = os.environ.get("LEGACYCORE_TELLER_USERNAME", "teller1")
LEGACYCORE_TELLER_PASSWORD = os.environ.get("LEGACYCORE_TELLER_PASSWORD", "demo")

ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")

DATA_STATE_DIR = os.environ.get("BANKBRAIN_STATE_DIR", "data/state")
EVIDENCE_DIR = os.environ.get("BANKBRAIN_EVIDENCE_DIR", "evidence")

TENANTS: dict[str, dict] = {
    "bank-a": {
        "id": "bank-a",
        "name": "First Union Community Bank",
        "primary": "#0b3d91",
        "accent": "#7a1f1f",
        "search_label": "Search",
        "custno_label": "Customer No.",
        "extra_retain_field": None,
    },
    "bank-b": {
        "id": "bank-b",
        "name": "Meridian Trust Credit Union",
        "primary": "#295c1f",
        "accent": "#b8860b",
        "search_label": "Find",
        "custno_label": "Member #",
        "extra_retain_field": "Supervisor Initials",
    },
}


def tenant_config(tenant_id: str) -> dict:
    return TENANTS.get(tenant_id, TENANTS["bank-a"])


def turl(tenant_id: str, path: str) -> str:
    """Build a tenant-correct relative URL. bank-a is unprefixed (the
    'canonical' vendor app instance); any other tenant lives under /t/{id}/...
    See REPORT.md Section 4 for why this is the multi-tenant seam."""
    if tenant_id == "bank-a":
        return path
    return f"/t/{tenant_id}{path}"
