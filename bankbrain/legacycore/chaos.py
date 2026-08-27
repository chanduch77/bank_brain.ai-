"""Deterministic + ambient chaos injection for LegacyCore.

Two modes, both real (not simulated after the fact):

1. Deterministic, per-request, via `?chaos=<kind>` on any request. This is what
   evidence capture uses -- you can point a replay at a URL with
   `&chaos=interstitial` and reliably reproduce the exact recoverable
   condition you want a screenshot of, instead of hoping a random roll lines
   up. It also lets a `Capability`'s `recoverable_conditions` be exercised in
   a unit/integration test deterministically.
2. Ambient, ~random, via the `LEGACYCORE_CHAOS=1` environment variable -- a
   small per-request probability of injecting *something*, to demonstrate the
   system holds up outside of hand-picked scenarios too. Off by default so the
   main demo path is not flaky.

Each kind maps to exactly one exceptional state named in the brief's Section 1:
"validation errors" (handled in app.py's form logic, not here), "record not
found" (data.py), "permission denials" (data.py), "unexpected confirmation
dialogs" (perception/browser_surface.py's dialog handler), "session/timeout
expiry" (auth.py + `expire` kind below), "transient slowness" (`slow`), and
"outright app errors" (`error`). `locked` covers "record locked by another
teller," a recoverable condition specific to a shared-record servicing system.
"""

from __future__ import annotations

import os
import random
import time

CHAOS_KINDS = {"interstitial", "slow", "locked", "error", "expire"}

# "expire" simulates a session dying mid-flow. Like `locked` (see
# legacycore/data.py::consume_lock), it must clear after being observed once,
# or a replay's `relogin` recovery could never succeed -- re-navigating to
# the exact same chaos=expire URL would just show "session expired" forever
# regardless of how many times the recovery logs back in. Kept as a
# process-global counter (not per-customer) since a session isn't scoped to
# one customer record the way a record lock is.
_expire_countdown = -1


def consume_expire(attempts_to_clear: int = 1) -> bool:
    global _expire_countdown
    if _expire_countdown < 0:
        _expire_countdown = attempts_to_clear
    expired = _expire_countdown > 0
    _expire_countdown -= 1
    return expired


def ambient_enabled() -> bool:
    return os.environ.get("LEGACYCORE_CHAOS", "0") == "1"


def resolve_kind(query_chaos: str | None) -> str | None:
    """A query-flag request always wins (deterministic evidence capture). If
    none is given and ambient chaos is on, roll a small chance of a random
    kind. Otherwise no chaos."""
    if query_chaos and query_chaos in CHAOS_KINDS:
        return query_chaos
    if ambient_enabled() and random.random() < 0.08:
        return random.choice(list(CHAOS_KINDS))
    return None


def slow_load(seconds: float | None = None) -> None:
    time.sleep(seconds if seconds is not None else random.uniform(3, 8))
