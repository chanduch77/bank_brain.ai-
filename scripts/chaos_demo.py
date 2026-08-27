"""Deterministically injects a chaos condition into a saved capability's
first navigate step and replays it, to produce reproducible "recoverable
condition" evidence on demand -- see LegacyCore's `?chaos=` query flag
(bankbrain/legacycore/chaos.py) and REPORT.md Section 3.

Usage:
    python scripts/chaos_demo.py interstitial   # System Maintenance Notice, dismissed automatically
    python scripts/chaos_demo.py locked         # record locked by another teller, retried automatically
    python scripts/chaos_demo.py expire         # forced session timeout, relogin performed automatically
    python scripts/chaos_demo.py error          # HTTP 500 app error -- NOT recoverable; produces a HardFailure
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bankbrain.capability.store import CapabilityStore
from bankbrain.perception.browser_surface import BrowserSurface
from bankbrain.replay import executor
from bankbrain.replay.result import dump
from bankbrain.safety.policy import AllowlistPolicy


def run(kind: str, capability_name: str = "apply_retention_offer", customer_id: str = "15792365") -> dict:
    store = CapabilityStore()
    cap = store.load(capability_name)

    # Find the step that navigates to the customer-search screen and inject
    # the chaos flag into its URL -- this is the same technique
    # tests/test_replay_integration.py uses, just exposed as a runnable demo.
    target_step = next(s for s in cap.steps if s.id == "nav_search")
    original = target_step.value
    sep = "&" if "?" in original else "?"
    target_step.value = f"{original}{sep}chaos={kind}"

    inputs = {"customer_id": customer_id, "offer_type": "Loyalty Discount", "note": "chaos demo", "callback_date": "09/20/2026"}
    policy = AllowlistPolicy.load()

    with BrowserSurface(headless=True) as surface:
        try:
            result = executor.execute(cap, inputs, surface, policy=policy)
        except executor.NeedsConfirmation as nc:
            print(f"(paused for confirmation at step {nc.step.id!r} -- this demo only exercises the "
                  f"recoverable-condition path, not the risky-step gate; run `bankbrain replay` for that)")
            return {"status": "needs_confirmation", "step": nc.step.id}

    payload = dump(result)
    print(json.dumps(payload, indent=2, default=str))
    return payload


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "interstitial"
    run(kind)
