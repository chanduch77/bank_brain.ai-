"""Risk classification: safe/reversible vs. risky/irreversible (brief Section
3.4). Used in two places:

1. At discovery time (agent/artifact_builder.py), to set each recorded
   Step.risk and the capability's overall risk_level -- a capability is
   risky if any of its steps are.
2. At replay time (replay/executor.py), as a second, independent check
   against the *live* target, so a maliciously or accidentally mislabeled
   artifact can't just declare itself safe and skip the confirmation gate.

The rule: navigate/read are always safe (view-only, nothing to undo). A
click/type/select/press step is risky if it targets a known risky route
(safety/policy.yaml's risky_routes -- LegacyCore's dormant/close screens) OR
its target text matches a risky-action vocabulary (Submit/Confirm/Close/
Flag/Delete). This is a coarse, conservative heuristic on purpose: false
positives (an ordinary "Submit search" button flagged risky) cost an extra
confirmation click; false negatives (a genuinely destructive action that
slips through as "safe") cost regulated financial data. See REPORT.md
Section 6 for why we accept the former to avoid the latter.
"""

from __future__ import annotations

from bankbrain.capability.schema import ActionType, RiskLevel
from bankbrain.safety.policy import AllowlistPolicy

ALWAYS_SAFE_ACTIONS = {ActionType.navigate, ActionType.read, ActionType.wait, ActionType.assert_}


def classify_step(
    action: ActionType,
    target_text: str | None,
    current_url: str | None,
    policy: AllowlistPolicy,
) -> RiskLevel:
    if action in ALWAYS_SAFE_ACTIONS:
        return RiskLevel.safe
    if current_url and policy.is_risky_route(current_url):
        return RiskLevel.risky
    if policy.is_risky_text(target_text):
        return RiskLevel.risky
    return RiskLevel.safe


def capability_risk_level(step_risks: list[RiskLevel]) -> RiskLevel:
    return RiskLevel.risky if RiskLevel.risky in step_risks else RiskLevel.safe
