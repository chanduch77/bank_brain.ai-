"""Condition evaluation + the two detector passes that give replay its
error-taxonomy behavior: business outcomes vs. recoverable conditions vs. (by
elimination) hard failures.

Ordering matters and is fixed here, not left to caller discretion: on every
step, `check_business_outcomes` runs before `check_recoverable_conditions`.
An outcome always wins. This is deliberate -- imagine a screen that is both
"blank because the record doesn't exist" and, coincidentally, also matches a
generic slow-load heuristic; treating it as a business outcome first means
the caller gets "no such customer," not a spurious retry loop.
"""

from __future__ import annotations

from bankbrain.capability.schema import Condition, ConditionKind, OutcomeRule, RecoveryRule
from bankbrain.perception.surface import Surface


def evaluate_condition(surface: Surface, cond: Condition) -> bool:
    if cond.kind == ConditionKind.url_matches:
        return cond.value in surface.current_url()
    if cond.kind == ConditionKind.text_visible:
        return cond.value in surface.read_text()
    if cond.kind == ConditionKind.text_absent:
        return cond.value not in surface.read_text()
    if cond.kind == ConditionKind.element_visible:
        return surface.find_by_text(cond.value) is not None
    return False


def wait_until(surface: Surface, cond: Condition, poll_ms: int = 150) -> bool:
    """Condition-based wait with a per-step budget -- never a fixed sleep.
    See perception/surface.py::idle_wait for why the poll step must go
    through the Surface, not `time.sleep`."""
    elapsed = 0
    while True:
        if evaluate_condition(surface, cond):
            return True
        if elapsed >= cond.timeout_ms:
            return False
        surface.idle_wait(poll_ms)
        elapsed += poll_ms


def check_business_outcomes(surface: Surface, rules: list[OutcomeRule]) -> OutcomeRule | None:
    for rule in rules:
        if evaluate_condition(surface, rule.detect):
            return rule
    return None


def check_recoverable_conditions(surface: Surface, rules: list[RecoveryRule]) -> RecoveryRule | None:
    for rule in rules:
        if evaluate_condition(surface, rule.detect):
            return rule
    return None
