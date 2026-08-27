"""The standard business-outcome / recoverable-condition ruleset for the
LegacyCore vendor app.

Why this exists as a curated library rather than something the discovery
agent infers: a single discovery run only ever walks the *happy path* for
whatever goal it was given -- it never deliberately provokes "no such
customer" or a maintenance interstitial along the way. In a real integration
team, hardening a newly-discovered flow against the known failure modes of a
given vendor product is exactly this kind of exercise: a shared knowledge
base of "here's what this app's error screens look like," applied to every
capability recorded against it, not re-derived per capability. See
REPORT.md Section 4 for why this is also the seam that makes a base
capability reusable across tenants running the same underlying app.
"""

from __future__ import annotations

from bankbrain.capability.schema import (
    Condition,
    ConditionKind,
    OutcomeCode,
    OutcomeRule,
    RecoveryAction,
    RecoveryRule,
)


def default_business_outcomes() -> list[OutcomeRule]:
    return [
        OutcomeRule(
            detect=Condition(kind=ConditionKind.text_visible, value="No customer record found"),
            code=OutcomeCode.not_found,
            message="No customer exists with that number.",
        ),
        OutcomeRule(
            detect=Condition(kind=ConditionKind.text_visible, value="ACCOUNT INACTIVE"),
            code=OutcomeCode.inactive,
            message="Account is inactive; reactivate before servicing.",
        ),
        OutcomeRule(
            detect=Condition(kind=ConditionKind.text_visible, value="Ineligible: product limit reached"),
            code=OutcomeCode.ineligible,
            message="Customer already holds the maximum number of products.",
        ),
        OutcomeRule(
            detect=Condition(kind=ConditionKind.text_visible, value="Not applicable: zero balance"),
            code=OutcomeCode.zero_balance,
            message="Action does not apply to a zero-balance account.",
        ),
        OutcomeRule(
            detect=Condition(kind=ConditionKind.text_visible, value="Access denied: region not authorized"),
            code=OutcomeCode.permission_denied,
            message="The current teller is not authorized to service this region.",
        ),
    ]


def default_recoverable_conditions() -> list[RecoveryRule]:
    return [
        RecoveryRule(
            detect=Condition(kind=ConditionKind.text_visible, value="System Maintenance Notice"),
            action=RecoveryAction.dismiss_interstitial,
            max_attempts=2,
        ),
        RecoveryRule(
            detect=Condition(kind=ConditionKind.text_visible, value="Record locked by another teller"),
            action=RecoveryAction.retry_load,
            max_attempts=2,
        ),
        RecoveryRule(
            detect=Condition(kind=ConditionKind.text_visible, value="SESSION EXPIRED"),
            action=RecoveryAction.relogin,
            max_attempts=1,
        ),
    ]
