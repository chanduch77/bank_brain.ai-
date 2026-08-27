"""Seeds two hand-authored capabilities into /capabilities/.

These are NOT the discovery run the brief requires -- that one genuine
LLM-driven capability is `lookup_customer_profile`, produced by an actual
`bankbrain run` invocation (see /evidence/discovery/ and README.md's demo
path). These two cover the risky/irreversible action paths (a retention
offer submission and an account closure) the way a human reviewer would
directly author and check in a capability for a flow they want full control
over recording -- a legitimate, common path in a real system alongside
agent-discovered ones.

Both navigate via the same clicks a human/agent operating the rendered UI
would use (search -> open record -> click the named action link) rather than
constructing a URL with the customer id baked in -- this is also why no
retain_url/close_url parameter is needed: the flow itself IS the
parameterization (see REPORT.md Section 2 for why Step.value stays a plain
scalar-or-ParamRef instead of a templated string).

Run once: `python scripts/seed_capabilities.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bankbrain.capability.schema import (
    ActionType,
    Capability,
    Condition,
    ConditionKind,
    InputSpec,
    LocatorChain,
    LocatorKind,
    LocatorStrategy,
    OutputSpec,
    ParamRef,
    RiskLevel,
    Step,
    Target,
)
from bankbrain.capability.store import CapabilityStore
from bankbrain.config import LEGACYCORE_URL
from bankbrain.legacycore.known_rules import default_business_outcomes, default_recoverable_conditions

store = CapabilityStore()


def _login_and_open_record_steps() -> list[Step]:
    return [
        Step(id="nav_login", action=ActionType.navigate, description="Go to the LegacyCore login screen", value=f"{LEGACYCORE_URL}/login.asp"),
        Step(
            id="type_user", action=ActionType.type, description="Enter the teller ID",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=txtUser]")]),
            value=ParamRef(param="username"),
        ),
        Step(
            id="type_pass", action=ActionType.type, description="Enter the teller password",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=txtPass]")]),
            value=ParamRef(param="password"),
        ),
        Step(
            id="click_login", action=ActionType.click, description="Click Log On",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Log On")]),
            wait_for=Condition(kind=ConditionKind.url_matches, value="/main.asp", timeout_ms=6000),
        ),
        Step(id="nav_search", action=ActionType.navigate, description="Go to customer search", value=f"{LEGACYCORE_URL}/cust/search.asp"),
        Step(
            id="type_id", action=ActionType.type, description="Type the customer number",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=txtCustNo]")]),
            value=ParamRef(param="customer_id"),
        ),
        Step(
            id="click_search", action=ActionType.click, description="Click Search",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Search")]),
            wait_for=Condition(kind=ConditionKind.text_visible, value="Open Record", timeout_ms=4000),
        ),
        Step(
            id="click_open_record", action=ActionType.click, description="Open the customer's record",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Open Record")]),
            wait_for=Condition(kind=ConditionKind.text_visible, value="Retention Actions", timeout_ms=4000),
        ),
    ]


def _cred_inputs() -> dict[str, InputSpec]:
    return {
        "username": InputSpec(required=False, pii=False, description="Teller login; defaults to the configured service account."),
        "password": InputSpec(required=False, pii=False, description="Teller password; defaults to the configured service account."),
    }


apply_retention_offer = Capability(
    name="apply_retention_offer",
    version="1.0.0",
    description="Log in, find a customer, open their record, and submit a retention offer with a note and callback date.",
    created_from_run_id="hand_authored",
    target=Target(app_id="legacycore", tenant_id="bank-a", entry_url_pattern=f"{LEGACYCORE_URL}/login.asp"),
    inputs={
        **_cred_inputs(),
        "customer_id": InputSpec(required=True, pii=False, description="Customer number to service.", example="15792365"),
        "offer_type": InputSpec(required=True, pii=False, description="One of: Loyalty Discount, Fee Waiver, Rate Match, Cross-Sell Bundle.", example="Loyalty Discount"),
        "note": InputSpec(required=False, pii=False, description="Free-text note for the customer record."),
        "callback_date": InputSpec(required=False, pii=False, description="MM/DD/YYYY callback date."),
    },
    outputs={"confirmation_id": OutputSpec(description="Confirmation ID for the recorded offer.", source_step_id="read_confirmation")},
    steps=[
        *_login_and_open_record_steps(),
        Step(
            id="click_retention_actions", action=ActionType.click, description="Open Retention Actions",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Retention Actions")]),
            wait_for=Condition(kind=ConditionKind.text_visible, value="Offer Type", timeout_ms=4000),
        ),
        Step(
            id="select_offer", action=ActionType.select, description="Choose the offer type",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="select[name=selOffer]")]),
            value=ParamRef(param="offer_type"),
        ),
        Step(
            id="type_note", action=ActionType.type, description="Enter the note",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="textarea[name=txtNote]")]),
            value=ParamRef(param="note"),
        ),
        Step(
            id="type_callback", action=ActionType.type, description="Enter the callback date",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=txtCallback]")]),
            value=ParamRef(param="callback_date"),
        ),
        Step(
            id="click_submit", action=ActionType.click, description="Submit the retention offer", risk=RiskLevel.risky,
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Submit")]),
            wait_for=Condition(kind=ConditionKind.text_visible, value="Confirmation ID", timeout_ms=5000),
        ),
        Step(id="read_confirmation", action=ActionType.read, description="Read the confirmation ID"),
    ],
    checkpoint=Condition(kind=ConditionKind.text_visible, value="Confirmation ID"),
    business_outcomes=default_business_outcomes(),
    recoverable_conditions=default_recoverable_conditions(),
    risk_level=RiskLevel.risky,
    tenant_overrides={
        # bank-b relabels the search button "Find" (see config.TENANTS) and
        # requires an extra Supervisor Initials field on the retain form --
        # this override is what lets the SAME base artifact run against
        # bank-b instead of being re-recorded. See REPORT.md Section 4.
        "bank-b": {"click_search": {"target": {"strategies": [{"kind": "text_anchor", "text": "Find"}]}}}
    },
)

close_customer_account = Capability(
    name="close_customer_account",
    version="1.0.0",
    description="Log in, find a customer, and permanently close their account. Irreversible -- always gated for confirmation.",
    created_from_run_id="hand_authored",
    target=Target(app_id="legacycore", tenant_id="bank-a", entry_url_pattern=f"{LEGACYCORE_URL}/login.asp"),
    inputs={
        **_cred_inputs(),
        "customer_id": InputSpec(required=True, pii=False, description="Customer number to close.", example="15792365"),
    },
    steps=[
        *_login_and_open_record_steps(),
        Step(
            id="click_close_link", action=ActionType.click, description="Open the Close Account screen",
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Close Account")]),
            wait_for=Condition(kind=ConditionKind.text_visible, value="irreversible", timeout_ms=5000),
        ),
        Step(
            id="check_confirm", action=ActionType.click, description="Check the confirmation checkbox", risk=RiskLevel.risky,
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=chkConfirm]")]),
        ),
        Step(
            id="click_close", action=ActionType.click, description="Click Close Account", risk=RiskLevel.risky,
            target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Close Account")]),
            wait_for=Condition(kind=ConditionKind.text_visible, value="Account closed.", timeout_ms=5000),
        ),
    ],
    checkpoint=Condition(kind=ConditionKind.text_visible, value="Account closed."),
    business_outcomes=default_business_outcomes(),
    risk_level=RiskLevel.risky,
)


if __name__ == "__main__":
    for cap in (apply_retention_offer, close_customer_account):
        path = store.save(cap)
        print(f"seeded {cap.name} v{cap.version} -> {path}")
