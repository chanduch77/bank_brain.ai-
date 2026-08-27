"""End-to-end replay against a real, live LegacyCore instance and a real
Chromium tab (Playwright) -- no LLM involved anywhere in this file, by
design: this is the deterministic replay path (brief 3.3), proven against
the actual hostile target application rather than mocks. See
tests/conftest.py for how the server/browser fixtures are wired.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bankbrain.capability.schema import (
    ActionType,
    ApprovalState,
    Capability,
    Condition,
    ConditionKind,
    InputSpec,
    LocatorChain,
    LocatorKind,
    LocatorStrategy,
    OutcomeCode,
    OutcomeRule,
    OutputSpec,
    ParamRef,
    RecoveryAction,
    RecoveryRule,
    RiskLevel,
    Step,
    Target,
)
from bankbrain.legacycore.data import CSV_PATH
from bankbrain.replay import executor
from bankbrain.replay.result import BusinessOutcome, HardFailure, Recovered, Success
from bankbrain.safety.policy import AllowlistPolicy


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(CSV_PATH)


def lookup_capability(base_url: str, bad_locator: bool = False) -> Capability:
    """A hand-built capability equivalent to what agent/artifact_builder.py
    would emit from a discovery run: log in (credentials via optional
    ParamRefs, never literals -- see executor.py's _RUNTIME_DEFAULTS), search
    by customer number, and read the result."""
    custno_target = LocatorChain(
        strategies=[
            LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=doesNotExist]" if bad_locator else "input[name=txtCustNo]"),
            LocatorStrategy(kind=LocatorKind.text_anchor, text="__no_such_text__"),
        ]
    )
    return Capability(
        name="lookup_customer_profile",
        version="1.0.0",
        description="Log in, search LegacyCore for a customer by number, and read the result.",
        created_from_run_id="test",
        target=Target(app_id="legacycore", tenant_id="bank-a", entry_url_pattern=f"{base_url}/login.asp"),
        inputs={
            "customer_id": InputSpec(required=True, description="Customer number to search for."),
            "username": InputSpec(required=False, pii=False, description="Teller login (defaults to service account)."),
            "password": InputSpec(required=False, pii=False, description="Teller password (defaults to service account)."),
        },
        outputs={"result_text": OutputSpec(description="Raw search result text.", source_step_id="read_result")},
        steps=[
            Step(id="nav_login", action=ActionType.navigate, description="Go to the login screen", value=f"{base_url}/login.asp"),
            Step(
                id="type_user", action=ActionType.type, description="Enter teller ID",
                target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=txtUser]")]),
                value=ParamRef(param="username"),
            ),
            Step(
                id="type_pass", action=ActionType.type, description="Enter password",
                target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=txtPass]")]),
                value=ParamRef(param="password"),
            ),
            Step(
                id="click_login", action=ActionType.click, description="Click Log On",
                target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Log On")]),
                wait_for=Condition(kind=ConditionKind.url_matches, value="/main.asp", timeout_ms=6000),
            ),
            Step(id="nav_search", action=ActionType.navigate, description="Go to customer search", value=f"{base_url}/cust/search.asp"),
            Step(
                id="type_id", action=ActionType.type, description="Type the customer number",
                target=custno_target, value=ParamRef(param="customer_id"),
            ),
            Step(
                id="click_search", action=ActionType.click, description="Click Search",
                target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Search")]),
                wait_for=Condition(kind=ConditionKind.text_visible, value="Open Record", timeout_ms=3000),
            ),
            Step(id="read_result", action=ActionType.read, description="Read the search result"),
        ],
        checkpoint=Condition(kind=ConditionKind.text_visible, value="Open Record", timeout_ms=3000),
        business_outcomes=[
            OutcomeRule(
                detect=Condition(kind=ConditionKind.text_visible, value="No customer record found"),
                code=OutcomeCode.not_found,
                message="No customer found with that number.",
            )
        ],
        recoverable_conditions=[
            RecoveryRule(
                detect=Condition(kind=ConditionKind.text_visible, value="System Maintenance Notice"),
                action=RecoveryAction.dismiss_interstitial,
                max_attempts=2,
            ),
            RecoveryRule(
                detect=Condition(kind=ConditionKind.text_visible, value="SESSION EXPIRED"),
                action=RecoveryAction.relogin,
                max_attempts=1,
            ),
        ],
        risk_level=RiskLevel.safe,
    )


def detail_capability(base_url: str) -> Capability:
    """A second capability targeting /cust/detail.asp, used to exercise the
    'record locked by another teller' recoverable condition (LegacyCore only
    simulates that on the detail screen)."""
    return Capability(
        name="open_customer_detail",
        version="1.0.0",
        description="Log in and open a customer's detail record.",
        created_from_run_id="test",
        target=Target(app_id="legacycore", tenant_id="bank-a", entry_url_pattern=f"{base_url}/login.asp"),
        inputs={
            "customer_id": InputSpec(required=True),
            "username": InputSpec(required=False),
            "password": InputSpec(required=False),
            "detail_url": InputSpec(required=True),
        },
        steps=[
            Step(id="nav_login", action=ActionType.navigate, description="Go to login", value=f"{base_url}/login.asp"),
            Step(id="type_user", action=ActionType.type, description="Enter teller ID",
                 target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=txtUser]")]),
                 value=ParamRef(param="username")),
            Step(id="type_pass", action=ActionType.type, description="Enter password",
                 target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=txtPass]")]),
                 value=ParamRef(param="password")),
            Step(id="click_login", action=ActionType.click, description="Click Log On",
                 target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Log On")]),
                 wait_for=Condition(kind=ConditionKind.url_matches, value="/main.asp", timeout_ms=6000)),
            Step(
                id="nav_detail", action=ActionType.navigate, description="Open the customer's detail record",
                value=ParamRef(param="detail_url"),
                wait_for=Condition(kind=ConditionKind.text_visible, value="Customer Profile", timeout_ms=3000),
            ),
        ],
        checkpoint=Condition(kind=ConditionKind.text_visible, value="Cust #"),
        recoverable_conditions=[
            RecoveryRule(
                detect=Condition(kind=ConditionKind.text_visible, value="Record locked by another teller"),
                action=RecoveryAction.retry_load,
                max_attempts=2,
            )
        ],
    )


def close_capability(base_url: str) -> Capability:
    return Capability(
        name="close_customer_account",
        version="1.0.0",
        description="Log in and permanently close a customer's account. Irreversible.",
        created_from_run_id="test",
        target=Target(app_id="legacycore", tenant_id="bank-a", entry_url_pattern=f"{base_url}/login.asp"),
        inputs={
            "customer_id": InputSpec(required=True),
            "username": InputSpec(required=False),
            "password": InputSpec(required=False),
            "close_url": InputSpec(required=True),
        },
        steps=[
            Step(id="nav_login", action=ActionType.navigate, description="Go to login", value=f"{base_url}/login.asp"),
            Step(id="type_user", action=ActionType.type, description="Enter teller ID",
                 target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=txtUser]")]),
                 value=ParamRef(param="username")),
            Step(id="type_pass", action=ActionType.type, description="Enter password",
                 target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=txtPass]")]),
                 value=ParamRef(param="password")),
            Step(id="click_login", action=ActionType.click, description="Click Log On",
                 target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Log On")]),
                 wait_for=Condition(kind=ConditionKind.url_matches, value="/main.asp", timeout_ms=6000)),
            Step(id="nav_close", action=ActionType.navigate, description="Open the Close Account screen",
                 value=ParamRef(param="close_url"),
                 wait_for=Condition(kind=ConditionKind.text_visible, value="irreversible", timeout_ms=3000)),
            Step(id="check_confirm", action=ActionType.click, description="Check the confirmation box",
                 target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.dom_path, dom_path="input[name=chkConfirm]")])),
            Step(id="click_close", action=ActionType.click, description="Click Close Account (irreversible)",
                 target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Close Account")]),
                 risk=RiskLevel.risky,
                 wait_for=Condition(kind=ConditionKind.text_visible, value="Account closed.", timeout_ms=3000)),
        ],
        checkpoint=Condition(kind=ConditionKind.text_visible, value="Account closed."),
        risk_level=RiskLevel.risky,
    )


def _active_nonzero_customer(df, exclude_products_ge=4) -> int:
    row = df[(df.IsActiveMember == 1) & (df.Balance > 0) & (df.NumOfProducts < exclude_products_ge)].iloc[0]
    return int(row.CustomerId)


def test_success_lookup(legacycore_url, surface, df):
    cap = lookup_capability(legacycore_url)
    cid = _active_nonzero_customer(df)
    result = executor.execute(cap, {"customer_id": cid}, surface, policy=AllowlistPolicy.load())
    assert isinstance(result, Success)
    assert result.steps_executed == len(cap.steps)
    assert "Open Record" in result.outputs["result_text"]


def test_business_outcome_not_found(legacycore_url, surface):
    cap = lookup_capability(legacycore_url)
    result = executor.execute(cap, {"customer_id": "1"}, surface, policy=AllowlistPolicy.load())
    assert isinstance(result, BusinessOutcome)
    assert result.code == OutcomeCode.not_found
    assert result.step_id == "click_search"


def test_recovered_interstitial_then_success(legacycore_url, surface, df):
    cap = lookup_capability(legacycore_url)
    cap.steps[4].value = f"{legacycore_url}/cust/search.asp?chaos=interstitial"  # nav_search
    cid = _active_nonzero_customer(df)
    result = executor.execute(cap, {"customer_id": cid}, surface, policy=AllowlistPolicy.load())
    assert isinstance(result, Recovered)
    assert result.recoveries[0].action == RecoveryAction.dismiss_interstitial
    assert isinstance(result.then, Success)


def test_recovered_locked_record(legacycore_url, surface, df):
    cid = _active_nonzero_customer(df)
    cap = detail_capability(legacycore_url)
    result = executor.execute(
        cap,
        {"customer_id": cid, "detail_url": f"{legacycore_url}/cust/detail.asp?id={cid}&chaos=locked"},
        surface,
        policy=AllowlistPolicy.load(),
    )
    assert isinstance(result, Recovered)
    assert result.recoveries[0].action == RecoveryAction.retry_load
    assert isinstance(result.then, Success)


def test_hard_failure_bad_locator(legacycore_url, surface, df):
    cap = lookup_capability(legacycore_url, bad_locator=True)
    cid = _active_nonzero_customer(df)
    result = executor.execute(cap, {"customer_id": cid}, surface, policy=AllowlistPolicy.load())
    assert isinstance(result, HardFailure)
    assert result.step_id == "type_id"
    assert result.screenshot_path
    assert result.dom_snapshot_path


def test_risky_step_needs_confirmation_when_draft(legacycore_url, surface, df):
    cid = _active_nonzero_customer(df)
    cap = close_capability(legacycore_url)  # approval_state defaults to "draft"
    with pytest.raises(executor.NeedsConfirmation) as excinfo:
        executor.execute(
            cap,
            {"customer_id": cid, "close_url": f"{legacycore_url}/cust/close.asp?id={cid}"},
            surface,
            policy=AllowlistPolicy.load(),
        )
    # The whole /cust/close.asp route is risky (safety/policy.yaml), so
    # confirmation is required before ANY interaction on that screen, not
    # just the final destructive click -- a deliberately conservative
    # property (see REPORT.md Section 6): an unattended run can't even
    # start checking the confirmation box without a human's go-ahead.
    assert excinfo.value.step.id == "check_confirm"


def test_risky_step_proceeds_when_approved_and_confirmed(legacycore_url, surface, df):
    cid = _active_nonzero_customer(df)
    cap = close_capability(legacycore_url).model_copy(update={"approval_state": ApprovalState.approved})
    result = executor.execute(
        cap,
        {"customer_id": cid, "close_url": f"{legacycore_url}/cust/close.asp?id={cid}"},
        surface,
        policy=AllowlistPolicy.load(),
        confirm_risky=True,
    )
    assert isinstance(result, Success)
