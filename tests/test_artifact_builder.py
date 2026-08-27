"""Validates the trajectory-compression logic in agent/artifact_builder.py
against a hand-built DiscoveryResult -- no LLM call involved. The one
genuine LLM-driven run required by the brief is produced separately (see
evidence/discovery/) and converted through this exact same code path."""

from __future__ import annotations

from bankbrain.agent.artifact_builder import build_capability
from bankbrain.agent.discovery import DiscoveryResult, TrajectoryStep
from bankbrain.capability.schema import ActionType, Condition, ConditionKind, LocatorKind, ParamRef, RiskLevel
from bankbrain.capability.lint import is_clean, lint


def _fake_result() -> DiscoveryResult:
    base = "http://127.0.0.1:8000"
    traj = [
        TrajectoryStep(0, "navigate", {"url": f"{base}/login.asp"}, url_before="", screenshot_before="s0.png", url_after=f"{base}/login.asp"),
        TrajectoryStep(1, "click", {"x": 140, "y": 65, "label": "teller id field"}, url_before=f"{base}/login.asp", screenshot_before="s1.png",
                       url_after=f"{base}/login.asp", dom_hint={"dom_path": "input[name=txtUser]"}),
        TrajectoryStep(2, "type", {"text": "teller1"}, url_before=f"{base}/login.asp", screenshot_before="s2.png", url_after=f"{base}/login.asp"),
        TrajectoryStep(3, "click", {"x": 140, "y": 97, "label": "password field"}, url_before=f"{base}/login.asp", screenshot_before="s3.png",
                       url_after=f"{base}/login.asp", dom_hint={"dom_path": "input[name=txtPass]"}),
        TrajectoryStep(4, "type", {"text": "demo"}, url_before=f"{base}/login.asp", screenshot_before="s4.png", url_after=f"{base}/login.asp"),
        TrajectoryStep(5, "click", {"x": 109, "y": 129, "label": "Log On"}, url_before=f"{base}/login.asp", screenshot_before="s5.png",
                       url_after=f"{base}/main.asp", dom_hint={"dom_path": "input[name=btnLogin]"}),
        TrajectoryStep(6, "navigate", {"url": f"{base}/cust/search.asp"}, url_before=f"{base}/main.asp", screenshot_before="s6.png",
                       url_after=f"{base}/cust/search.asp"),
        TrajectoryStep(7, "click", {"x": 140, "y": 49, "label": "Customer No. field"}, url_before=f"{base}/cust/search.asp",
                       screenshot_before="s7.png", url_after=f"{base}/cust/search.asp", dom_hint={"dom_path": "input[name=txtCustNo]"}),
        TrajectoryStep(8, "type", {"text": "15634602"}, url_before=f"{base}/cust/search.asp", screenshot_before="s8.png",
                       url_after=f"{base}/cust/search.asp"),
        TrajectoryStep(9, "click", {"x": 200, "y": 49, "label": "Search"}, url_before=f"{base}/cust/search.asp", screenshot_before="s9.png",
                       url_after=f"{base}/cust/search.asp"),
        TrajectoryStep(10, "read", {"label": "balance"}, url_before=f"{base}/cust/search.asp", screenshot_before="s10.png",
                       url_after=f"{base}/cust/search.asp"),
        TrajectoryStep(11, "done", {"summary": "Found the customer and read their record.", "output_label": "balance"},
                       url_before=f"{base}/cust/search.asp", screenshot_before="s11.png"),
    ]
    return DiscoveryResult(
        status="done",
        goal="Log in and look up customer 15634602",
        params={"username": "teller1", "password": "demo", "customer_id": "15634602"},
        target_url=f"{base}/login.asp",
        app_id="legacycore",
        tenant_id="bank-a",
        summary="Found the customer and read their record.",
        output_label="balance",
        trajectory=traj,
        run_id="discovery_test_001",
        evidence_dir="evidence/discovery/discovery_test_001",
    )


def test_click_type_pairs_are_merged_into_one_step():
    cap = build_capability(
        _fake_result(),
        name="lookup_customer_profile",
        checkpoint=Condition(kind=ConditionKind.text_visible, value="Open Record"),
        pii_params=set(),
    )
    type_steps = [s for s in cap.steps if s.action == ActionType.type]
    # 3 click+type pairs in the fixture (teller id, password, customer id) -> 3 merged type steps,
    # not 6 separate click/type steps.
    assert len(type_steps) == 3
    for s in type_steps:
        assert s.target is not None


def test_parameter_values_become_param_refs_not_literals():
    cap = build_capability(
        _fake_result(),
        name="lookup_customer_profile",
        checkpoint=Condition(kind=ConditionKind.text_visible, value="Open Record"),
    )
    values = [s.value for s in cap.steps if s.action == ActionType.type]
    assert all(isinstance(v, ParamRef) for v in values)
    assert {v.param for v in values} == {"username", "password", "customer_id"}
    # Credentials never appear anywhere in the artifact, not even as a documentation
    # example (see artifact_builder.py's _RUNTIME_INJECTED_PARAMS handling).
    dumped = cap.model_dump_json()
    assert "teller1" not in dumped and "demo" not in dumped
    # customer_id is NOT treated as sensitive in this system (only Surname is --
    # see safety/redact.py), so its example value legitimately documents the
    # capability, the way an OpenAPI example would.
    assert cap.inputs["customer_id"].example == "15634602"


def test_locator_chain_has_text_dom_and_visual_fallbacks_in_priority_order():
    cap = build_capability(
        _fake_result(), name="lookup_customer_profile", checkpoint=Condition(kind=ConditionKind.text_visible, value="Open Record")
    )
    click_step = next(s for s in cap.steps if s.action == ActionType.click)
    kinds = [strat.kind for strat in click_step.target.strategies]
    assert kinds == [LocatorKind.text_anchor, LocatorKind.dom_path, LocatorKind.visual_anchor]


def test_output_wired_to_labeled_read_step():
    cap = build_capability(
        _fake_result(), name="lookup_customer_profile", checkpoint=Condition(kind=ConditionKind.text_visible, value="Open Record")
    )
    assert "balance" in cap.outputs
    read_step_id = cap.outputs["balance"].source_step_id
    assert any(s.id == read_step_id and s.action == ActionType.read for s in cap.steps)


def test_inputs_declared_with_runtime_credentials_optional():
    cap = build_capability(
        _fake_result(), name="lookup_customer_profile", checkpoint=Condition(kind=ConditionKind.text_visible, value="Open Record")
    )
    assert cap.inputs["username"].required is False
    assert cap.inputs["password"].required is False
    assert cap.inputs["customer_id"].required is True


def test_built_capability_passes_lint():
    cap = build_capability(
        _fake_result(), name="lookup_customer_profile", checkpoint=Condition(kind=ConditionKind.text_visible, value="Open Record")
    )
    issues = lint(cap)
    assert is_clean(cap), issues


def test_navigate_step_that_changes_screen_gets_a_url_wait_for():
    cap = build_capability(
        _fake_result(), name="lookup_customer_profile", checkpoint=Condition(kind=ConditionKind.text_visible, value="Open Record")
    )
    login_click = next(s for s in cap.steps if s.action == ActionType.click and "Log On" in s.description)
    assert login_click.wait_for is not None
    assert login_click.wait_for.value == "/main.asp"
