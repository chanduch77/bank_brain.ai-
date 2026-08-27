import pytest
from pydantic import ValidationError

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
    Step,
    Target,
)


def _base_kwargs(**overrides):
    kwargs = dict(
        name="lookup_customer_profile",
        version="1.0.0",
        description="Search LegacyCore for a customer by number and read their profile.",
        created_from_run_id="run_test",
        target=Target(app_id="legacycore", entry_url_pattern="http://x/login.asp"),
        inputs={"customer_id": InputSpec(example="15634602")},
        steps=[
            Step(id="nav", action=ActionType.navigate, description="Go to search", value="http://x"),
            Step(
                id="click",
                action=ActionType.click,
                description="Click Search",
                target=LocatorChain(strategies=[LocatorStrategy(kind=LocatorKind.text_anchor, text="Search")]),
            ),
        ],
        checkpoint=Condition(kind=ConditionKind.text_visible, value="Customer Profile"),
    )
    kwargs.update(overrides)
    return kwargs


def test_valid_capability_round_trips_through_json():
    cap = Capability(**_base_kwargs())
    restored = Capability.model_validate_json(cap.model_dump_json())
    assert restored == cap


def test_step_referencing_undeclared_param_is_rejected():
    steps = [
        Step(id="type", action=ActionType.type, description="Type it", value=ParamRef(param="ghost")),
    ]
    with pytest.raises(ValidationError, match="undeclared inputs"):
        Capability(**_base_kwargs(steps=steps))


def test_duplicate_step_ids_are_rejected():
    steps = [
        Step(id="a", action=ActionType.navigate, description="one", value="http://x"),
        Step(id="a", action=ActionType.navigate, description="two", value="http://y"),
    ]
    with pytest.raises(ValidationError, match="duplicate step id"):
        Capability(**_base_kwargs(steps=steps))


def test_output_referencing_unknown_step_is_rejected():
    with pytest.raises(ValidationError, match="unknown step"):
        Capability(**_base_kwargs(outputs={"balance": OutputSpec(source_step_id="does_not_exist")}))


def test_raw_numeric_id_in_step_description_is_rejected():
    with pytest.raises(ValidationError, match="raw numeric IDs"):
        Step(id="x", action=ActionType.navigate, description="Look up 15634602 directly", value="http://x")


def test_tenant_override_unknown_step_is_rejected():
    with pytest.raises(ValidationError, match="unknown step ids"):
        Capability(**_base_kwargs(tenant_overrides={"bank-b": {"ghost_step": {}}}))


def test_resolve_for_tenant_merges_step_override_without_mutating_base():
    cap = Capability(
        **_base_kwargs(
            tenant_overrides={
                "bank-b": {"click": {"target": {"strategies": [{"kind": "text_anchor", "text": "Find"}]}}}
            }
        )
    )
    resolved = cap.resolve_for_tenant("bank-b")
    assert resolved.steps[1].target.strategies[0].text == "Find"
    # base artifact is untouched
    assert cap.steps[1].target.strategies[0].text == "Search"
    assert cap.resolve_for_tenant("bank-a") is cap  # no override => same object, no copy needed


def test_semver_format_enforced():
    with pytest.raises(ValidationError):
        Capability(**_base_kwargs(version="v1"))
