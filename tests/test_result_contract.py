import pytest
from pydantic import ValidationError

from bankbrain.capability.schema import OutcomeCode, RecoveryAction
from bankbrain.replay.result import (
    BusinessOutcome,
    FailureReason,
    HardFailure,
    Recovered,
    RecoveryLogEntry,
    Success,
    dump,
    outcome_of,
    parse,
)


def test_each_variant_round_trips_through_dump_parse():
    variants = [
        Success(outputs={"balance": 1.0}, evidence_path="/e/1", steps_executed=3),
        BusinessOutcome(code=OutcomeCode.not_found, message="no such customer", step_id="s1", evidence_path="/e/2"),
        HardFailure(
            reason=FailureReason.checkpoint_not_met,
            step_id="s1",
            expected="profile visible",
            observed="blank",
            screenshot_path="/e/3.png",
            evidence_path="/e/3",
        ),
    ]
    variants.append(
        Recovered(
            recoveries=[
                RecoveryLogEntry(
                    step_id="s1", action=RecoveryAction.dismiss_interstitial, attempt=1, detected_text="Maintenance"
                )
            ],
            then=variants[0],
        )
    )
    for v in variants:
        assert parse(dump(v)) == v


def test_discriminator_rejects_unknown_type():
    with pytest.raises(ValidationError):
        parse({"result": {"type": "something_else"}})


def test_outcome_of_unwraps_recovered():
    inner = BusinessOutcome(code=OutcomeCode.inactive, message="inactive", step_id="s1", evidence_path="/e")
    wrapped = Recovered(
        recoveries=[
            RecoveryLogEntry(step_id="s1", action=RecoveryAction.retry_load, attempt=1, detected_text="slow load")
        ],
        then=inner,
    )
    assert outcome_of(wrapped) == "business_outcome"
    assert outcome_of(inner) == "business_outcome"


def test_success_and_hard_failure_are_structurally_distinct():
    # A caller must be able to tell these apart without inspecting field values --
    # only Success carries `outputs`, only HardFailure carries `screenshot_path`.
    assert "outputs" in Success.model_fields
    assert "outputs" not in HardFailure.model_fields
    assert "screenshot_path" in HardFailure.model_fields
    assert "screenshot_path" not in Success.model_fields
