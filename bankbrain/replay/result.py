"""The replay result contract.

Section 3.3 of the brief names this explicitly: "Distinguish, in your result
contract, between: expected business outcomes ..., recoverable conditions
..., and hard failures ...". This module is that distinction made concrete as
types, not as an error message convention -- a caller (the chat console, or a
real AI agent) pattern-matches on `type`, never on string content.

Design choice: a **discriminated union of four Pydantic models**, not a single
result object with optional fields and a status enum. Reasons:

  * It's impossible to construct a result that is simultaneously "successful"
    and "carries an error" -- the type system enforces the distinction the
    brief asks for, instead of a convention callers have to remember to check.
  * Each variant only carries the fields that make sense for it (Success has
    `outputs`; HardFailure has `expected`/`observed`/`screenshot`). No
    "N/A unless ..." fields.
  * `Recovered` *wraps* a Success or BusinessOutcome rather than being a fifth
    parallel status. A recovered run that ultimately succeeded is still, from
    the caller's point of view, a success -- it just also wants to know
    recovery happened, for the stability signal (replay/stability.py) and for
    evidence. This mirrors how the brief frames "recoverable conditions": they
    are things that happen *on the way to* a business outcome, not an outcome
    themselves.

`code` on BusinessOutcome and HardFailure is a closed enum
(capability.schema.OutcomeCode / this module's FailureReason) -- see
capability/schema.py's OutcomeCode docstring for why closed vocabularies matter
here.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

from bankbrain.capability.schema import OutcomeCode, RecoveryAction


class FailureReason(str, Enum):
    """Why a HardFailure happened, at the executor level (as opposed to
    OutcomeCode, which is a *business* reason surfaced by the app itself)."""

    checkpoint_not_met = "checkpoint_not_met"
    locator_unresolved = "locator_unresolved"
    unexpected_dialog = "unexpected_dialog"
    session_expired = "session_expired"
    app_error = "app_error"
    timeout = "timeout"
    safety_blocked = "safety_blocked"


class RecoveryLogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str
    action: RecoveryAction
    attempt: int
    detected_text: str


class Success(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["success"] = "success"
    outputs: dict[str, str | int | float | bool] = Field(default_factory=dict)
    evidence_path: str
    steps_executed: int


class BusinessOutcome(BaseModel):
    """A legitimate, expected answer that is not a success in the "goal
    achieved" sense but is also emphatically not a bug. "No such customer" is
    the canonical example the brief gives; ineligible/inactive/zero-balance/
    permission-denied are LegacyCore's business-rule equivalents (see
    legacycore/data.py). The caller gets a stable `code` to branch on plus a
    human-readable `message` for display."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["business_outcome"] = "business_outcome"
    code: OutcomeCode
    message: str
    step_id: str
    evidence_path: str


class HardFailure(BaseModel):
    """Something genuinely went wrong and a human needs to look at it. Always
    carries enough to debug without re-running: which step, what we expected,
    what we actually observed, and where the screenshot/DOM snapshot landed."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["hard_failure"] = "hard_failure"
    reason: FailureReason
    step_id: str
    expected: str
    observed: str
    screenshot_path: str
    dom_snapshot_path: str | None = None
    evidence_path: str


Inner = Annotated[Union[Success, BusinessOutcome], Field(discriminator="type")]


class Recovered(BaseModel):
    """A run that hit one or more recoverable conditions (a known interstitial,
    a transient slow load) and self-healed via a deterministic RecoveryAction
    -- no LLM involved -- before reaching its final Success or BusinessOutcome.
    Kept as a wrapper (not a flag on Success) so replay/stability.py can report
    "N/10 runs needed recovery" as a first-class flakiness signal.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["recovered"] = "recovered"
    recoveries: list[RecoveryLogEntry]
    then: Inner


ReplayResult = Annotated[
    Union[Success, BusinessOutcome, Recovered, HardFailure],
    Field(discriminator="type"),
]


class ReplayResultEnvelope(BaseModel):
    """Wraps a ReplayResult so it can be validated/serialized standalone (a bare
    discriminated Union isn't directly usable as a pydantic "model" for
    model_validate_json at the top level in the same way)."""

    model_config = ConfigDict(extra="forbid")

    result: ReplayResult


def dump(result: Success | BusinessOutcome | Recovered | HardFailure) -> dict:
    return ReplayResultEnvelope(result=result).model_dump(mode="json")


def parse(data: dict) -> Success | BusinessOutcome | Recovered | HardFailure:
    return ReplayResultEnvelope.model_validate(data).result


def outcome_of(result: Success | BusinessOutcome | Recovered | HardFailure) -> str:
    """Terminal outcome type, unwrapping Recovered. Used by stability.py."""
    if isinstance(result, Recovered):
        return result.then.type
    return result.type
