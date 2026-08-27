"""Deterministic replay: executes a Capability's recorded steps against a live
Surface with **no LLM in the loop** (brief 3.3). This module is the
production execution path an AI agent triggers.

Per-step algorithm:

  1. Safety gate (safety/policy.py + safety/risk.py). A navigate target must
     match the allowlist's domain+route; every action type must be in the
     allowlist; a step classified risky (by its own recorded `risk` OR a
     live re-classification against the current screen -- belt and
     suspenders) raises NeedsConfirmation unless the capability is approved
     and the caller opted in. This is an *escalation trigger*
     (see NeedsConfirmation's docstring), not a ReplayResult variant.
  2. Perform the action via the Surface (resolving `target` through
     replay/locator.py's fallback chain when the step has one).
  3. Wait for the step's own postcondition, if declared -- condition-based,
     never a fixed sleep (perception/surface.py::idle_wait).
  4. Detect: business outcome first, then recoverable condition (fixed
     order -- see replay/detectors.py's module docstring). A recoverable
     condition triggers a bounded, deterministic RecoveryAction and re-checks
     up to `max_attempts` times before giving up and returning a HardFailure.

After every step runs clean, the capability's overall `checkpoint` is
verified -- reaching the last step without an exception is not itself
success; per the brief's glossary, "a checkpoint confirms you actually
reached the state you expected, rather than assuming the click worked."
"""

from __future__ import annotations

import re

from bankbrain.capability.schema import (
    ActionType,
    Capability,
    Condition,
    ConditionKind,
    OutcomeRule,
    ParamRef,
    RecoveryAction,
    RecoveryRule,
    RiskLevel,
    Step,
)
from bankbrain.config import LEGACYCORE_TELLER_PASSWORD, LEGACYCORE_TELLER_USERNAME
from bankbrain.perception.surface import Surface
from bankbrain.replay import detectors, locator
from bankbrain.replay.evidence import EvidenceWriter, new_run_id
from bankbrain.replay.result import (
    BusinessOutcome,
    FailureReason,
    HardFailure,
    Recovered,
    RecoveryLogEntry,
    Success,
    dump,
)
from bankbrain.safety.policy import AllowlistPolicy
from bankbrain.safety.risk import classify_step

ReplayOutcome = Success | BusinessOutcome | Recovered | HardFailure


class NeedsConfirmation(Exception):
    """Raised when a risky step needs a human decision before it can
    proceed. Deliberately NOT a ReplayResult variant -- the brief specifies
    three outcome shapes plus recovery-wrapping, and "awaiting operator
    confirmation" is a different axis (a *pause*, not a *result*). Callers
    (bankbrain replay CLI, console/chat.py) catch this and open an
    intervention request via handoff/store.py. See REPORT.md Section 5."""

    def __init__(self, step: Step, capability_name: str, run_id: str, evidence_path: str):
        self.step = step
        self.capability_name = capability_name
        self.run_id = run_id
        self.evidence_path = evidence_path
        super().__init__(f"step {step.id!r} of {capability_name} is risky and unconfirmed")


class SafetyBlocked(Exception):
    def __init__(self, step: Step, reason: str):
        self.step = step
        self.reason = reason
        super().__init__(reason)


class MissingInput(Exception):
    """Raised up front, before any step runs, when a capability's genuinely
    required input (InputSpec.required=True, no runtime default) is absent
    from `inputs`. Deliberately checked before touching the Surface at all
    -- the alternative is discovering this lazily, mid-flight, when some
    later step's ParamRef can't resolve (_value_of used to raise a bare
    KeyError there), which risks running several real, possibly
    side-effecting steps before failing on an input problem that was known
    from the start. Callers (console/chat.py) catch this and ask for the
    missing value instead of letting a KeyError escape as an unhandled
    error. Optional inputs (required=False) are NOT this exception's
    concern -- they're backfilled to "" in execute() itself, since an
    unresolved ParamRef there is a normal "user didn't supply it" case, not
    a failure."""

    def __init__(self, missing: list[str], capability_name: str, run_id: str):
        self.missing = missing
        self.capability_name = capability_name
        self.run_id = run_id
        super().__init__(f"{capability_name} is missing required input(s): {', '.join(missing)}")


class _Ctx:
    def __init__(
        self,
        surface: Surface,
        policy: AllowlistPolicy,
        evidence: EvidenceWriter,
        confirm_risky: bool,
        confirmed_step_ids: frozenset[str] = frozenset(),
    ):
        self.surface = surface
        self.policy = policy
        self.evidence = evidence
        self.confirm_risky = confirm_risky
        self.confirmed_step_ids = confirmed_step_ids
        self.captured: dict[str, str] = {}
        self.recoveries: list[RecoveryLogEntry] = []


# Credential-injection seam: a capability's login steps reference these as
# *optional* ParamRefs (see agent/artifact_builder.py), never as literals --
# the demo service-account password must not be serialized into an artifact.
# A caller may still override with e.g. a supervisor's own credentials by
# passing `username`/`password` explicitly; only the fallback is implicit.
_RUNTIME_DEFAULTS = {
    "username": lambda: LEGACYCORE_TELLER_USERNAME,
    "password": lambda: LEGACYCORE_TELLER_PASSWORD,
}


def _value_of(value: str | ParamRef | None, inputs: dict) -> str | None:
    if value is None:
        return None
    if isinstance(value, ParamRef):
        if value.param in inputs:
            return str(inputs[value.param])
        if value.param in _RUNTIME_DEFAULTS:
            return str(_RUNTIME_DEFAULTS[value.param]())
        raise KeyError(f"no value supplied for required input {value.param!r}")
    return str(value)


def _target_text(step: Step) -> str | None:
    if not step.target:
        return None
    for strat in step.target.strategies:
        if strat.text:
            return strat.text
    return None


def verify_checkpoint(cap: Capability, surface: Surface) -> bool:
    """Standalone checkpoint check, used by the handoff resume path
    (handoff/store.py + console/app.py) to test whether an operator's manual
    actions already reached the capability's success condition -- if so,
    there's nothing left for automation to do. See execute()'s docstring."""
    return detectors.wait_until(surface, cap.checkpoint)


def execute(
    cap: Capability,
    inputs: dict,
    surface: Surface,
    policy: AllowlistPolicy | None = None,
    confirm_risky: bool = False,
    run_id: str | None = None,
    start_at_step_id: str | None = None,
    confirmed_step_ids: frozenset[str] = frozenset(),
) -> ReplayOutcome:
    """The single entry point production code (or the CLI) calls. Raises
    NeedsConfirmation or SafetyBlocked rather than returning them -- both are
    control-flow signals for the caller, not data the caller branches on.

    `start_at_step_id`, combined with `run_id` set to the *original* run's
    id, is how a handoff resumes: the Surface is already sitting wherever the
    pause left it (it was never closed -- see handoff/store.py), so replay
    can skip every step before the one that paused and continue the same
    evidence log rather than starting over.
    """
    policy = policy or AllowlistPolicy.load()
    run_id = run_id or new_run_id("replay")
    evidence = EvidenceWriter(run_id, kind="replay")
    ctx = _Ctx(surface, policy, evidence, confirm_risky, confirmed_step_ids)

    # Reconcile the caller-supplied inputs against the capability's own
    # InputSpec before running anything: genuinely required inputs missing
    # a value (and no runtime default -- see _RUNTIME_DEFAULTS) fail fast
    # and clean; optional ones missing a value backfill to "" so a step's
    # ParamRef always has *something* to type, rather than crashing deep
    # inside a step on a field nobody was obligated to fill in.
    missing_required = [
        name
        for name, spec in cap.inputs.items()
        if spec.required and name not in _RUNTIME_DEFAULTS and not str(inputs.get(name, "")).strip()
    ]
    if missing_required:
        evidence.log({"event": "missing_input", "missing": missing_required})
        raise MissingInput(missing_required, cap.name, run_id)
    inputs = {
        **{name: "" for name, spec in cap.inputs.items() if not spec.required and name not in _RUNTIME_DEFAULTS},
        **inputs,
    }

    safe_inputs = {k: ("<redacted>" if cap.inputs.get(k) and cap.inputs[k].pii else v) for k, v in inputs.items()}
    evidence.log(
        {
            "event": "start" if not start_at_step_id else "resume",
            "capability": cap.name,
            "version": cap.version,
            "inputs": safe_inputs,
            "run_id": run_id,
            "start_at_step_id": start_at_step_id,
        }
    )

    steps = cap.steps
    if start_at_step_id:
        ids = [s.id for s in steps]
        if start_at_step_id in ids:
            steps = steps[ids.index(start_at_step_id) :]

    steps_executed = 0
    for step in steps:
        short_circuit = _run_step(cap, step, inputs, ctx, run_id)
        steps_executed += 1
        if short_circuit is not None:
            return _finish(short_circuit, ctx, steps_executed)

    met = detectors.wait_until(surface, cap.checkpoint)
    evidence.log({"event": "checkpoint", "met": met, "condition": cap.checkpoint.value})
    if not met:
        result = HardFailure(
            reason=FailureReason.checkpoint_not_met,
            step_id=cap.steps[-1].id,
            expected=f"{cap.checkpoint.kind.value}: {cap.checkpoint.value!r}",
            observed=surface.read_text()[:300],
            screenshot_path=evidence.save_screenshot(surface.screenshot(), "checkpoint_failed"),
            dom_snapshot_path=evidence.save_dom_snapshot(surface.dom_snapshot(), "checkpoint_failed"),
            evidence_path=evidence.path_str(),
        )
        return _finish(result, ctx, steps_executed)

    outputs = _extract_outputs(cap, ctx)
    return _finish(Success(outputs=outputs, evidence_path=evidence.path_str(), steps_executed=steps_executed), ctx, steps_executed)


def _finish(result: ReplayOutcome, ctx: _Ctx, steps_executed: int) -> ReplayOutcome:
    final: ReplayOutcome
    if ctx.recoveries and isinstance(result, (Success, BusinessOutcome)):
        final = Recovered(recoveries=ctx.recoveries, then=result)
    else:
        final = result
    ctx.evidence.log({"event": "finish", "type": final.type, "steps_executed": steps_executed})
    ctx.evidence.save_json(dump(final), "result")
    return final


def _run_step(cap: Capability, step: Step, inputs: dict, ctx: _Ctx, run_id: str) -> BusinessOutcome | HardFailure | None:
    surface = ctx.surface

    if not ctx.policy.check_action(step.action.value):
        raise SafetyBlocked(step, f"action {step.action.value!r} is not in the allowlist")

    if step.action == ActionType.navigate:
        target_url = _value_of(step.value, inputs)
        if not ctx.policy.check_domain(target_url or ""):
            raise SafetyBlocked(step, f"domain of {target_url!r} is not in the allowlist")
        if not ctx.policy.check_route(cap.target.app_id, target_url or ""):
            raise SafetyBlocked(step, f"route of {target_url!r} is not in the allowlist for {cap.target.app_id}")

    try:
        current_url = surface.current_url()
    except Exception:
        current_url = None
    live_risk = classify_step(step.action, _target_text(step), current_url, ctx.policy)
    risk = RiskLevel.risky if (step.risk == RiskLevel.risky or live_risk == RiskLevel.risky) else RiskLevel.safe
    # Two independent ways a risky step is allowed to proceed unattended:
    #   1. The capability's own design has been reviewed and approved
    #      (`approval_state`), AND the caller explicitly opts in
    #      (`confirm_risky`) -- the "trusted automated caller" path, e.g. an
    #      AI agent invoking a pre-approved capability in production.
    #   2. THIS specific step, in THIS specific run, was just confirmed by a
    #      live human during an interactive handoff (`ctx.confirmed_step_ids`)
    #      -- see cli.py's resume loop. This does NOT touch the capability's
    #      static approval_state; it's a one-time, one-step, one-run
    #      confirmation, not a blanket "this capability is now safe forever."
    if risk == RiskLevel.risky and ctx.policy.require_confirmation_for_risky:
        pre_approved = cap.approval_state.value == "approved" and ctx.confirm_risky
        interactively_confirmed = step.id in ctx.confirmed_step_ids
        if not (pre_approved or interactively_confirmed):
            ctx.evidence.log({"event": "needs_confirmation", "step_id": step.id})
            raise NeedsConfirmation(step, cap.name, run_id, ctx.evidence.path_str())

    ctx.evidence.log(
        {"event": "step_start", "step_id": step.id, "action": step.action.value, "description": step.description, "risk": risk.value}
    )

    failure = _perform_action(step, inputs, ctx)
    if failure is not None:
        return failure

    if step.wait_for:
        met = detectors.wait_until(surface, step.wait_for)
        ctx.evidence.log({"event": "wait_for", "step_id": step.id, "met": met})

    return _detect_after_step(cap, step, inputs, ctx)


def _perform_action(step: Step, inputs: dict, ctx: _Ctx) -> HardFailure | None:
    surface = ctx.surface
    if step.action == ActionType.navigate:
        surface.navigate(_value_of(step.value, inputs) or "")
        return None
    if step.action == ActionType.read:
        ctx.captured[step.id] = surface.read_text()
        return None
    if step.action == ActionType.press:
        surface.press(step.key or "Enter")
        return None
    if step.action == ActionType.assert_:
        return None  # the assertion IS step.wait_for, checked by the caller
    if step.action in (ActionType.click, ActionType.type, ActionType.select):
        if step.target is None:
            return HardFailure(
                reason=FailureReason.locator_unresolved,
                step_id=step.id,
                expected="a target locator chain",
                observed="step.target is None",
                screenshot_path=ctx.evidence.save_screenshot(surface.screenshot(), f"{step.id}_no_target"),
                evidence_path=ctx.evidence.path_str(),
            )
        pos, winning_kind = locator.resolve(surface, step.target)
        if pos is None:
            kinds = [s.kind.value for s in step.target.strategies]
            return HardFailure(
                reason=FailureReason.locator_unresolved,
                step_id=step.id,
                expected=f"target resolvable via one of {kinds}",
                observed="no strategy in the locator chain resolved against the live screen",
                screenshot_path=ctx.evidence.save_screenshot(surface.screenshot(), f"{step.id}_unresolved"),
                dom_snapshot_path=ctx.evidence.save_dom_snapshot(surface.dom_snapshot(), f"{step.id}_unresolved"),
                evidence_path=ctx.evidence.path_str(),
            )
        ctx.evidence.log({"event": "locator_resolved", "step_id": step.id, "strategy": winning_kind.value})
        surface.click(*pos)
        if step.action == ActionType.type:
            surface.type_text(_value_of(step.value, inputs) or "")
        elif step.action == ActionType.select:
            # Native <select> elements support keyboard type-ahead once focused
            # (typing jumps to the first matching option) -- this lets a
            # coordinate/keyboard-only Surface (see perception/surface.py's
            # docstring on why it's shaped that way) handle dropdowns without
            # a separate "select_option" primitive that a desktop surface
            # couldn't satisfy the same way. See REPORT.md Section 4.
            surface.type_text(_value_of(step.value, inputs) or "")
        return None
    if step.action == ActionType.wait:
        return None
    return None


def _detect_after_step(cap: Capability, step: Step, inputs: dict, ctx: _Ctx) -> BusinessOutcome | HardFailure | None:
    surface = ctx.surface
    outcome_rule = detectors.check_business_outcomes(surface, cap.business_outcomes)
    if outcome_rule:
        ctx.evidence.save_screenshot(surface.screenshot(), f"{step.id}_outcome")
        ctx.evidence.log({"event": "business_outcome", "step_id": step.id, "code": outcome_rule.code.value})
        return BusinessOutcome(
            code=outcome_rule.code, message=outcome_rule.message, step_id=step.id, evidence_path=ctx.evidence.path_str()
        )

    recovery_rule = detectors.check_recoverable_conditions(surface, cap.recoverable_conditions)
    if recovery_rule:
        return _attempt_recovery(cap, step, inputs, ctx, recovery_rule)

    return None


def _attempt_recovery(cap: Capability, step: Step, inputs: dict, ctx: _Ctx, rule: RecoveryRule) -> BusinessOutcome | HardFailure | None:
    surface = ctx.surface
    for attempt in range(1, rule.max_attempts + 1):
        detected_text = surface.read_text()[:150]
        ctx.evidence.log({"event": "recovery_attempt", "step_id": step.id, "action": rule.action.value, "attempt": attempt})

        if rule.action == RecoveryAction.dismiss_interstitial:
            pos = surface.find_by_text("OK")
            if pos:
                surface.click(*pos)
        elif rule.action == RecoveryAction.retry_load:
            _replay_action_only(step, inputs, ctx)
        elif rule.action == RecoveryAction.relogin:
            _relogin(cap, ctx)
            _replay_action_only(step, inputs, ctx)
        elif rule.action == RecoveryAction.dismiss_dialog:
            # BrowserSurface accepts native dialogs at construction time (see
            # its docstring) -- by the time we'd detect one here it is
            # already gone. Kept as a distinct action for a stricter future
            # design; see REPORT.md's Cuts section.
            pass

        if step.wait_for:
            detectors.wait_until(surface, step.wait_for)

        ctx.recoveries.append(
            RecoveryLogEntry(step_id=step.id, action=rule.action, attempt=attempt, detected_text=detected_text)
        )

        if detectors.check_recoverable_conditions(surface, [rule]) is None:
            outcome_rule = detectors.check_business_outcomes(surface, cap.business_outcomes)
            if outcome_rule:
                ctx.evidence.save_screenshot(surface.screenshot(), f"{step.id}_outcome")
                ctx.evidence.log({"event": "business_outcome", "step_id": step.id, "code": outcome_rule.code.value})
                return BusinessOutcome(
                    code=outcome_rule.code, message=outcome_rule.message, step_id=step.id, evidence_path=ctx.evidence.path_str()
                )
            return None

    return HardFailure(
        reason=FailureReason.app_error,
        step_id=step.id,
        expected=f"recoverable condition {rule.detect.value!r} to clear within {rule.max_attempts} attempt(s)",
        observed=surface.read_text()[:300],
        screenshot_path=ctx.evidence.save_screenshot(surface.screenshot(), f"{step.id}_recovery_failed"),
        dom_snapshot_path=ctx.evidence.save_dom_snapshot(surface.dom_snapshot(), f"{step.id}_recovery_failed"),
        evidence_path=ctx.evidence.path_str(),
    )


def _replay_action_only(step: Step, inputs: dict, ctx: _Ctx) -> None:
    """Re-runs just a step's action (no safety/outcome checks -- those
    already passed the first time) as part of a bounded recovery attempt."""
    surface = ctx.surface
    if step.action == ActionType.navigate:
        surface.navigate(_value_of(step.value, inputs) or "")
        return
    if step.action in (ActionType.click, ActionType.type, ActionType.select) and step.target:
        pos, _ = locator.resolve(surface, step.target)
        if pos:
            surface.click(*pos)
            if step.action in (ActionType.type, ActionType.select):
                surface.type_text(_value_of(step.value, inputs) or "")


def _relogin(cap: Capability, ctx: _Ctx) -> None:
    """RecoveryAction.relogin: re-establish a LegacyCore session using the
    runtime's own service-account credentials (config.py) -- deliberately
    NOT a capability input, so it is never serialized into an artifact. See
    REPORT.md Section 6."""
    surface = ctx.surface
    surface.navigate(cap.target.entry_url_pattern)
    user_pos = surface.find_by_dom_path("input[name=txtUser]")
    if user_pos:
        surface.click(*user_pos)
        surface.type_text(LEGACYCORE_TELLER_USERNAME)
    pass_pos = surface.find_by_dom_path("input[name=txtPass]")
    if pass_pos:
        surface.click(*pass_pos)
        surface.type_text(LEGACYCORE_TELLER_PASSWORD)
    btn = surface.find_by_text("Log On")
    if btn:
        surface.click(*btn)
    detectors.wait_until(surface, Condition(kind=ConditionKind.url_matches, value="/main.asp", timeout_ms=6000))
    ctx.evidence.log({"event": "relogin"})


_NUMERIC_RE = re.compile(r"-?\d+(\.\d+)?")


def _coerce(raw: str, type_: str) -> str | int | float | bool:
    if type_ == "int":
        m = _NUMERIC_RE.search(raw)
        return int(float(m.group())) if m else 0
    if type_ == "float":
        m = _NUMERIC_RE.search(raw)
        return float(m.group()) if m else 0.0
    if type_ == "bool":
        return raw.strip().lower() in {"yes", "true", "1"}
    return raw.strip()


def _extract_outputs(cap: Capability, ctx: _Ctx) -> dict:
    outputs: dict[str, str | int | float | bool] = {}
    for name, spec in cap.outputs.items():
        text = ctx.captured.get(spec.source_step_id, "")
        if spec.pattern:
            match = re.search(spec.pattern, text)
            raw = match.group(1) if match else ""
        else:
            raw = text
        outputs[name] = _coerce(raw, spec.type)
    return outputs
