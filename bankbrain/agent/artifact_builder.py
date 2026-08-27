"""Converts a discovery trajectory (agent/discovery.py's raw tool-call log)
into a reviewable, replayable `Capability` -- brief 3.2: "Record the
successful run as a structured, reusable artifact ... that is decoupled from
the raw model transcript."

The key transformation, beyond just mapping tool calls to Steps, is
compression: the discovery loop's tool vocabulary has separate `click` and
`type` actions (the model clicks a field, then separately calls `type`),
because that mirrors how a vision-only agent actually perceives and acts.
The Capability schema's `ActionType.type`, by contrast, is one Step that
clicks its own target and then types (see replay/executor.py::_perform_action)
-- this is what makes each Step in a stored capability legible as a single,
reviewable unit of action rather than a raw input-device trace. So a
(click X, type Y) pair in the trajectory becomes exactly one `type` Step
here, carrying X's locator chain as its target.

Robustness reasoning per step (brief 3.2's "how each target element/control
is identified, with your reasoning about robustness"): every click/type
Step gets up to three fallback strategies, most-robust first --
`text_anchor` (the model's own label, survives markup/CSS churn and, per
REPORT.md Section 4, tenant relabeling that keeps the same underlying text),
then `dom_path` (best-effort, from browser_surface.py's describe_point --
survives visual redesign that keeps the same field name), then
`visual_anchor` (the raw recorded coordinates -- last resort, brittle to any
layout change, but free to record and sometimes all that's available).
"""

from __future__ import annotations

from bankbrain.agent.discovery import DiscoveryResult, TrajectoryStep
from bankbrain.capability.schema import (
    ActionType,
    ApprovalState,
    Capability,
    Condition,
    InputSpec,
    LocatorChain,
    LocatorKind,
    LocatorStrategy,
    OutcomeRule,
    ParamRef,
    RecoveryRule,
    RiskLevel,
    Step,
    Target,
)
from bankbrain.safety.policy import AllowlistPolicy
from bankbrain.safety.risk import classify_step

_RUNTIME_INJECTED_PARAMS = {"username", "password"}


def _param_or_literal(text: str, param_values: dict[str, str]) -> str | ParamRef:
    if text in param_values:
        return ParamRef(param=param_values[text])
    return text


def _click_target(t: TrajectoryStep) -> LocatorChain:
    label = t.tool_input.get("label") or ""
    strategies: list[LocatorStrategy] = []
    if label:
        strategies.append(LocatorStrategy(kind=LocatorKind.text_anchor, text=label))
    if t.dom_hint and t.dom_hint.get("dom_path"):
        strategies.append(LocatorStrategy(kind=LocatorKind.dom_path, dom_path=t.dom_hint["dom_path"]))
    strategies.append(
        LocatorStrategy(kind=LocatorKind.visual_anchor, x=t.tool_input.get("x"), y=t.tool_input.get("y"), radius_px=12)
    )
    return LocatorChain(strategies=strategies)


def build_capability(
    result: DiscoveryResult,
    name: str,
    checkpoint: Condition,
    description: str | None = None,
    business_outcomes: list[OutcomeRule] | None = None,
    recoverable_conditions: list[RecoveryRule] | None = None,
    pii_params: set[str] | None = None,
    policy: AllowlistPolicy | None = None,
) -> Capability:
    if result.status != "done":
        raise ValueError(f"cannot build a capability from a discovery run that did not finish 'done' (status={result.status!r})")

    policy = policy or AllowlistPolicy.load()
    pii_params = pii_params or set()
    param_values = {v: k for k, v in result.params.items()}  # literal value -> param name

    trajectory = [t for t in result.trajectory if t.tool not in ("done", "stuck")]
    steps: list[Step] = []
    read_step_by_label: dict[str, str] = {}
    step_risks: list[RiskLevel] = []

    i = 0
    counter = 0
    while i < len(trajectory):
        t = trajectory[i]
        counter += 1
        sid = f"step{counter}_{t.tool}"

        if t.tool == "navigate":
            url = t.tool_input.get("url", "")
            steps.append(Step(id=sid, action=ActionType.navigate, description=f"Navigate to {url}", value=url))
            i += 1
            continue

        if t.tool == "click" and i + 1 < len(trajectory) and trajectory[i + 1].tool == "type":
            type_t = trajectory[i + 1]
            target = _click_target(t)
            label = t.tool_input.get("label") or "field"
            value = _param_or_literal(type_t.tool_input.get("text", ""), param_values)
            risk = classify_step(ActionType.type, label, t.url_before, policy)
            step_risks.append(risk)
            steps.append(
                Step(id=sid, action=ActionType.type, description=f"Enter a value into {label!r}", target=target, value=value, risk=risk)
            )
            i += 2
            continue

        if t.tool == "click":
            label = t.tool_input.get("label") or "element"
            risk = classify_step(ActionType.click, label, t.url_before, policy)
            step_risks.append(risk)
            wait_for = None
            if t.url_after and t.url_after != t.url_before:
                wait_for = Condition(kind="url_matches", value=_path_of(t.url_after), timeout_ms=6000)
            steps.append(
                Step(id=sid, action=ActionType.click, description=f"Click {label!r}", target=_click_target(t), risk=risk, wait_for=wait_for)
            )
            i += 1
            continue

        if t.tool == "type":
            value = _param_or_literal(t.tool_input.get("text", ""), param_values)
            steps.append(Step(id=sid, action=ActionType.type, description="Enter a value", value=value))
            i += 1
            continue

        if t.tool == "press":
            steps.append(Step(id=sid, action=ActionType.press, description=f"Press {t.tool_input.get('key')}", key=t.tool_input.get("key")))
            i += 1
            continue

        if t.tool == "read":
            label = t.tool_input.get("label") or ""
            steps.append(Step(id=sid, action=ActionType.read, description=f"Read {label or 'the screen'}"))
            if label:
                read_step_by_label[label] = sid
            i += 1
            continue

        i += 1  # unknown tool; skip rather than fail the whole build

    inputs: dict[str, InputSpec] = {}
    for param_name, example_value in result.params.items():
        # Credential-shaped params (see executor.py's _RUNTIME_DEFAULTS) are
        # never shown as a literal example, independent of the caller's
        # pii_params -- a demo password is still not something to print into
        # a reviewable artifact just because it isn't "customer PII."
        hide_value = param_name in pii_params or param_name in _RUNTIME_INJECTED_PARAMS
        if param_name in _RUNTIME_INJECTED_PARAMS:
            description = "Teller login credential; defaults to the configured service account at runtime if omitted."
        else:
            description = f"Provided at discovery time as an example value: {example_value if not hide_value else '<redacted>'}"
        inputs[param_name] = InputSpec(
            required=param_name not in _RUNTIME_INJECTED_PARAMS,
            pii=param_name in pii_params,
            description=description,
            example=example_value if not hide_value else None,
        )

    outputs = {}
    if result.output_label and result.output_label in read_step_by_label:
        outputs[result.output_label] = {
            "description": f"Value captured via the read labeled {result.output_label!r}.",
            "source_step_id": read_step_by_label[result.output_label],
        }

    from bankbrain.capability.schema import OutputSpec  # local import to keep top-level imports tidy

    outputs = {k: OutputSpec(**v) for k, v in outputs.items()}

    cap = Capability(
        name=name,
        version="1.0.0",
        description=description or (result.summary or f"Discovered capability for goal: {result.goal}"),
        created_from_run_id=result.run_id,
        target=Target(app_id=result.app_id, tenant_id=result.tenant_id, entry_url_pattern=result.target_url),
        inputs=inputs,
        outputs=outputs,
        steps=steps,
        checkpoint=checkpoint,
        business_outcomes=business_outcomes or [],
        recoverable_conditions=recoverable_conditions or [],
        risk_level=RiskLevel.risky if RiskLevel.risky in step_risks else RiskLevel.safe,
        approval_state=ApprovalState.draft,
    )
    return cap


def _path_of(url: str) -> str:
    from urllib.parse import urlparse

    return urlparse(url).path
