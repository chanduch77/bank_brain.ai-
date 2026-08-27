"""`bankbrain catalog lint <name>` -- static checks that an artifact is actually
reviewable, per the brief: "both a human reviewer and a calling agent should be
able to understand what the capability does, what it needs, and what it
returns." Schema-level validation (schema.py) already guarantees structural
correctness; this is a second pass for *quality*, and it's what CI would run
before flipping approval_state draft -> approved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import Capability, ParamRef

_RAW_ID_RE = re.compile(r"\b\d{6,}\b")


@dataclass
class LintIssue:
    severity: str  # "error" | "warning"
    message: str


def lint(cap: Capability) -> list[LintIssue]:
    issues: list[LintIssue] = []

    if not cap.description or len(cap.description) < 10:
        issues.append(LintIssue("error", "capability description is missing or too short"))

    for step in cap.steps:
        if not step.description or len(step.description) < 4:
            issues.append(LintIssue("error", f"step {step.id!r} has no human-readable description"))
        if isinstance(step.value, str) and _RAW_ID_RE.search(step.value):
            issues.append(
                LintIssue(
                    "error",
                    f"step {step.id!r} has a literal that looks like a raw ID/PII; "
                    "should be a {param: ...} reference",
                )
            )
        if step.action.value in {"click"} and step.target is None:
            issues.append(LintIssue("error", f"step {step.id!r} is a click with no target"))
        if step.risk.value == "risky" and step.wait_for is None and step.action.value != "assert":
            issues.append(
                LintIssue("warning", f"risky step {step.id!r} has no wait_for postcondition")
            )

    declared_params = set(cap.inputs)
    used_params = {
        step.value.param for step in cap.steps if isinstance(step.value, ParamRef)
    }
    for unused in declared_params - used_params:
        issues.append(LintIssue("warning", f"declared input {unused!r} is never referenced by a step"))

    if not cap.business_outcomes:
        issues.append(
            LintIssue("warning", "no business_outcomes declared -- runtime 'no such record' etc. "
                                  "will surface as a HardFailure instead of a typed outcome")
        )

    if cap.approval_state.value == "approved" and any(i.severity == "error" for i in issues):
        issues.append(LintIssue("error", "capability is approved but fails lint -- re-review"))

    return issues


def is_clean(cap: Capability) -> bool:
    return not any(i.severity == "error" for i in lint(cap))
