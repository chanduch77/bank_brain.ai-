"""The capability artifact schema.

This is the load-bearing data model of the whole system. A `Capability` is what a
discovery run produces and what deterministic replay consumes. It is deliberately
NOT a raw action trace — it is a typed contract an AI agent (or a human reviewer)
can read and call without knowing anything about how the flow was discovered.

Design goals, in priority order:

1. Reviewable by a human. Every step carries a plain-English `description`. A
   reviewer should be able to read `steps` top to bottom and know what the
   capability does without opening a screenshot.
2. Callable by an agent without reasoning about the UI. `inputs`/`outputs` give a
   typed function signature; `checkpoint` gives the agent a way to trust the
   result even without inspecting the screen itself.
3. Robust to the surface, not brittle to one selector. Every step's `target` is a
   `LocatorChain` -- a ranked list of independent strategies, tried in order, with
   the winning strategy recorded at replay time. This is what lets an artifact
   survive small UI drift and (per the multi-tenant story in REPORT.md) degrade
   gracefully across tenants running the same underlying app differently themed.
4. Safe by construction. `risk_level` and per-step `risk` are first-class, not an
   afterthought bolted onto the executor -- the safety layer reads *this* field.
5. Portable across surfaces. Nothing here is Playwright-specific. `LocatorChain`
   strategies are named concepts (text_anchor, visual_anchor, aria, dom_path) that
   a desktop `Surface` implementation could satisfy with UIA/accessibility APIs
   instead of a DOM. See perception/surface.py for the seam this schema assumes.

Everything here is stdlib Pydantic v2 -- no ORM, no custom (de)serialization code.
Storage (capability/store.py) just calls `.model_dump_json()` / `model_validate_json`.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SemVer = Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]

_PARAM_RE = re.compile(r"^[a-z][a-z0-9_]*$")


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


class RiskLevel(str, Enum):
    """Coarse risk classification. See safety/risk.py for how it's assigned.

    safe   -- read-only or trivially reversible (navigate, read, search).
    risky  -- mutates state and is hard/impossible to undo (submit, close,
              flag-dormant). Replay pauses these for operator confirmation
              unless the capability is `approved` and the caller explicitly
              opts in (`--confirm-risky`). See safety/risk.py + REPORT.md #6.
    """

    safe = "safe"
    risky = "risky"


class ApprovalState(str, Enum):
    """Confidence/approval gate (stretch goal: gate unattended replay).

    draft    -- freshly discovered, unattended replay of risky steps is blocked.
    approved -- a human has reviewed the artifact (`capability lint` + manual
                read) and unattended risky replay is permitted.
    """

    draft = "draft"
    approved = "approved"


class ActionType(str, Enum):
    navigate = "navigate"
    click = "click"
    type = "type"
    select = "select"
    press = "press"
    read = "read"
    wait = "wait"
    assert_ = "assert"


class LocatorKind(str, Enum):
    """Independent strategies for resolving a Step's target on a live Surface.

    Ordered roughly by robustness for a *legacy, non-semantic* surface -- text
    anchors and visual position survive relabeling and CSS churn better than a
    literal DOM path, but DOM path is kept as a last-resort fallback because it's
    free to record and sometimes it's all that's available (e.g. an
    <input type="image"> with no surrounding text). aria is included because a
    modern web app *will* have it even though our reference target (LegacyCore)
    mostly won't -- the schema has to serve both ends of the heterogeneity
    spectrum described in the brief, not just the hostile one.
    """

    text_anchor = "text_anchor"      # nearest visible text label/value, resolved via read_text
    visual_anchor = "visual_anchor"  # recorded (x, y) plus a small template region for re-matching
    aria = "aria"                    # accessibility role/name -- accessibility_tree()
    dom_path = "dom_path"            # CSS/XPath -- last resort, most brittle


class ConditionKind(str, Enum):
    url_matches = "url_matches"
    text_visible = "text_visible"
    text_absent = "text_absent"
    element_visible = "element_visible"


class OutcomeCode(str, Enum):
    """The fixed vocabulary of expected business outcomes (REPORT.md #3).

    This is deliberately a closed set, not a free-text string: the whole point of
    distinguishing business outcomes from failures is that a *caller* (an AI
    agent) can branch on `code` without parsing prose. New outcomes should be
    added here, not invented ad hoc in a detector.
    """

    not_found = "not_found"
    ineligible = "ineligible"
    inactive = "inactive"
    permission_denied = "permission_denied"
    zero_balance = "zero_balance"
    locked = "locked"                # record locked by another teller
    validation_error = "validation_error"


class RecoveryAction(str, Enum):
    dismiss_interstitial = "dismiss_interstitial"
    retry_load = "retry_load"
    relogin = "relogin"
    dismiss_dialog = "dismiss_dialog"


# --------------------------------------------------------------------------- #
# Locators & conditions
# --------------------------------------------------------------------------- #


class LocatorStrategy(BaseModel):
    """One way to find an element. `kind` picks the strategy; the rest of the
    fields are strategy-specific and optional so one model can serialize all
    four kinds without a tagged union headache in JSON."""

    model_config = ConfigDict(extra="forbid")

    kind: LocatorKind
    # text_anchor: text visible on/near the target (label, button text, cell value)
    text: str | None = None
    # visual_anchor: last-known coordinates, recorded at discovery time, plus a
    # tolerance radius used only as a last-resort fallback when nothing else in
    # the chain resolves cleanly.
    x: float | None = None
    y: float | None = None
    radius_px: int | None = None
    # aria: role/name pair
    role: str | None = None
    name: str | None = None
    # dom_path: CSS selector or XPath -- recorded from the DOM at discovery time
    dom_path: str | None = None
    # frame: for frameset-based legacy apps, which frame this lives in
    frame: str | None = None


class LocatorChain(BaseModel):
    """Ranked, ordered fallbacks. Replay tries `strategies[0]`, then `[1]`, etc.,
    and records which one actually resolved (`replay/locator.py::resolve`) so a
    run's evidence tells you not just that a step worked but *how fragile* it
    was -- if step 4 has been falling back to `dom_path` for the last ten
    replays, that's a signal the artifact needs re-discovery before it breaks.
    """

    model_config = ConfigDict(extra="forbid")

    strategies: list[LocatorStrategy] = Field(min_length=1)


class Condition(BaseModel):
    """A predicate evaluated against the live Surface. Used for `wait_for` (a
    per-step precondition/postcondition) and `checkpoint` (the capability's
    overall success assertion). Kept as a tiny closed DSL -- four kinds -- rather
    than an arbitrary expression language, because every condition here has to
    be evaluatable by a dumb detector loop with no LLM in it (see
    replay/detectors.py).
    """

    model_config = ConfigDict(extra="forbid")

    kind: ConditionKind
    value: str  # a URL substring/regex, or the text to look/wait for
    frame: str | None = None
    timeout_ms: int = 8000


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #


class ParamRef(BaseModel):
    """A step's `value` is either a literal or a reference to a declared input
    parameter. Using a typed wrapper (instead of e.g. a `${customer_id}` string
    template) means `capability lint` can statically verify every referenced
    param is declared, and the executor never has to parse strings to find
    interpolations."""

    model_config = ConfigDict(extra="forbid")

    param: str


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    action: ActionType
    description: str = Field(min_length=1, description="Plain-English, for human review.")
    target: LocatorChain | None = None  # None for e.g. `wait` on a global condition
    value: str | ParamRef | None = None
    key: str | None = None  # for action=press
    wait_for: Condition | None = None
    risk: RiskLevel = RiskLevel.safe
    optional: bool = False  # if True, a HardFailure on this step degrades to a warning

    @field_validator("description")
    @classmethod
    def _no_pii_looking_literals(cls, v: str) -> str:
        # Cheap guard, not a substitute for the redaction layer: catches the
        # most common accidental leak (someone typed a customer's surname into
        # a free-text description during discovery).
        if re.search(r"\b\d{7,}\b", v):
            raise ValueError("description must not embed raw numeric IDs; use a param reference")
        return v


# --------------------------------------------------------------------------- #
# Inputs / outputs
# --------------------------------------------------------------------------- #


class InputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["string", "int", "float", "bool", "date"] = "string"
    required: bool = True
    description: str = ""
    pii: bool = False
    example: str | None = None


class OutputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["string", "int", "float", "bool", "date"] = "string"
    description: str = ""
    # Which step's `read` produced this value, and where in that step's captured
    # text to find it (a regex group name or index). Kept simple on purpose --
    # this is an extraction hint for the executor, not a query language.
    source_step_id: str
    pattern: str | None = None  # regex with a single capture group; None = whole text


# --------------------------------------------------------------------------- #
# Outcomes / recovery / target
# --------------------------------------------------------------------------- #


class OutcomeRule(BaseModel):
    """Maps a detectable screen condition to a closed-vocabulary business
    outcome. Evaluated *before* the next step executes (replay/detectors.py) --
    an outcome always wins over a HardFailure, because "no such customer" must
    never look like a crash to the caller."""

    model_config = ConfigDict(extra="forbid")

    detect: Condition
    code: OutcomeCode
    message: str


class RecoveryRule(BaseModel):
    """Maps a detectable transient condition to a bounded, deterministic
    recovery action -- never an LLM call. Evaluated after outcome rules and
    before the step's own action, so e.g. a maintenance interstitial gets
    dismissed before we even try to click the button that's hidden behind it."""

    model_config = ConfigDict(extra="forbid")

    detect: Condition
    action: RecoveryAction
    max_attempts: int = 2


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: str
    tenant_id: str = "bank-a"
    entry_url_pattern: str  # e.g. "http://localhost:8000/login.asp" -- may contain {tenant_id}


class Capability(BaseModel):
    """The complete, storable artifact. See capability/store.py for versioned
    JSON persistence under /capabilities/{name}/{version}.json, and
    capability/lint.py for the reviewability checks the brief asks for
    ("both a human reviewer and a calling agent should be able to understand
    what the capability does").
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    version: SemVer
    description: str = Field(min_length=1)
    created_from_run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    target: Target
    inputs: dict[str, InputSpec] = Field(default_factory=dict)
    outputs: dict[str, OutputSpec] = Field(default_factory=dict)
    steps: list[Step] = Field(min_length=1)
    checkpoint: Condition
    business_outcomes: list[OutcomeRule] = Field(default_factory=list)
    recoverable_conditions: list[RecoveryRule] = Field(default_factory=list)

    risk_level: RiskLevel = RiskLevel.safe
    approval_state: ApprovalState = ApprovalState.draft

    # Per-tenant partial overrides. Key = tenant_id, value = {step_id: partial
    # step field overrides}. This is the multi-tenant reuse mechanism from
    # REPORT.md #4: the *base* artifact is recorded once against bank-a; a
    # second tenant running the same underlying vendor app relabeled/rebranded
    # gets a small override map instead of a full re-recording. See
    # capability/store.py::resolve_for_tenant.
    tenant_overrides: dict[str, dict[str, dict[str, Any]]] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _name_not_versioned(cls, v: str) -> str:
        if any(ch.isdigit() and v.index(ch) == 0 for ch in v[:1]):
            raise ValueError("name must start with a letter")
        return v

    @model_validator(mode="after")
    def _steps_reference_declared_params(self) -> "Capability":
        declared = set(self.inputs)
        used: set[str] = set()
        step_ids = set()
        for step in self.steps:
            if step.id in step_ids:
                raise ValueError(f"duplicate step id: {step.id}")
            step_ids.add(step.id)
            if isinstance(step.value, ParamRef):
                used.add(step.value.param)
        unknown = used - declared
        if unknown:
            raise ValueError(f"steps reference undeclared inputs: {sorted(unknown)}")
        for out_name, out in self.outputs.items():
            if out.source_step_id not in step_ids:
                raise ValueError(f"output {out_name!r} references unknown step {out.source_step_id!r}")
        for override_map in self.tenant_overrides.values():
            unknown_steps = set(override_map) - step_ids
            if unknown_steps:
                raise ValueError(f"tenant override references unknown step ids: {sorted(unknown_steps)}")
        return self

    def resolve_for_tenant(self, tenant_id: str) -> "Capability":
        """Return a copy of this capability with the named tenant's step
        overrides merged in. This is the *reuse* mechanism: replay always calls
        this before executing, so a base artifact recorded once against bank-a
        can run unmodified against bank-b's relabeled UI (see
        legacycore/app.py's tenant variant + REPORT.md #4)."""
        overrides = self.tenant_overrides.get(tenant_id)
        if not overrides:
            return self
        new_steps = []
        for step in self.steps:
            patch = overrides.get(step.id)
            if not patch:
                new_steps.append(step)
                continue
            # Re-validate rather than model_copy(update=...): the patch carries
            # plain dicts (as loaded from JSON) for nested fields like `target`,
            # and model_copy does not coerce those into LocatorChain/Condition.
            merged = {**step.model_dump(mode="json"), **patch}
            new_steps.append(Step.model_validate(merged))
        return self.model_copy(update={"steps": new_steps, "tenant_overrides": {}}, deep=True)
