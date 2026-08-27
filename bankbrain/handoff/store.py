"""The intervention queue + the live-session registry.

Two different persistence needs live in this one module, deliberately kept
distinct:

1. `InterventionRequest` records -- what a human needs to know to act
   (which run, which capability/goal, the current step, a screenshot, why it
   stopped, suggested next actions). These are plain JSON on disk under
   /data/state/handoff/{run_id}.json, so the Console's Operator Queue page
   can list them by just reading a directory, and they survive a Console
   restart.
2. The live `Surface` handle itself. A real browser session (a Playwright
   `Page`, ultimately a live CDP connection to a Chromium process) cannot be
   serialized to disk or handed across a process boundary -- so it lives in
   a module-level, in-process dict. This is the honest boundary of "thin but
   real" here: within one running process (the Console, or a single
   `bankbrain run` invocation), the handoff is completely real -- the
   operator's actions land on the exact same page the automation was
   driving. Across processes (a second Console replica, a separate worker),
   this queue entry alone isn't enough to claim the session; a production
   version would launch the browser with a remote-debugging endpoint (or use
   a hosted browser farm) and store *that URL* here instead of a Python
   object, so any process could attach. See REPORT.md Section 5.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel

from bankbrain.config import DATA_STATE_DIR
from bankbrain.handoff.state_machine import InvalidTransition, RunState, transition
from bankbrain.perception.surface import Surface


class InterventionRequest(BaseModel):
    run_id: str
    capability: str
    goal: str | None = None
    step_id: str | None = None
    why_stopped: str
    screenshot_path: str
    suggested_actions: list[str] = []
    state: RunState = RunState.PAUSED_FOR_HUMAN
    controller: str = "system"
    created_at: float = 0.0
    updated_at: float = 0.0
    result_summary: str | None = None


class NoSuchIntervention(Exception):
    pass


class HandoffStore:
    # In-process only -- see module docstring.
    _live_surfaces: ClassVar[dict[str, Surface]] = {}
    _resume_meta: ClassVar[dict[str, dict]] = {}

    def __init__(self, base_dir: str | Path = DATA_STATE_DIR):
        self.dir = Path(base_dir) / "handoff"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str) -> Path:
        return self.dir / f"{run_id}.json"

    def open(self, req: InterventionRequest, surface: Surface | None = None, resume_meta: dict | None = None) -> None:
        """`surface=None` is a real, supported case, not a placeholder: a
        chat-originated pause (console/chat.py) never has a live browser to
        hand across the HTTP request boundary in the first place (Playwright
        sync sessions are thread-affine -- see chat.py's own docstring), so
        it registers the queue entry with no surface at all and relies on
        `resume_meta` alone to know how to re-run the action once approved
        (console/app.py's queue_approve route). A live-surface entry (the
        CLI's terminal handoff) still works exactly as before."""
        now = time.time()
        req.created_at = req.created_at or now
        req.updated_at = now
        self._path(req.run_id).write_text(req.model_dump_json(indent=2))
        HandoffStore._live_surfaces[req.run_id] = surface
        HandoffStore._resume_meta[req.run_id] = resume_meta or {}

    def set_result(self, run_id: str, summary: str) -> InterventionRequest:
        req = self.get(run_id)
        req.result_summary = summary
        req.updated_at = time.time()
        self._path(run_id).write_text(req.model_dump_json(indent=2))
        return req

    def get(self, run_id: str) -> InterventionRequest:
        path = self._path(run_id)
        if not path.exists():
            raise NoSuchIntervention(run_id)
        return InterventionRequest.model_validate_json(path.read_text())

    def list_open(self) -> list[InterventionRequest]:
        out = []
        for p in sorted(self.dir.glob("*.json")):
            req = InterventionRequest.model_validate_json(p.read_text())
            if req.state not in (RunState.COMPLETED, RunState.ABORTED):
                out.append(req)
        return out

    def set_state(self, run_id: str, target: RunState, controller: str | None = None) -> InterventionRequest:
        req = self.get(run_id)
        try:
            req.state = transition(req.state, target)
        except InvalidTransition:
            raise
        if controller is not None:
            req.controller = controller
        req.updated_at = time.time()
        self._path(run_id).write_text(req.model_dump_json(indent=2))
        return req

    def take_control(self, run_id: str, operator_id: str) -> InterventionRequest:
        return self.set_state(run_id, RunState.HUMAN_IN_CONTROL, controller=f"human:{operator_id}")

    def hand_back(self, run_id: str) -> InterventionRequest:
        return self.set_state(run_id, RunState.RESUMING, controller="system")

    def close(self, run_id: str, final: RunState) -> None:
        self.set_state(run_id, final, controller="system")
        HandoffStore._live_surfaces.pop(run_id, None)
        HandoffStore._resume_meta.pop(run_id, None)

    def live_surface(self, run_id: str) -> Surface | None:
        return HandoffStore._live_surfaces.get(run_id)

    def resume_meta(self, run_id: str) -> dict:
        return HandoffStore._resume_meta.get(run_id, {})

    def human_actions_path(self, run_id: str) -> Path:
        req = self.get(run_id)
        evidence_dir = Path(self.resume_meta(run_id).get("evidence_path", f"evidence/handoff/{run_id}"))
        evidence_dir.mkdir(parents=True, exist_ok=True)
        return evidence_dir / "human_actions.jsonl"

    def log_human_action(self, run_id: str, action: dict) -> None:
        path = self.human_actions_path(run_id)
        with open(path, "a") as f:
            f.write(json.dumps({**action, "ts": time.time()}) + "\n")
