"""The control-transfer state machine (brief 3.6): who is driving the live
session, and what transitions are legal between automation and a human.

    AUTOMATION -> PAUSED_FOR_HUMAN -> HUMAN_IN_CONTROL -> RESUMING -> AUTOMATION
         |                |                                              |
         +----------------+---------------------------> ABORTED <--------+
         |
         +---------------------------------------------> COMPLETED

PAUSED_FOR_HUMAN is a *request* -- an intervention has been raised but no one
has taken it yet. HUMAN_IN_CONTROL means an operator has claimed the run and
is actively issuing actions against the live Surface. RESUMING is the brief
transitional state where the operator has said "hand back" but the system
hasn't yet re-verified it's safe to resume automated stepping (see
handoff/store.py::resume). Every transition is explicit and checked here --
nothing upstream is allowed to just set a run's state directly.
"""

from __future__ import annotations

from enum import Enum


class RunState(str, Enum):
    AUTOMATION = "automation"
    PAUSED_FOR_HUMAN = "paused_for_human"
    HUMAN_IN_CONTROL = "human_in_control"
    RESUMING = "resuming"
    COMPLETED = "completed"
    ABORTED = "aborted"


_TRANSITIONS: dict[RunState, set[RunState]] = {
    RunState.AUTOMATION: {RunState.PAUSED_FOR_HUMAN, RunState.COMPLETED, RunState.ABORTED},
    RunState.PAUSED_FOR_HUMAN: {RunState.HUMAN_IN_CONTROL, RunState.ABORTED},
    RunState.HUMAN_IN_CONTROL: {RunState.RESUMING, RunState.ABORTED},
    RunState.RESUMING: {RunState.AUTOMATION, RunState.COMPLETED, RunState.ABORTED},
    RunState.COMPLETED: set(),
    RunState.ABORTED: set(),
}


class InvalidTransition(Exception):
    pass


def transition(current: RunState, target: RunState) -> RunState:
    if target not in _TRANSITIONS.get(current, set()):
        raise InvalidTransition(f"{current.value} -> {target.value} is not a legal transition")
    return target
