import time

import pytest

from bankbrain.handoff.state_machine import InvalidTransition, RunState, transition
from bankbrain.handoff.store import HandoffStore, InterventionRequest


def test_legal_transition_sequence():
    s = RunState.AUTOMATION
    s = transition(s, RunState.PAUSED_FOR_HUMAN)
    s = transition(s, RunState.HUMAN_IN_CONTROL)
    s = transition(s, RunState.RESUMING)
    s = transition(s, RunState.AUTOMATION)
    assert s == RunState.AUTOMATION


def test_illegal_transition_rejected():
    with pytest.raises(InvalidTransition):
        transition(RunState.AUTOMATION, RunState.HUMAN_IN_CONTROL)  # must pause first


def test_terminal_states_have_no_outgoing_transitions():
    with pytest.raises(InvalidTransition):
        transition(RunState.COMPLETED, RunState.AUTOMATION)
    with pytest.raises(InvalidTransition):
        transition(RunState.ABORTED, RunState.AUTOMATION)


def test_store_round_trip_and_controller_tracking(tmp_path):
    store = HandoffStore(base_dir=tmp_path)
    req = InterventionRequest(
        run_id="run_x", capability="close_customer_account", step_id="click_close",
        why_stopped="risky step needs confirmation", screenshot_path="/tmp/x.png",
        suggested_actions=["approve and rerun with --confirm-risky"],
    )
    store.open(req, surface=object())  # a live Surface stands in as a plain object for this test
    assert store.get("run_x").state == RunState.PAUSED_FOR_HUMAN
    assert store.get("run_x").controller == "system"

    store.take_control("run_x", operator_id="alice")
    got = store.get("run_x")
    assert got.state == RunState.HUMAN_IN_CONTROL
    assert got.controller == "human:alice"

    store.hand_back("run_x")
    assert store.get("run_x").state == RunState.RESUMING
    assert store.live_surface("run_x") is not None  # same object throughout -- never re-created

    store.close("run_x", RunState.COMPLETED)
    assert store.get("run_x").state == RunState.COMPLETED
    assert store.live_surface("run_x") is None  # released once the run is done


def test_list_open_excludes_terminal_runs(tmp_path):
    store = HandoffStore(base_dir=tmp_path)
    for run_id in ("run_a", "run_b"):
        store.open(
            InterventionRequest(run_id=run_id, capability="x", why_stopped="stuck", screenshot_path="/x.png"),
            surface=object(),
        )
    store.close("run_b", RunState.ABORTED)
    open_ids = {r.run_id for r in store.list_open()}
    assert open_ids == {"run_a"}


def test_human_actions_are_logged(tmp_path):
    store = HandoffStore(base_dir=tmp_path)
    store.open(
        InterventionRequest(run_id="run_y", capability="x", why_stopped="stuck", screenshot_path="/x.png"),
        surface=object(),
        resume_meta={"evidence_path": str(tmp_path / "evidence_run_y")},
    )
    store.log_human_action("run_y", {"type": "click", "x": 10, "y": 20})
    store.log_human_action("run_y", {"type": "type", "text": "hello"})
    lines = (tmp_path / "evidence_run_y" / "human_actions.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    assert '"type": "click"' in lines[0]
