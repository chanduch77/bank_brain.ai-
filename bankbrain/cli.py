"""bankbrain: run | replay | catalog | churn | serve.

This is the primary entry point for the demo path described in /README.md:
`bankbrain run` performs a genuine LLM-driven discovery and saves a
Capability; `bankbrain replay` re-runs that Capability deterministically,
with no LLM involved, and reports success/business-outcome/hard-failure.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from bankbrain.capability.lint import lint
from bankbrain.capability.schema import Condition, ConditionKind
from bankbrain.capability.store import CapabilityNotFound, CapabilityStore
from bankbrain.handoff.manual_actions import ManualAction, apply_action
from bankbrain.handoff.state_machine import RunState
from bankbrain.handoff.store import HandoffStore, InterventionRequest
from bankbrain.perception.browser_surface import BrowserSurface
from bankbrain.replay import executor
from bankbrain.replay.result import dump
from bankbrain.replay.stability import run_stability, save_stability_report
from bankbrain.safety.policy import AllowlistPolicy


def _parse_kv_list(pairs: list[str] | None) -> dict[str, str]:
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"expected NAME=VALUE, got {p!r}")
        k, v = p.split("=", 1)
        out[k] = v
    return out


# --------------------------------------------------------------------------- #
# Shared handoff: the "bare/mock operator surface" (brief 3.6 scope note).
# Used identically for all three escalation triggers named in the brief:
# the discovery agent getting `stuck`, a replay step raising
# NeedsConfirmation, and (optionally) a replay HardFailure the operator
# wants to try to manually recover from. One mechanism, three callers.
# --------------------------------------------------------------------------- #


def _terminal_handoff(store: HandoffStore, req: InterventionRequest, surface) -> None:
    print(f"\n[HANDOFF] run {req.run_id} paused: {req.why_stopped}")
    print(f"           capability: {req.capability}   step: {req.step_id}")
    print(f"           screenshot: {req.screenshot_path}")
    if req.suggested_actions:
        print("           suggested actions:")
        for a in req.suggested_actions:
            print(f"             - {a}")
    print(
        "\nYou now have manual control of the SAME live browser session. Commands:\n"
        "  click X Y      type TEXT      press KEY      navigate URL      shot      done      abort\n"
    )
    store.take_control(req.run_id, operator_id="cli-operator")
    while True:
        try:
            cmd = input("operator> ").strip()
        except EOFError:
            cmd = "done"
        if not cmd:
            continue
        parts = cmd.split(maxsplit=1)
        verb = parts[0].lower()
        if verb == "done":
            break
        if verb == "abort":
            store.close(req.run_id, RunState.ABORTED)
            print("Run aborted by operator.")
            raise SystemExit(1)
        if verb == "shot":
            path = store.dir.parent.parent / "handoff_shot.png"
            Path(path).write_bytes(surface.screenshot())
            print(f"  saved {path}")
            continue
        try:
            if verb == "click":
                x, y = parts[1].split()
                action = ManualAction(type="click", x=float(x), y=float(y))
            elif verb == "type":
                action = ManualAction(type="type", text=parts[1])
            elif verb == "press":
                action = ManualAction(type="press", key=parts[1])
            elif verb == "navigate":
                action = ManualAction(type="navigate", url=parts[1])
            else:
                print(f"  unrecognized command: {verb}")
                continue
        except (IndexError, ValueError):
            print("  bad arguments for that command")
            continue
        apply_action(surface, action, req.run_id, store)
    store.hand_back(req.run_id)


# --------------------------------------------------------------------------- #
# bankbrain run  (discovery)
# --------------------------------------------------------------------------- #


def cmd_run(args: argparse.Namespace) -> int:
    from bankbrain.agent.artifact_builder import build_capability
    from bankbrain.agent.discovery import run_discovery

    params = _parse_kv_list(args.param)
    pii_params = set((args.pii or "").split(",")) - {""}
    policy = AllowlistPolicy.load()

    surface = BrowserSurface(headless=not args.headed)
    store = HandoffStore()
    try:
        result = run_discovery(
            goal=args.goal,
            target_url=args.target,
            app_id=args.app_id,
            tenant_id=args.tenant,
            params=params,
            surface=surface,
            policy=policy,
            max_steps=args.max_steps,
        )
        print(f"\nDiscovery finished with status: {result.status}")
        print(f"Evidence: {result.evidence_dir}")

        if result.status == "stuck":
            req = InterventionRequest(
                run_id=result.run_id, capability=args.name, goal=args.goal, step_id=None,
                why_stopped=f"discovery agent is stuck: {result.reason}",
                screenshot_path=result.trajectory[-1].screenshot_before if result.trajectory else "",
                suggested_actions=["take manual control to unblock the flow, then 'done' to end the session"],
            )
            store.open(req, surface, resume_meta={"evidence_path": result.evidence_dir})
            _terminal_handoff(store, req, surface)
            store.close(result.run_id, RunState.COMPLETED)
            print(
                "Manual intervention recorded under the run's evidence directory "
                f"({result.evidence_dir}/human_actions.jsonl). Discovery does not auto-resume from a "
                "stuck state in this version -- see REPORT.md's Cuts section. Re-run discovery once "
                "you've confirmed the goal is reachable, or use the actions above as a starting point."
            )
            return 2

        if result.status != "done":
            print(f"Reason: {result.reason}")
            return 1

        if not args.checkpoint_text:
            raise SystemExit("--checkpoint-text is required to build a capability (the success criterion "
                              "a human reviewer signs off on -- see REPORT.md Section 2)")

        from bankbrain.legacycore.known_rules import default_business_outcomes, default_recoverable_conditions

        cap = build_capability(
            result,
            name=args.name,
            checkpoint=Condition(kind=ConditionKind.text_visible, value=args.checkpoint_text),
            business_outcomes=default_business_outcomes() if args.app_id == "legacycore" else None,
            recoverable_conditions=default_recoverable_conditions() if args.app_id == "legacycore" else None,
            pii_params=pii_params,
            policy=policy,
        )
        cap_store = CapabilityStore()
        cap.version = cap_store.next_version(cap.name) if cap.name in cap_store.list_names() else cap.version
        path = cap_store.save(cap)
        print(f"Saved capability {cap.name} v{cap.version} -> {path}")
        for issue in lint(cap):
            print(f"  lint [{issue.severity}] {issue.message}")
        return 0
    finally:
        surface.close()


# --------------------------------------------------------------------------- #
# bankbrain replay
# --------------------------------------------------------------------------- #


def cmd_replay(args: argparse.Namespace) -> int:
    inputs_raw = _parse_kv_list(args.input)
    cap_store = CapabilityStore()
    cap = cap_store.load(args.capability, args.version)
    cap = cap.resolve_for_tenant(args.tenant) if args.tenant else cap
    policy = AllowlistPolicy.load()

    if args.times and args.times > 1:
        report = run_stability(cap, inputs_raw, times=args.times, headless=not args.headed)
        path = save_stability_report(report)
        print(json.dumps(report.to_dict(), indent=2))
        print(f"Stability report saved to {path}")
        return 0

    store = HandoffStore()
    surface = BrowserSurface(headless=not args.headed)
    try:
        result = _replay_with_handoff(cap, inputs_raw, surface, policy, store, args)
        if result is None:
            return 3  # blocked on a risky step, --auto-deny-risky set
        print(json.dumps(dump(result), indent=2, default=str))
        return 0 if result.type in ("success", "business_outcome", "recovered") else 1
    except executor.SafetyBlocked as sb:
        print(f"SAFETY BLOCKED: {sb.reason}")
        return 4
    finally:
        surface.close()


def _replay_with_handoff(cap, inputs_raw, surface, policy, store: HandoffStore, args: argparse.Namespace):
    """Runs replay, and on each NeedsConfirmation escalation, routes through
    the same terminal handoff every other trigger uses. Loops because a
    capability can have more than one risky step in sequence (e.g. "check
    the confirmation box" then "click Close Account") -- each is gated and
    confirmed independently, which is the conservative behavior
    safety/risk.py is designed to produce (see REPORT.md Section 6).

    For each pause, one of two things happens once the operator says "done":
    (1) they did the whole remaining flow by hand -- verify_checkpoint()
    alone is already true, nothing left for automation; (2) they only
    unblocked/approved that one step -- resume automated stepping from
    there, with that step_id (and only that one) marked confirmed for this
    run. See replay/executor.py::verify_checkpoint and its confirmed_step_ids
    parameter."""
    from bankbrain.replay.result import Success

    confirmed: set[str] = set()
    run_id = None
    start_at = None
    while True:
        try:
            return executor.execute(
                cap, inputs_raw, surface, policy=policy, confirm_risky=args.confirm_risky,
                run_id=run_id, start_at_step_id=start_at, confirmed_step_ids=frozenset(confirmed),
            )
        except executor.NeedsConfirmation as nc:
            if args.auto_deny_risky:
                print(f"Risky step {nc.step.id!r} blocked (--auto-deny-risky set); not confirming.")
                return None

            screenshot_path = f"{nc.evidence_path}/needs_confirmation_{nc.step.id}.png"
            Path(screenshot_path).write_bytes(surface.screenshot())
            req = InterventionRequest(
                run_id=nc.run_id, capability=cap.name, step_id=nc.step.id,
                why_stopped=f"risky step {nc.step.id!r} ({nc.step.description}) needs operator confirmation",
                screenshot_path=screenshot_path,
                suggested_actions=[
                    "approve the capability and rerun with --confirm-risky",
                    "or take manual control now to complete this step yourself",
                ],
            )
            store.open(req, surface, resume_meta={"evidence_path": nc.evidence_path})
            _terminal_handoff(store, req, surface)

            if executor.verify_checkpoint(cap, surface):
                store.close(nc.run_id, RunState.COMPLETED)
                return Success(outputs={}, evidence_path=nc.evidence_path, steps_executed=0)

            store.close(nc.run_id, RunState.COMPLETED)
            confirmed.add(nc.step.id)
            run_id, start_at = nc.run_id, nc.step.id


# --------------------------------------------------------------------------- #
# bankbrain catalog
# --------------------------------------------------------------------------- #


def cmd_catalog(args: argparse.Namespace) -> int:
    store = CapabilityStore()
    if args.catalog_cmd == "list":
        for name in store.list_names():
            versions = store.list_versions(name)
            print(f"{name}  (versions: {', '.join(versions)})")
        return 0
    if args.catalog_cmd == "show":
        try:
            cap = store.load(args.name, args.version)
        except CapabilityNotFound as e:
            print(str(e))
            return 1
        print(cap.model_dump_json(indent=2))
        return 0
    if args.catalog_cmd == "lint":
        try:
            cap = store.load(args.name, args.version)
        except CapabilityNotFound as e:
            print(str(e))
            return 1
        issues = lint(cap)
        for issue in issues:
            print(f"[{issue.severity}] {issue.message}")
        return 1 if any(i.severity == "error" for i in issues) else 0
    return 1


# --------------------------------------------------------------------------- #
# bankbrain churn
# --------------------------------------------------------------------------- #


def cmd_churn(args: argparse.Namespace) -> int:
    from bankbrain.churn.score import score_and_write

    path = score_and_write(top_n=args.top)
    print(f"Wrote {path}")
    return 0


# --------------------------------------------------------------------------- #
# bankbrain serve
# --------------------------------------------------------------------------- #


def cmd_serve(args: argparse.Namespace) -> int:
    procs = []
    try:
        procs.append(
            subprocess.Popen([sys.executable, "-m", "uvicorn", "bankbrain.legacycore.app:app", "--port", str(args.legacycore_port)])
        )
        procs.append(
            subprocess.Popen([sys.executable, "-m", "uvicorn", "bankbrain.console.app:app", "--port", str(args.console_port)])
        )
        print(f"LegacyCore: http://127.0.0.1:{args.legacycore_port}   Console: http://127.0.0.1:{args.console_port}")
        for p in procs:
            p.wait()
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        for p in procs:
            p.terminate()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bankbrain")
    sub = p.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Genuine LLM-driven discovery run against a live surface")
    run_p.add_argument("--goal", required=True)
    run_p.add_argument("--target", required=True, help="Entry URL, e.g. http://127.0.0.1:8000/login.asp")
    run_p.add_argument("--app-id", default="legacycore")
    run_p.add_argument("--tenant", default="bank-a")
    run_p.add_argument("--name", required=True, help="Capability name to save on success")
    run_p.add_argument("--param", action="append", help="NAME=VALUE, repeatable")
    run_p.add_argument("--pii", help="Comma-separated param names that ARE customer PII")
    run_p.add_argument("--checkpoint-text", help="Text that proves the goal was reached")
    run_p.add_argument("--max-steps", type=int, default=25)
    run_p.add_argument("--headed", action="store_true", help="Show the browser window instead of headless")
    run_p.set_defaults(func=cmd_run)

    replay_p = sub.add_parser("replay", help="Deterministic replay -- no LLM")
    replay_p.add_argument("--capability", required=True)
    replay_p.add_argument("--version", default=None)
    replay_p.add_argument("--tenant", default=None)
    replay_p.add_argument("--input", action="append", help="NAME=VALUE, repeatable")
    replay_p.add_argument("--confirm-risky", action="store_true")
    replay_p.add_argument("--auto-deny-risky", action="store_true", help="Never prompt; just block on risky steps")
    replay_p.add_argument("--times", type=int, default=1, help="Run N times and report a stability signal")
    replay_p.add_argument("--headed", action="store_true")
    replay_p.set_defaults(func=cmd_replay)

    catalog_p = sub.add_parser("catalog", help="Inspect saved capabilities")
    catalog_sub = catalog_p.add_subparsers(dest="catalog_cmd", required=True)
    catalog_sub.add_parser("list")
    show_p = catalog_sub.add_parser("show")
    show_p.add_argument("name")
    show_p.add_argument("--version", default=None)
    lint_p = catalog_sub.add_parser("lint")
    lint_p.add_argument("name")
    lint_p.add_argument("--version", default=None)
    catalog_p.set_defaults(func=cmd_catalog)

    churn_p = sub.add_parser("churn", help="Score customers for churn risk")
    churn_p.add_argument("--top", type=int, default=25)
    churn_p.set_defaults(func=cmd_churn)

    serve_p = sub.add_parser("serve", help="Run LegacyCore + Console")
    serve_p.add_argument("--legacycore-port", type=int, default=8000)
    serve_p.add_argument("--console-port", type=int, default=8001)
    serve_p.set_defaults(func=cmd_serve)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
