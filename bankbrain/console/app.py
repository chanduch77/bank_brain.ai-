"""BankBrain Console: the operator-facing (and now agent-facing) side of the
system.

  - Chat: the agent-facing product surface -- a conversational front end
    (Claude, tool-calling) over the capability catalog. The model decides
    *what* to do; every action still runs through the exact same
    deterministic replay engine everything else in this system uses. See
    console/chat.py.
  - Catalog: view a capability's schema, its lint results, and invoke it
    directly with typed inputs.
  - Operator Queue: the human-in-the-loop escalation surface (brief 3.6),
    wired to the exact same HandoffStore + live Surface registry the CLI's
    terminal handoff uses -- see handoff/store.py's module docstring for why
    "live" here means "within this process."
  - Evidence: browse discovery/replay run logs and screenshots.
"""

from __future__ import annotations

import asyncio
import json
import queue as queue_mod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from bankbrain.capability.lint import lint
from bankbrain.capability.schema import Capability
from bankbrain.capability.store import CapabilityNotFound, CapabilityStore
from bankbrain.config import EVIDENCE_DIR
from bankbrain.console import chat as chat_module
from bankbrain.console.predict import predict_next
from bankbrain.handoff.manual_actions import ManualAction, apply_action
from bankbrain.handoff.state_machine import RunState
from bankbrain.handoff.store import HandoffStore, NoSuchIntervention
from bankbrain.perception.browser_surface import BrowserSurface
from bankbrain.replay import executor
from bankbrain.replay.result import dump
from bankbrain.safety.policy import AllowlistPolicy

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(title="BankBrain Console", docs_url=None, redoc_url=None)
cap_store = CapabilityStore()
handoff_store = HandoffStore()
policy = AllowlistPolicy.load()


_PLAYWRIGHT_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="playwright-sync")


async def _run_sync_playwright(fn, *args):
    """Runs a Playwright-sync-API function off the request's async context,
    without blocking the event loop.

    `starlette.concurrency.run_in_threadpool` (anyio-based) is the normal way
    to offload blocking work from an async route, but Playwright's sync API
    explicitly refuses to run inside an anyio worker thread ("It looks like
    you are using Playwright Sync API inside the asyncio loop") -- anyio's
    workers carry asyncio machinery Playwright's own thread-affinity guard
    doesn't expect. A plain `concurrent.futures.ThreadPoolExecutor`, driven
    through `loop.run_in_executor`, gives Playwright a genuinely bare OS
    thread with no event loop ever associated with it, while still
    `await`-ing the result properly (unlike a raw `Thread.join()`, which
    would block the loop itself and defeat the purpose of offloading).
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_PLAYWRIGHT_EXECUTOR, fn, *args)


def _ctx(request: Request, active: str, **extra) -> dict:
    return {"request": request, "active": active, **extra}


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    names = cap_store.list_names()
    caps = [cap_store.load(n) for n in names]
    recent_replay = _recent_runs("replay", 8)
    recent_discovery = _recent_runs("discovery", 8)
    open_interventions = handoff_store.list_open()
    return templates.TemplateResponse(
        request, "dashboard.html",
        _ctx(request, "dashboard", caps=caps, recent_replay=recent_replay, recent_discovery=recent_discovery, open_count=len(open_interventions)),
    )


def _recent_runs(kind: str, limit: int) -> list[dict]:
    root = Path(EVIDENCE_DIR) / kind
    if not root.exists():
        return []
    dirs = sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    out = []
    for d in dirs:
        result_file = d / "result.json"
        outcome_file = d / "outcome.json"
        info = {"run_id": d.name, "kind": kind}
        if result_file.exists():
            import json

            info["outcome"] = json.loads(result_file.read_text()).get("result", {}).get("type")
        elif outcome_file.exists():
            import json

            info["outcome"] = json.loads(outcome_file.read_text()).get("status")
        out.append(info)
    return out


# --------------------------------------------------------------------------- #
# Catalog
# --------------------------------------------------------------------------- #


@app.get("/catalog", response_class=HTMLResponse)
def catalog_list(request: Request):
    caps = [cap_store.load(n) for n in cap_store.list_names()]
    return templates.TemplateResponse(request, "catalog_list.html", _ctx(request, "catalog", caps=caps))


@app.get("/catalog/{name}", response_class=HTMLResponse)
def catalog_detail(request: Request, name: str, version: str | None = None, invoked: str | None = None):
    try:
        cap = cap_store.load(name, version)
    except CapabilityNotFound:
        return HTMLResponse("Not found", status_code=404)
    issues = lint(cap)
    versions = cap_store.list_versions(name)
    result = None
    if invoked:
        import json

        result = json.loads(invoked)
    return templates.TemplateResponse(
        request, "catalog_detail.html",
        _ctx(request, "catalog", cap=cap, issues=issues, versions=versions, cap_json=cap.model_dump_json(indent=2), result=result),
    )


@app.post("/catalog/{name}/invoke", response_class=HTMLResponse)
async def catalog_invoke(request: Request, name: str, version: str | None = Form(None)):
    form = await request.form()
    inputs = {k[len("input_"):]: v for k, v in form.items() if k.startswith("input_") and v}
    cap = cap_store.load(name, version or None)
    cap = cap.resolve_for_tenant(form.get("tenant", "bank-a"))

    def _invoke() -> dict:
        # A live BrowserSurface is thread-affine under Playwright's sync API
        # (every operation on it, including .close(), must run on the exact
        # thread that created it -- confirmed the hard way: an earlier version
        # of this handler kept the surface alive across requests for the
        # Operator Queue to take control of, and closing it from a later
        # request's handler thread raised `greenlet.error: Cannot switch to a
        # different thread`). Making that safe means one dedicated worker
        # thread per live session for its entire paused lifetime, not a
        # shared executor -- real, but more machinery than this Console
        # needs given the CLI's terminal handoff already demonstrates a
        # genuinely live, resumable handoff end to end (see
        # /evidence/handoff/ and REPORT.md's Cuts section, which names this
        # exact constraint). So: this invocation's surface always closes at
        # the end of this one request; a risky pause is reported with its
        # screenshot, not handed to a still-live session.
        with BrowserSurface(headless=True) as surface:
            try:
                result = executor.execute(cap, inputs, surface, policy=policy)
                return dump(result)
            except executor.NeedsConfirmation as nc:
                shot_path = f"{nc.evidence_path}/needs_confirmation.png"
                Path(shot_path).write_bytes(surface.screenshot())
                return {
                    "result": {
                        "type": "needs_confirmation",
                        "step_id": nc.step.id,
                        "run_id": nc.run_id,
                        "screenshot": shot_path,
                        "message": f"Risky step {nc.step.id!r} needs operator confirmation. Review the screenshot, "
                                   f"then either approve the capability and re-invoke, or run the equivalent "
                                   f"`bankbrain replay` command for a live, resumable handoff (see README.md).",
                    }
                }
            except executor.SafetyBlocked as sb:
                return {"result": {"type": "safety_blocked", "message": sb.reason}}

    outcome = await _run_sync_playwright(_invoke)
    import json

    return RedirectResponse(url=f"/catalog/{name}?invoked={json.dumps(outcome)}", status_code=303)


# --------------------------------------------------------------------------- #
# Operator Queue
# --------------------------------------------------------------------------- #


@app.get("/queue", response_class=HTMLResponse)
def queue_list(request: Request):
    return templates.TemplateResponse(request, "queue_list.html", _ctx(request, "queue", interventions=handoff_store.list_open()))


@app.get("/queue/{run_id}", response_class=HTMLResponse)
def queue_detail(request: Request, run_id: str):
    try:
        req = handoff_store.get(run_id)
    except NoSuchIntervention:
        return HTMLResponse("Not found", status_code=404)
    has_live_surface = handoff_store.live_surface(run_id) is not None
    resume_meta = handoff_store.resume_meta(run_id)
    screenshot_rel = req.screenshot_path
    return templates.TemplateResponse(
        request, "queue_detail.html",
        _ctx(request, "queue", req=req, has_live_surface=has_live_surface, screenshot_rel=screenshot_rel, resume_meta=resume_meta),
    )


@app.post("/queue/{run_id}/take", response_class=HTMLResponse)
def queue_take(request: Request, run_id: str, operator_id: str = Form("web-operator")):
    handoff_store.take_control(run_id, operator_id)
    return RedirectResponse(url=f"/queue/{run_id}", status_code=303)


@app.post("/queue/{run_id}/action", response_class=HTMLResponse)
async def queue_action(request: Request, run_id: str):
    form = await request.form()
    surface = handoff_store.live_surface(run_id)
    if surface is None:
        return RedirectResponse(url=f"/queue/{run_id}", status_code=303)
    action_type = form.get("type")
    action = ManualAction(
        type=action_type,
        x=float(form["x"]) if form.get("x") else None,
        y=float(form["y"]) if form.get("y") else None,
        text=form.get("text") or None,
        key=form.get("key") or None,
        url=form.get("url") or None,
    )

    def _apply():
        apply_action(surface, action, run_id, handoff_store)
        return surface.screenshot()

    png = await _run_sync_playwright(_apply)
    Path(handoff_store.get(run_id).screenshot_path).write_bytes(png)
    return RedirectResponse(url=f"/queue/{run_id}", status_code=303)


def _run_confirmed(cap: Capability, inputs: dict, pol: AllowlistPolicy) -> dict:
    """Runs a capability with its risky step pre-confirmed, for
    queue_approve below. A chat-queued confirmation doesn't always know the
    exact step_id in advance -- a batch (console/chat.py's
    run_capability_batch) is queued from the capability's overall risk
    level before any single customer's flow has actually run far enough to
    hit it -- so this tries once plain and, only if *that* raises
    NeedsConfirmation, retries once more with that exact step confirmed.
    Covers "we already knew the step_id" (a single-customer pause) and "we
    didn't" (a batch) with the same code path."""
    with BrowserSurface(headless=True) as surface:
        try:
            outcome = executor.execute(cap, inputs, surface, policy=pol)
            return dump(outcome)["result"]
        except executor.NeedsConfirmation as nc:
            step_id = nc.step.id
        except (executor.SafetyBlocked, executor.MissingInput) as exc:
            return {"type": "error", "message": str(exc)}
    with BrowserSurface(headless=True) as surface2:
        try:
            outcome = executor.execute(cap, inputs, surface2, policy=pol, confirmed_step_ids=frozenset({step_id}))
            return dump(outcome)["result"]
        except executor.NeedsConfirmation as nc2:
            return {"type": "needs_confirmation", "step_id": nc2.step.id, "message": "still needs confirmation after approval -- a different step than the one approved"}
        except (executor.SafetyBlocked, executor.MissingInput) as exc2:
            return {"type": "error", "message": str(exc2)}


@app.post("/queue/{run_id}/approve", response_class=HTMLResponse)
async def queue_approve(request: Request, run_id: str, operator_id: str = Form("web-operator")):
    """Approves a chat-originated confirmation or batch queue entry -- the
    kind console/chat.py opens with no live Surface attached (see
    HandoffStore.open's docstring: Playwright sync sessions are
    thread-affine, so a browser opened in the chat request can't be handed
    to this later, separate request). There's no paused page to resume, so
    this re-runs the capability fresh with the risky step pre-confirmed
    (_run_confirmed above) instead -- a batch runs every customer id in the
    same pass. The real outcome is written back as `result_summary` so
    both this page and the chat's get_run_status tool can report it."""
    try:
        req = handoff_store.get(run_id)
    except NoSuchIntervention:
        return HTMLResponse("Not found", status_code=404)
    meta = handoff_store.resume_meta(run_id)
    if not meta:
        return RedirectResponse(url=f"/queue/{run_id}", status_code=303)

    handoff_store.take_control(run_id, operator_id)
    handoff_store.hand_back(run_id)

    def _run() -> str:
        cap = cap_store.load(meta["capability"])
        if meta.get("kind") == "batch":
            lines = []
            for cid in meta.get("customer_ids", []):
                result = _run_confirmed(cap, {**meta.get("inputs", {}), "customer_id": cid}, policy)
                lines.append(f"{cid}: {result.get('type')}")
            return "Batch done -- " + "; ".join(lines)
        inputs = dict(meta.get("inputs", {}))
        step_id = meta.get("step_id") or req.step_id
        with BrowserSurface(headless=True) as surface:
            try:
                outcome = executor.execute(
                    cap, inputs, surface, policy=policy,
                    confirmed_step_ids=frozenset({step_id}) if step_id else frozenset(),
                )
                result = dump(outcome)["result"]
            except executor.NeedsConfirmation as nc:
                result = {"type": "needs_confirmation", "step_id": nc.step.id}
            except (executor.SafetyBlocked, executor.MissingInput) as exc:
                result = {"type": "error", "message": str(exc)}
        return json.dumps(result, default=str)

    summary = await _run_sync_playwright(_run)
    handoff_store.set_result(run_id, summary)
    handoff_store.close(run_id, RunState.COMPLETED)
    return RedirectResponse(url=f"/queue/{run_id}", status_code=303)


def _release_live_surface(run_id: str) -> None:
    """HandoffStore.close() only drops the in-process reference (it stays
    surface-agnostic on purpose -- tests register a plain object() as a
    stand-in). The Console is the layer that knows these are real Playwright
    sessions, so it's the one responsible for actually closing the browser."""
    surface = handoff_store.live_surface(run_id)
    if surface is not None and hasattr(surface, "close"):
        surface.close()


@app.post("/queue/{run_id}/handback", response_class=HTMLResponse)
def queue_handback(request: Request, run_id: str):
    handoff_store.hand_back(run_id)
    _release_live_surface(run_id)
    handoff_store.close(run_id, RunState.COMPLETED)
    return RedirectResponse(url="/queue", status_code=303)


@app.post("/queue/{run_id}/abort", response_class=HTMLResponse)
def queue_abort(request: Request, run_id: str):
    _release_live_surface(run_id)
    handoff_store.close(run_id, RunState.ABORTED)
    return RedirectResponse(url="/queue", status_code=303)


# --------------------------------------------------------------------------- #
# Evidence browser
# --------------------------------------------------------------------------- #


@app.get("/evidence", response_class=HTMLResponse)
def evidence_list(request: Request):
    runs = []
    for kind in ("discovery", "replay", "handoff"):
        root = Path(EVIDENCE_DIR) / kind
        if root.exists():
            for d in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if d.is_dir():
                    runs.append({"kind": kind, "run_id": d.name})
    return templates.TemplateResponse(request, "evidence_list.html", _ctx(request, "evidence", runs=runs))


@app.get("/evidence/{kind}/{run_id}", response_class=HTMLResponse)
def evidence_detail(request: Request, kind: str, run_id: str):
    d = Path(EVIDENCE_DIR) / kind / run_id
    if not d.exists():
        return HTMLResponse("Not found", status_code=404)
    steps = []
    steps_file = d / "steps.jsonl"
    if steps_file.exists():
        import json

        steps = [json.loads(line) for line in steps_file.read_text().splitlines() if line.strip()]
    screenshots = sorted(p.name for p in d.glob("*.png"))
    human_actions_file = d / "human_actions.jsonl"
    human_actions = []
    if human_actions_file.exists():
        import json

        human_actions = [json.loads(line) for line in human_actions_file.read_text().splitlines() if line.strip()]
    return templates.TemplateResponse(
        request, "evidence_detail.html",
        _ctx(request, "evidence", kind=kind, run_id=run_id, steps=steps, screenshots=screenshots, human_actions=human_actions, dir=str(d)),
    )


@app.get("/evidence-file/{kind}/{run_id}/{filename}")
def evidence_file(kind: str, run_id: str, filename: str):
    from fastapi.responses import FileResponse

    path = Path(EVIDENCE_DIR) / kind / run_id / filename
    if not path.exists():
        return HTMLResponse("Not found", status_code=404)
    return FileResponse(path)


# --------------------------------------------------------------------------- #
# Chat -- the agent-facing product surface (see console/chat.py)
# --------------------------------------------------------------------------- #

_CHAT_SENTINEL = object()


@app.get("/chat", response_class=HTMLResponse)
def chat_page(request: Request):
    caps = [cap_store.load(n) for n in cap_store.list_names()]
    return templates.TemplateResponse(request, "chat.html", _ctx(request, "chat", caps=caps, wide=True))


@app.post("/chat/api/send")
async def chat_send(request: Request):
    body = await request.json()
    session_id = body.get("session_id") or chat_module.new_session_id()
    message = (body.get("message") or "").strip()
    session = chat_module.get_session(session_id)

    async def event_stream():
        yield f"data: {json.dumps({'event': 'session', 'session_id': session_id})}\n\n"
        if not message:
            yield f"data: {json.dumps({'event': 'done'})}\n\n"
            return

        q: queue_mod.Queue = queue_mod.Queue()
        loop = asyncio.get_running_loop()

        def _worker():
            try:
                for event in chat_module.run_turn(session, message):
                    q.put(event)
            except Exception as exc:  # noqa: BLE001 -- surfaced to the chat UI, not swallowed
                q.put({"event": "error", "message": str(exc)})
            finally:
                q.put(_CHAT_SENTINEL)

        worker_future = loop.run_in_executor(_PLAYWRIGHT_EXECUTOR, _worker)
        try:
            while True:
                item = await loop.run_in_executor(None, q.get)
                if item is _CHAT_SENTINEL:
                    break
                yield f"data: {json.dumps(item, default=str)}\n\n"
        finally:
            await worker_future  # propagate any exception from _worker, avoid an orphaned future

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/chat/api/predict")
def chat_predict(prefix: str = "", session_id: str | None = None):
    """Ghost-text next-word suggestion for the composer (FR-2). A plain
    dict lookup against an in-memory trigram model (console/predict.py) --
    no model call, so it's fast enough to run on every keystroke; see
    tests/test_predict.py for the latency bound this is held to."""
    last_customer_id = chat_module.get_session(session_id).last_customer_id if session_id else None
    return {"suggestion": predict_next(prefix, last_customer_id=last_customer_id)}
