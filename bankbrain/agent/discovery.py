"""The goal-driven discovery loop (brief 3.1): observe (screenshot) -> decide
(Claude, tool-calling) -> act (Surface), against a live target, until the
goal is met or a stopping condition fires.

This is the ONLY place in the whole system that calls an LLM. Everything
downstream -- the emitted Capability, deterministic replay -- never does
(brief 3.3: "replay it without invoking the LLM for decisions"). That
boundary is enforced by construction, not by convention: `replay/executor.py`
has no import of `anthropic` anywhere in it.

Stopping conditions (brief 3.1): the model calls `done` (success) or `stuck`
(escalate -- see cli.py's shared handoff path, used identically for a risky
replay step and a stuck discovery run); max_steps reached; a wall-clock
timeout; or three consecutive identical actions (a dead end no amount of
further reasoning is fixing).
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass, field
from typing import Any

import anthropic

from bankbrain.agent.prompts import SYSTEM_PROMPT, TOOLS
from bankbrain.config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL
from bankbrain.perception.surface import Surface
from bankbrain.replay.evidence import EvidenceWriter, new_run_id
from bankbrain.safety.policy import AllowlistPolicy
from bankbrain.safety.redact import redact_free_text

MAX_STEPS = 25
TIMEOUT_SECONDS = 180
DEAD_END_REPEAT_COUNT = 3


@dataclass
class TrajectoryStep:
    index: int
    tool: str
    tool_input: dict[str, Any]
    url_before: str
    screenshot_before: str
    url_after: str = ""
    dom_hint: dict | None = None
    blocked: str | None = None  # set if the safety allowlist rejected this action


@dataclass
class DiscoveryResult:
    status: str  # "done" | "stuck" | "max_steps" | "timeout" | "dead_end" | "policy_blocked"
    goal: str
    params: dict[str, str]
    target_url: str
    app_id: str
    tenant_id: str
    summary: str | None = None
    output_label: str | None = None
    reason: str | None = None
    trajectory: list[TrajectoryStep] = field(default_factory=list)
    run_id: str = ""
    evidence_dir: str = ""


def _image_block(png_bytes: bytes) -> dict:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png_bytes).decode()},
    }


def _extract_tool_use(response: anthropic.types.Message) -> anthropic.types.ToolUseBlock | None:
    for block in response.content:
        if block.type == "tool_use":
            return block
    return None


def run_discovery(
    goal: str,
    target_url: str,
    app_id: str,
    tenant_id: str = "bank-a",
    params: dict[str, str] | None = None,
    surface: Surface | None = None,
    policy: AllowlistPolicy | None = None,
    max_steps: int = MAX_STEPS,
    timeout_s: int = TIMEOUT_SECONDS,
    client: anthropic.Anthropic | None = None,
) -> DiscoveryResult:
    if not ANTHROPIC_API_KEY and client is None:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Discovery is a genuine LLM-driven run (brief Section 4) -- "
            "it cannot be simulated. Set the key and re-run, or use `bankbrain replay` against an "
            "existing capability, which never needs an API key."
        )
    client = client or anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    policy = policy or AllowlistPolicy.load()
    params = params or {}

    run_id = new_run_id("discovery")
    evidence = EvidenceWriter(run_id, kind="discovery")
    result = DiscoveryResult(
        status="running", goal=goal, params=params, target_url=target_url, app_id=app_id,
        tenant_id=tenant_id, run_id=run_id, evidence_dir=evidence.path_str(),
    )

    param_lines = "\n".join(f"- {k} = {v}" for k, v in params.items()) or "(none)"
    intro_text = (
        f"GOAL: {goal}\n\nParameters available to you:\n{param_lines}\n\n"
        f"Starting at: {target_url}\n\nHere is the first screenshot."
    )

    surface.navigate(target_url)
    messages: list[dict] = []
    recent_actions: list[tuple[str, str]] = []
    start_time = time.time()
    evidence.log({"event": "start", "goal": goal, "params": {k: "<redacted>" for k in params}, "target_url": target_url})

    step_index = 0
    pending_read_label: str | None = None

    while True:
        if step_index >= max_steps:
            result.status = "max_steps"
            break
        if time.time() - start_time > timeout_s:
            result.status = "timeout"
            break

        shot = surface.screenshot()
        shot_path = evidence.save_screenshot(shot, f"step_{step_index:02d}")
        url_before = _safe_current_url(surface)

        if step_index == 0:
            messages.append({"role": "user", "content": [{"type": "text", "text": intro_text}, _image_block(shot)]})
        # else: the previous iteration already appended the tool_result user message.

        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            tool_choice={"type": "any"},
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        tool_use = _extract_tool_use(response)
        if tool_use is None:
            evidence.log({"event": "no_tool_call", "step": step_index, "stop_reason": response.stop_reason})
            result.status = "stuck"
            result.reason = "model responded without calling a tool"
            break

        tool_name, tool_input = tool_use.name, dict(tool_use.input)
        evidence.log({"event": "decide", "step": step_index, "tool": tool_name, "input": redact_free_text(str(tool_input))})

        action_key = (tool_name, str(tool_input))
        recent_actions.append(action_key)
        if len(recent_actions) >= DEAD_END_REPEAT_COUNT and len(set(recent_actions[-DEAD_END_REPEAT_COUNT:])) == 1:
            result.status = "dead_end"
            result.reason = f"repeated the same action {DEAD_END_REPEAT_COUNT}x: {tool_name}({tool_input})"
            evidence.log({"event": "dead_end", "action": tool_name})
            break

        traj = TrajectoryStep(index=step_index, tool=tool_name, tool_input=tool_input, url_before=url_before, screenshot_before=shot_path)

        if tool_name == "done":
            result.status = "done"
            result.summary = tool_input.get("summary")
            result.output_label = tool_input.get("output_label")
            result.trajectory.append(traj)
            evidence.log({"event": "done", "summary": redact_free_text(result.summary or "")})
            break

        if tool_name == "stuck":
            result.status = "stuck"
            result.reason = tool_input.get("reason")
            result.trajectory.append(traj)
            evidence.log({"event": "stuck", "reason": redact_free_text(result.reason or "")})
            break

        tool_result_text = _apply_tool(surface, tool_name, tool_input, policy, target_url, app_id, traj)
        traj.url_after = _safe_current_url(surface)
        result.trajectory.append(traj)
        step_index += 1

        if traj.blocked:
            result.status = "policy_blocked"
            result.reason = traj.blocked
            evidence.log({"event": "policy_blocked", "reason": traj.blocked})
            break

        new_shot = surface.screenshot()
        new_shot_path = evidence.save_screenshot(new_shot, f"step_{step_index:02d}_after_{tool_name}")
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": tool_use.id, "content": [
                        {"type": "text", "text": tool_result_text}, _image_block(new_shot)
                    ]}
                ],
            }
        )

    evidence.save_json(
        {
            "status": result.status,
            "summary": result.summary,
            "reason": result.reason,
            "steps": len(result.trajectory),
        },
        "outcome",
    )
    return result


def _safe_current_url(surface: Surface) -> str:
    try:
        return surface.current_url()
    except Exception:
        return ""


def _apply_tool(
    surface: Surface, tool_name: str, tool_input: dict, policy: AllowlistPolicy, target_url: str, app_id: str, traj: TrajectoryStep
) -> str:
    if tool_name == "navigate":
        url = tool_input.get("url", "")
        if not policy.check_domain(url) or not policy.check_route(app_id, url):
            traj.blocked = f"navigate to {url!r} is outside the allowlist"
            return traj.blocked
        surface.navigate(url)
        return f"Navigated to {url}."
    if tool_name == "click":
        x, y = tool_input["x"], tool_input["y"]
        if hasattr(surface, "describe_point"):
            traj.dom_hint = surface.describe_point(x, y)
        surface.click(x, y)
        return f"Clicked at ({x}, {y}), labeled {tool_input.get('label')!r}."
    if tool_name == "type":
        surface.type_text(tool_input.get("text", ""))
        return "Typed the requested text."
    if tool_name == "press":
        surface.press(tool_input.get("key", "Enter"))
        return f"Pressed {tool_input.get('key')}."
    if tool_name == "read":
        text = surface.read_text()
        return f"Visible text:\n{text[:2000]}"
    return "No-op."
