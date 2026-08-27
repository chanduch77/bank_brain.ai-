"""The discovery agent's system prompt and tool schema.

Perception is screenshot + coordinates (brief 3.1: "bias toward an approach
that would still work when the surface has no clean DOM"), not DOM
selectors -- the model never sees markup, only a PNG and the page's visible
text. It reports back a text `label` for anything it clicks so
agent/artifact_builder.py can turn that into a `text_anchor` locator strategy
after the fact; `perception/browser_surface.py::describe_point` separately
adds a `dom_path` fallback the model never has to reason about at all.
"""

from __future__ import annotations

SYSTEM_PROMPT = """You are an automation agent operating a real, live banking back-office \
application by looking at screenshots and taking actions, exactly the way a human teller would. \
You do NOT have access to the page's HTML -- only a screenshot and the plain text currently \
visible on screen.

You must accomplish the stated GOAL by calling exactly one tool per turn. After each action you \
will be shown a new screenshot of the result. Think step by step, but keep your reasoning brief.

Rules:
- Call exactly one tool per turn. Never call more than one.
- When you click something, set `label` to the exact visible text (or the alt text of an image \
button) of the thing you are clicking -- this becomes the durable, replayable identifier for that \
element, so accuracy matters more than brevity.
- Before typing into a field, click it first.
- If a parameter value is given to you (for example a specific customer number), type that exact \
value -- do not invent your own.
- If you reach a screen that clearly answers the goal (a confirmation, a found record, or the \
requested data), call `done` and briefly summarize what you found. If you read a specific labeled \
value off the screen that the goal asked for (e.g. a balance), also set `output_label` to a short \
name for it (e.g. "balance") after first calling `read` with that same label so it's captured.
- If you become stuck -- you don't see any way to proceed, or the screen shows something you don't \
recognize and don't know how to handle -- call `stuck` and explain why. Do not guess wildly or \
click at random.
- Never navigate outside the target application's domain. Never attempt to bypass a login screen.
- If a screen asks "are you sure" or shows a warning about an irreversible action, proceed only if \
that is exactly what the goal asked for; otherwise call `stuck`.
"""

TOOLS = [
    {
        "name": "navigate",
        "description": "Go to an absolute URL within the target application.",
        "input_schema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
    },
    {
        "name": "click",
        "description": "Click at a specific pixel coordinate on the current screenshot.",
        "input_schema": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "label": {"type": "string", "description": "The exact visible text/alt of what you are clicking."},
            },
            "required": ["x", "y", "label"],
        },
    },
    {
        "name": "type",
        "description": "Type text into whatever field currently has focus (click it first).",
        "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    },
    {
        "name": "press",
        "description": "Press a single keyboard key, e.g. 'Enter' or 'Tab'.",
        "input_schema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
    },
    {
        "name": "read",
        "description": "Read the current screen's visible text back to yourself (useful before deciding "
        "what to do next, or to explicitly capture a labeled value the goal asked for).",
        "input_schema": {
            "type": "object",
            "properties": {"label": {"type": "string", "description": "Optional short name for what you're reading."}},
        },
    },
    {
        "name": "done",
        "description": "Call this once the goal has been fully accomplished.",
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "output_label": {
                    "type": "string",
                    "description": "If you captured a labeled value via `read` that answers the goal, "
                    "repeat that same label here.",
                },
            },
            "required": ["summary"],
        },
    },
    {
        "name": "stuck",
        "description": "Call this if you cannot safely proceed and need a human to take over.",
        "input_schema": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]},
    },
]
