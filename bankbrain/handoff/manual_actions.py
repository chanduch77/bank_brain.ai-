"""What an operator can do once they've taken control, and how it's applied
to the *same* live Surface the automation was driving.

This is deliberately the same primitive vocabulary as a recorded Step
(click/type/press/navigate) -- not a richer "operator language" -- because
the whole point of the handoff is that a human is doing, by hand, exactly
the kind of thing the agent does automatically. Every action is appended to
that run's human_actions.jsonl (brief 3.6: "record what the human did"),
which lives in the same evidence directory the automated steps were already
logging to, so the full run -- automated steps, the pause, the human's
actions, the resume -- reads as one continuous timeline.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from bankbrain.handoff.store import HandoffStore
from bankbrain.perception.surface import Surface


class ManualAction(BaseModel):
    type: Literal["click", "type", "press", "navigate", "screenshot"]
    x: float | None = None
    y: float | None = None
    text: str | None = None
    key: str | None = None
    url: str | None = None


def apply_action(surface: Surface, action: ManualAction, run_id: str, store: HandoffStore) -> None:
    if action.type == "click" and action.x is not None and action.y is not None:
        surface.click(action.x, action.y)
    elif action.type == "type" and action.text is not None:
        surface.type_text(action.text)
    elif action.type == "press" and action.key:
        surface.press(action.key)
    elif action.type == "navigate" and action.url:
        surface.navigate(action.url)
    elif action.type == "screenshot":
        pass  # no-op: caller just wants a fresh screenshot, not a state change
    store.log_human_action(run_id, action.model_dump(exclude_none=True))
