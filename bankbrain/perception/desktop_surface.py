"""Stub for a native-desktop-application `Surface`.

Not implemented -- the brief explicitly says desktop support is design-only
("We don't expect you to implement multi-tenant or desktop support"). What
matters is that `capability/schema.py` and `replay/executor.py` never import
Playwright directly, so this class is a drop-in replacement with no changes
needed above the Surface boundary. See REPORT.md Section 4 for the fuller
design story.

Mapping, method by method, to a real Windows implementation:

  navigate(url)         -> bring the target process to the foreground
                            (win32gui.SetForegroundWindow) and, if the app
                            supports deep-linking a screen by name, invoke
                            that; otherwise this becomes a no-op and the
                            first Step is expected to be a `click` sequence
                            that reaches the target screen from wherever the
                            app currently is.
  current_url()          -> the foreground window's title (win32gui.GetWindowText)
                            or a UIA AutomationId path, used as the
                            "location" a url_matches-style Condition checks.
  screenshot()           -> mss or pyautogui.screenshot(), same PNG contract.
  click(x, y)            -> pyautogui.click(x, y) -- desktop coordinates are
                            already screen-absolute, so no viewport
                            translation is needed (unlike a browser's iframe
                            coordinates).
  type_text(text)        -> pyautogui.typewrite(text) / keyboard.write(text).
  press(key)              -> pyautogui.press(key).
  read_text()             -> walk the UI Automation tree from the foreground
                            window (uiautomation / pywinauto) and concatenate
                            every control's Name/Value property -- the UIA
                            analogue of `innerText`, and per the brief's
                            glossary, "often more stable than raw markup."
  find_by_text(text)      -> UIA TreeWalker search for a control whose
                            Name/LegacyIAccessible.Value contains `text`;
                            return the control's BoundingRectangle center.
                            This is the *same* strategy kind
                            (LocatorKind.text_anchor) as the browser
                            implementation -- the artifact doesn't change,
                            only what satisfies it does.
  find_by_dom_path(path)  -> return None. There is no DOM; a capability
                            recorded on this surface should never produce a
                            dom_path strategy in its LocatorChain, and the
                            executor's fallback logic (replay/locator.py)
                            already treats "strategy unsupported" the same
                            as "strategy didn't resolve" and moves to the
                            next one in the chain.
  find_by_aria(role, name)-> UIA ControlType + Name lookup -- directly
                            analogous to a browser's accessibility role/name,
                            and per the brief's glossary, "available on
                            desktop apps too."
  accessibility_tree()    -> full UIA subtree dump (uiautomation.GetRootControl()
                            walked recursively), richer than the browser's
                            best-effort `page.accessibility.snapshot()`.
  idle_wait(ms)           -> plain time.sleep(ms / 1000) -- a desktop
                            automation library has no separate driver event
                            loop to starve the way Playwright's sync API
                            does (see surface.py's idle_wait docstring for
                            why the browser implementation can't just use
                            time.sleep). UIA property reads are synchronous
                            OS calls, so a bare sleep is safe here.
  close()                 -> no persistent resources to release beyond
                            whatever automation library handle was opened.
"""

from __future__ import annotations


class DesktopSurface:
    def __init__(self, *_args, **_kwargs) -> None:
        raise NotImplementedError(
            "DesktopSurface is a design stub -- see this module's docstring for the "
            "pyautogui/Windows UIA mapping. Out of scope per the brief's Section 3.7 "
            "('design, not necessarily build')."
        )
