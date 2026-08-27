"""The perception/action seam.

This `Surface` Protocol is the answer to the brief's Section 3.7 question:
"What's the seam between 'how we perceive/act on a surface' and 'the recorded
flow'?" Everything above this line (agent/discovery.py, replay/executor.py,
replay/detectors.py, replay/locator.py) is written against `Surface` only and
knows nothing about Playwright, browsers, or the DOM. Everything below it
(browser_surface.py) is free to be as browser-specific as it needs to be.

The method set is deliberately small and coordinate/text-centric rather than
selector-centric -- `click(x, y)`, `type_text`, `read_text`, `find_by_text` --
because that's the one perception style that still works when "the only
reliable surface is what a human operator sees and does" (Section 1). A
`DesktopSurface` backed by pyautogui + Windows UIA (see desktop_surface.py)
can implement every one of these methods without a DOM at all: `find_by_text`
becomes an OCR or UIA TreeWalker text search, `read_text` becomes a UIA
subtree dump, `click`/`press`/`type_text` are literally pyautogui calls. Only
`find_by_dom_path` and `find_by_aria` are web-shaped, and both degrade
gracefully (return None) rather than being required -- see LocatorChain in
capability/schema.py, which always keeps `text_anchor`/`visual_anchor` in the
fallback list for exactly this reason.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Surface(Protocol):
    """A live, interactive target -- one browser tab today, one desktop
    session or terminal emulator tomorrow. See module docstring."""

    def navigate(self, url: str) -> None:
        """Go to an absolute URL. On a desktop surface this might instead
        mean 'bring window X to front' -- the concept that survives the port
        is 'go to a known entry point,' not 'HTTP GET'."""
        ...

    def current_url(self) -> str:
        """Best-effort current location, for url_matches conditions. A
        desktop surface without a URL concept can return a synthetic
        identifier (e.g. the foreground window title) instead."""
        ...

    def screenshot(self) -> bytes:
        """PNG bytes of the current view. Used for evidence and for the
        discovery agent's vision loop."""
        ...

    def click(self, x: float, y: float) -> None: ...

    def type_text(self, text: str) -> None:
        """Types into whatever currently has focus. Callers are expected to
        `click` a field first -- this mirrors what a human operator (or a
        vision-based agent) actually does, and keeps this Protocol from
        needing an element-handle concept that a desktop surface couldn't
        satisfy."""
        ...

    def press(self, key: str) -> None: ...

    def read_text(self) -> str:
        """All human-visible text currently on screen (across frames, for a
        browser). This is what `Condition` evaluation
        (replay/detectors.py) and the `text_anchor` locator strategy are
        built on -- both read this instead of inspecting markup."""
        ...

    def find_by_text(self, text: str) -> tuple[float, float] | None:
        """Center point of the first visible element whose text (or, for a
        browser, alt/title/label text) contains `text`, or None if not
        found. The primary locator strategy -- see LocatorKind.text_anchor.
        """
        ...

    def find_by_dom_path(self, path: str) -> tuple[float, float] | None:
        """CSS-selector (or XPath) based lookup. Web-only; a desktop surface
        may simply always return None here, forcing the locator chain to
        fall through to a strategy it can satisfy."""
        ...

    def find_by_aria(self, role: str | None, name: str | None) -> tuple[float, float] | None:
        """Accessibility role/name lookup. Meaningful on both a modern web
        surface and a desktop surface (UIA exposes the same concept)."""
        ...

    def accessibility_tree(self) -> list[dict]:
        """Optional richer perception signal. May return [] if unsupported."""
        ...

    def idle_wait(self, ms: int) -> None:
        """Wait `ms` milliseconds *through the surface itself*, not
        `time.sleep`. This exists because of a real bug found while building
        this system: Playwright's sync API only refreshes `page.url` (and
        other committed-navigation state) when its own driver event loop gets
        pumped. A bare `time.sleep()` in the calling Python thread does not
        do that reliably -- polling `current_url()` in a loop separated by
        `time.sleep()` was measurably flaky (0/8 successful logins in one
        run), while the identical loop using `page.wait_for_timeout()`
        instead was 8/8. See REPORT.md's Determinism & error handling
        section. Every polling loop in replay/executor.py calls this, never
        `time.sleep`, for exactly this reason -- and a DesktopSurface, which
        has no such event loop, can implement it as a plain `time.sleep`.
        """
        ...

    def dom_snapshot(self) -> str:
        """The richer failure-evidence signal the brief asks for alongside a
        screenshot (Section 3.5): raw page markup for a browser. A desktop
        surface has no markup to dump, so its implementation returns the
        accessibility_tree() serialized to text instead -- same *purpose*
        (a debuggable structural snapshot), different *content*."""
        ...

    def close(self) -> None: ...
