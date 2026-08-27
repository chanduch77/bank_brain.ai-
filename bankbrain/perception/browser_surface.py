"""The one concrete `Surface` this repo ships: a real Chromium tab, driven by
Playwright's sync API.

Design notes:

* Frame-aware. LegacyCore's /main.asp is a genuine HTML `<frameset>` (Section
  1: "framesets" is one of the named hostile properties). `find_by_text`,
  `find_by_dom_path`, `find_by_aria`, and `read_text` all search across
  `page.frames`, not just the main document -- otherwise nothing inside the
  nav/banner/content frames would ever be found. Coordinates returned are
  page-viewport-relative (Playwright resolves bounding boxes that way even
  for elements inside a `<frame>`), so a single `page.mouse.click(x, y)` at
  the top level works regardless of which frame the element lives in.
* Coordinate + text based, not selector-handle based -- see surface.py's
  docstring for why. `click`/`type_text` operate on the mouse/keyboard, the
  same interface a human or a vision model uses, which is what makes this
  implementation swappable for `DesktopSurface` without changing anything
  above the Surface boundary.
* Dialogs are handled centrally. LegacyCore's Close/Flag-Dormant forms raise a
  native `window.confirm()`. We register one `page.on("dialog", ...)`
  listener at construction time that always accepts and records the message
  -- the *decision* to proceed with a risky action was already made by the
  safety layer before the click that triggers the dialog ever runs (see
  safety/risk.py + REPORT.md Section 6); by the time Playwright raises the
  dialog there's nothing left to decide, only to not hang on. A stricter
  version would let a Step opt out of this and treat a dialog it didn't
  expect as a HardFailure -- noted in REPORT.md's Cuts section.
"""

from __future__ import annotations

from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright


def _center(box: dict) -> tuple[float, float]:
    return (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)


class BrowserSurface:
    def __init__(self, headless: bool = True, slow_mo_ms: int = 0):
        self._pw = sync_playwright().start()
        self.browser: Browser = self._pw.chromium.launch(headless=headless, slow_mo=slow_mo_ms)
        self.context: BrowserContext = self.browser.new_context(viewport={"width": 1280, "height": 900})
        self.page: Page = self.context.new_page()
        self.dialog_log: list[str] = []
        self.page.on("dialog", self._on_dialog)

    def _on_dialog(self, dialog) -> None:
        self.dialog_log.append(f"{dialog.type}: {dialog.message}")
        dialog.accept()

    # -- Surface protocol --------------------------------------------------- #

    def navigate(self, url: str) -> None:
        self.page.goto(url, wait_until="load")

    def current_url(self) -> str:
        return self.page.url

    def screenshot(self) -> bytes:
        return self.page.screenshot(full_page=False)

    def click(self, x: float, y: float) -> None:
        self.page.mouse.click(x, y)

    def type_text(self, text: str) -> None:
        self.page.keyboard.type(text)

    def press(self, key: str) -> None:
        self.page.keyboard.press(key)

    def read_text(self) -> str:
        chunks = []
        for frame in self.page.frames:
            try:
                chunks.append(frame.locator("body").inner_text(timeout=1000))
            except Exception:
                continue
        return "\n".join(chunks)

    def find_by_text(self, text: str) -> tuple[float, float] | None:
        """Priority order matters here and was tuned against a real bug: a
        naive substring `text=` search matched LegacyCore's "Customer
        Search" page header before it ever reached the actual `alt="Search"`
        image submit button (the header comes first in document order), so
        every click silently landed on inert text. Attribute matches (an
        `<input type="image" alt="...">`'s alt, or a `value`/`title`) and
        *exact* text matches are checked first, ahead of the substring
        fallback, precisely because they can't accidentally match a
        containing heading/paragraph the way substring text search can.
        """
        for frame in self.page.frames:
            for selector in (f"[alt='{text}']", f"[value='{text}']", f"[title='{text}']"):
                try:
                    loc = frame.locator(selector)
                    if loc.count() > 0:
                        box = loc.first.bounding_box(timeout=1000)
                        if box:
                            return _center(box)
                except Exception:
                    continue
            try:
                exact = frame.get_by_text(text, exact=True)
                if exact.count() > 0:
                    box = exact.first.bounding_box(timeout=1000)
                    if box:
                        return _center(box)
            except Exception:
                pass
        for frame in self.page.frames:
            try:
                loc = frame.locator(f"text={text}")
                if loc.count() > 0:
                    box = loc.first.bounding_box(timeout=1000)
                    if box:
                        return _center(box)
            except Exception:
                continue
        return None

    def find_by_dom_path(self, path: str) -> tuple[float, float] | None:
        for frame in self.page.frames:
            try:
                selector = f"xpath={path}" if path.strip().startswith("/") else path
                loc = frame.locator(selector)
                if loc.count() > 0:
                    box = loc.first.bounding_box(timeout=1000)
                    if box:
                        return _center(box)
            except Exception:
                continue
        return None

    def find_by_aria(self, role: str | None, name: str | None) -> tuple[float, float] | None:
        for frame in self.page.frames:
            try:
                loc = frame.get_by_role(role, name=name) if role else frame.get_by_text(name or "")
                if loc.count() > 0:
                    box = loc.first.bounding_box(timeout=1000)
                    if box:
                        return _center(box)
            except Exception:
                continue
        return None

    def dom_snapshot(self) -> str:
        return self.page.content()

    def describe_point(self, x: float, y: float) -> dict | None:
        """Discovery-time-only helper (not part of the Surface Protocol --
        replay never calls this): introspects whatever element is actually at
        (x, y) so agent/artifact_builder.py can synthesize a `dom_path`
        fallback strategy alongside the `text_anchor`/`visual_anchor` ones,
        without the discovery agent itself ever having to reason about
        markup. This is what lets a vision-driven discovery run still produce
        an artifact with a DOM-based fallback locator."""
        try:
            for frame in self.page.frames:
                info = frame.evaluate(
                    """([x, y]) => {
                        const el = document.elementFromPoint(x, y);
                        if (!el) return null;
                        const name = el.getAttribute('name');
                        const id = el.getAttribute('id');
                        const tag = el.tagName.toLowerCase();
                        if (name) return `${tag}[name=${name}]`;
                        if (id) return `#${id}`;
                        return null;
                    }""",
                    [x, y],
                )
                if info:
                    return {"dom_path": info}
        except Exception:
            pass
        return None

    def idle_wait(self, ms: int) -> None:
        self.page.wait_for_timeout(ms)

    def accessibility_tree(self) -> list[dict]:
        try:
            snap = self.page.accessibility.snapshot()  # deprecated in newer Playwright, best-effort
            return [snap] if snap else []
        except Exception:
            return []

    def close(self) -> None:
        try:
            self.context.close()
            self.browser.close()
        finally:
            self._pw.stop()

    def __enter__(self) -> "BrowserSurface":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
