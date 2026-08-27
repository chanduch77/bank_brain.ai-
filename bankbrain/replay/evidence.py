"""Evidence writer for replay runs (brief Section 3.5: "a structured log of
what the agent did and why, and at least one richer signal on failure").

Layout per run, under /evidence/replay/{run_id}/:
  steps.jsonl        -- one JSON object per executed step: what ran, which
                        locator strategy resolved it, how long it took, and
                        the final result. Redacted before it ever touches
                        disk (safety/redact.py).
  {step_id}.png       -- screenshot captured at every step that is risky,
                        recovered, or failed (not every step, to keep runs
                        cheap -- see EvidenceWriter.should_screenshot).
  {step_id}.dom.html  -- DOM snapshot, written only on a HardFailure (the
                        "richer signal on failure" the brief asks for).
  result.json         -- the final ReplayResult, dumped via replay/result.py.

agent/discovery.py's evidence writer follows the same shape under
/evidence/discovery/{run_id}/ (see that module) so both are browsable the
same way from the Console's Evidence Browser.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from bankbrain.config import EVIDENCE_DIR
from bankbrain.safety.redact import redact_free_text


def new_run_id(prefix: str = "replay") -> str:
    return f"{prefix}_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"


class EvidenceWriter:
    def __init__(self, run_id: str, kind: str = "replay", base_dir: str | Path = EVIDENCE_DIR):
        self.run_id = run_id
        self.dir = Path(base_dir) / kind / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self.dir / "steps.jsonl"

    def log(self, event: dict) -> None:
        redacted = {k: (redact_free_text(v) if isinstance(v, str) else v) for k, v in event.items()}
        redacted["ts"] = time.time()
        with open(self._log_path, "a") as f:
            f.write(json.dumps(redacted) + "\n")

    def save_screenshot(self, png_bytes: bytes, name: str) -> str:
        path = self.dir / f"{name}.png"
        path.write_bytes(png_bytes)
        return str(path)

    def save_dom_snapshot(self, html: str, name: str) -> str:
        path = self.dir / f"{name}.dom.html"
        path.write_text(html)
        return str(path)

    def save_json(self, data: dict, name: str) -> str:
        path = self.dir / f"{name}.json"
        path.write_text(json.dumps(data, indent=2, default=str))
        return str(path)

    def path_str(self) -> str:
        return str(self.dir)
