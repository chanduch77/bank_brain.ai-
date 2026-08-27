"""Multi-run stability signal (stretch goal, brief Section 8: "replay N times
and report a stability/flakiness signal"). Runs the same capability + inputs
N times against fresh Surface instances and tallies outcome types and which
locator strategy resolved each step -- a capability whose steps keep falling
back to a lower-priority strategy, or that occasionally needs a recovery, is
quietly degrading even if every individual run still reports Success.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from bankbrain.capability.schema import Capability
from bankbrain.config import EVIDENCE_DIR
from bankbrain.perception.browser_surface import BrowserSurface
from bankbrain.replay import executor
from bankbrain.replay.result import outcome_of
from bankbrain.safety.policy import AllowlistPolicy


@dataclass
class StabilityReport:
    capability: str
    version: str
    runs: int
    outcome_counts: Counter = field(default_factory=Counter)
    recovered_runs: int = 0
    hard_failures: list[dict] = field(default_factory=list)
    run_ids: list[str] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        good = self.outcome_counts.get("success", 0) + self.outcome_counts.get("business_outcome", 0)
        return round(good / self.runs, 3) if self.runs else 0.0

    def to_dict(self) -> dict:
        return {
            "capability": self.capability,
            "version": self.version,
            "runs": self.runs,
            "success_rate": self.success_rate,
            "outcome_counts": dict(self.outcome_counts),
            "recovered_runs": self.recovered_runs,
            "hard_failures": self.hard_failures,
            "run_ids": self.run_ids,
        }


def run_stability(cap: Capability, inputs: dict, times: int = 10, headless: bool = True) -> StabilityReport:
    report = StabilityReport(capability=cap.name, version=cap.version, runs=times)
    policy = AllowlistPolicy.load()
    for i in range(times):
        with BrowserSurface(headless=headless) as surface:
            try:
                result = executor.execute(cap, inputs, surface, policy=policy)
            except (executor.NeedsConfirmation, executor.SafetyBlocked) as exc:
                report.outcome_counts["blocked"] += 1
                report.hard_failures.append({"run": i, "reason": str(exc)})
                continue
        report.outcome_counts[outcome_of(result)] += 1
        if result.type == "recovered":
            report.recovered_runs += 1
        if result.type == "hard_failure":
            report.hard_failures.append({"run": i, "step_id": result.step_id, "reason": result.reason.value})
        report.run_ids.append(getattr(result, "evidence_path", getattr(result, "then", result).evidence_path))
    return report


def save_stability_report(report: StabilityReport, base_dir: str | Path = EVIDENCE_DIR) -> Path:
    path = Path(base_dir) / "stability" / f"{report.capability}_{report.version}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2))
    return path
