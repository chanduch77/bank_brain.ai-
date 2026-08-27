"""The allowlist: what the agent (discovery or replay) is permitted to do at
all, independent of risk classification. Risk classification (risk.py)
answers "how carefully should we do this"; the allowlist answers "are we even
allowed to try." Both must pass before a Step executes -- see
replay/executor.py::_enforce_safety.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "policy.yaml"


class AllowlistPolicy(BaseModel):
    allowed_domains: list[str]
    allowed_routes: dict[str, list[str]]
    allowed_actions: list[str]
    risky_routes: list[str]
    risky_target_text: list[str]
    require_confirmation_for_risky: bool = True

    @classmethod
    def load(cls, path: Path | str = DEFAULT_POLICY_PATH) -> "AllowlistPolicy":
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))

    def check_domain(self, url: str) -> bool:
        host = urlparse(url).hostname or ""
        return host in self.allowed_domains

    def check_route(self, app_id: str, url: str) -> bool:
        path = urlparse(url).path
        # Strip a /t/{tenant_id} prefix before matching -- the allowlist is
        # defined once per underlying app, not once per tenant. This is the
        # same "route pattern, not literal route" idea the artifact schema
        # uses for reuse across tenants (capability/schema.py::Target).
        parts = path.split("/")
        if len(parts) > 2 and parts[1] == "t":
            path = "/" + "/".join(parts[3:])
        routes = self.allowed_routes.get(app_id, [])
        return any(path == r or path.startswith(r) for r in routes)

    def check_action(self, action: str) -> bool:
        return action in self.allowed_actions

    def is_risky_route(self, url: str) -> bool:
        path = urlparse(url).path
        return any(r in path for r in self.risky_routes)

    def is_risky_text(self, text: str | None) -> bool:
        if not text:
            return False
        return any(t.lower() in text.lower() for t in self.risky_target_text)


class PolicyViolation(Exception):
    """Raised when a step would act outside the allowlist. Always maps to
    HardFailure(reason=FailureReason.safety_blocked) in the executor -- never
    silently skipped, never downgraded to a business outcome."""
