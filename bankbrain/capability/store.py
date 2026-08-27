"""Versioned filesystem persistence for capability artifacts.

Layout: /capabilities/{name}/{version}.json, plus {name}/latest.txt naming the
current version. No database -- the artifact catalog is small (dozens, not
millions, of capabilities per tenant-app pair) and file-based storage keeps the
artifact itself the unit of review: `git diff` on two versions of the same JSON
file *is* the capability diff the Console's catalog viewer renders.
"""

from __future__ import annotations

from pathlib import Path

from .schema import Capability

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "capabilities"


class CapabilityNotFound(Exception):
    pass


class CapabilityStore:
    def __init__(self, root: Path | str = DEFAULT_ROOT):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, name: str) -> Path:
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, cap: Capability) -> Path:
        path = self._dir(cap.name) / f"{cap.version}.json"
        path.write_text(cap.model_dump_json(indent=2, exclude_none=True))
        (self._dir(cap.name) / "latest.txt").write_text(cap.version)
        return path

    def load(self, name: str, version: str | None = None) -> Capability:
        if version is None:
            latest_file = self._dir(name) / "latest.txt"
            if not latest_file.exists():
                raise CapabilityNotFound(f"no capability named {name!r}")
            version = latest_file.read_text().strip()
        path = self._dir(name) / f"{version}.json"
        if not path.exists():
            raise CapabilityNotFound(f"{name} v{version} not found")
        return Capability.model_validate_json(path.read_text())

    def list_names(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def list_versions(self, name: str) -> list[str]:
        d = self._dir(name)
        return sorted(
            (p.stem for p in d.glob("*.json")),
            key=lambda v: tuple(int(x) for x in v.split(".")),
        )

    def next_version(self, name: str) -> str:
        """Bump the patch version if the capability already exists, else 1.0.0."""
        versions = self.list_versions(name)
        if not versions:
            return "1.0.0"
        major, minor, patch = (int(x) for x in versions[-1].split("."))
        return f"{major}.{minor}.{patch + 1}"

    def all_latest(self) -> list[Capability]:
        return [self.load(name) for name in self.list_names()]
