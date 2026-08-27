"""Resolves a `LocatorChain` against a live `Surface`, trying each
`LocatorStrategy` in order and stopping at the first that finds something.

This is the "stable element/control targeting" the brief asks replay to use
(3.3), and it is intentionally a fallback chain rather than a single
selector: the whole multi-tenant reuse story (REPORT.md Section 4) depends on
a base artifact still resolving when a tenant relabels a button's text or a
minor markup change shifts a dom_path. `resolve()` returns *which* strategy
actually fired, and callers (replay/executor.py) log it -- so a capability
that's been quietly falling back to its last-resort strategy for the last ten
replays is a visible signal to re-discover it, not a silent success.
"""

from __future__ import annotations

from bankbrain.capability.schema import LocatorChain, LocatorKind, LocatorStrategy
from bankbrain.perception.surface import Surface


def resolve_one(surface: Surface, strategy: LocatorStrategy) -> tuple[float, float] | None:
    if strategy.kind == LocatorKind.text_anchor:
        return surface.find_by_text(strategy.text) if strategy.text else None
    if strategy.kind == LocatorKind.aria:
        return surface.find_by_aria(strategy.role, strategy.name)
    if strategy.kind == LocatorKind.dom_path:
        return surface.find_by_dom_path(strategy.dom_path) if strategy.dom_path else None
    if strategy.kind == LocatorKind.visual_anchor:
        if strategy.x is not None and strategy.y is not None:
            return (strategy.x, strategy.y)
        return None
    return None


def resolve(surface: Surface, chain: LocatorChain) -> tuple[tuple[float, float] | None, LocatorKind | None]:
    """Returns ((x, y), winning_kind) or (None, None) if every strategy in
    the chain failed to resolve."""
    for strategy in chain.strategies:
        pos = resolve_one(surface, strategy)
        if pos is not None:
            return pos, strategy.kind
    return None, None
