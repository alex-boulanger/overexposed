"""Analyzer registry. Order = execution order."""

from __future__ import annotations

from typing import Any

from hyperopsia.analyze.base import Analyzer, FrameCtx, Obs
from hyperopsia.analyze.classic import Corners, Edges, Flow, Lines, Orb, Palette, Stats
from hyperopsia.analyze.semantic import Classify, Clip, Faces, YoloE
from hyperopsia.analyze.yolo import YoloPose, YoloSeg

REGISTRY: dict[str, type[Analyzer]] = {
    cls.name: cls for cls in (YoloSeg, YoloE, YoloPose, Faces, Classify, Clip, Flow, Edges, Corners, Orb, Lines, Palette, Stats)
}


def build(modules: dict[str, dict[str, Any]]) -> list[Analyzer]:
    """`modules` maps name → options; `enabled: false` turns one off. Unlisted = on with defaults."""
    unknown = set(modules) - set(REGISTRY)
    if unknown:
        raise ValueError(f"unknown modules: {', '.join(sorted(unknown))} (available: {', '.join(REGISTRY)})")
    out = []
    for name, cls in REGISTRY.items():
        opts = dict(modules.get(name) or {})
        if opts.pop("enabled", True):
            out.append(cls(opts))
    return out


__all__ = ["REGISTRY", "Analyzer", "FrameCtx", "Obs", "build"]
