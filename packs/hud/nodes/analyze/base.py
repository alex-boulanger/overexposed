"""Analyzer protocol and the Observation record every module emits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np


@dataclass
class Obs:
    """One thing a module saw. Geometry is in output-frame pixels."""

    kind: str  # box | skeleton | points | keypoints | segments | flow | edges | palette | stats
    label: str = ""
    conf: float | None = None
    box: tuple[float, float, float, float] | None = None  # x1, y1, x2, y2
    points: np.ndarray | None = None  # (N, 2+) polygon / keypoints / corners
    track_id: int | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        def enc(v: Any) -> Any:
            if isinstance(v, np.ndarray):
                return v.round(2).tolist() if v.size <= 4096 else {"shape": list(v.shape), "dtype": str(v.dtype)}
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            if isinstance(v, dict):
                return {k: enc(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [enc(x) for x in v]
            return v

        d = {"kind": self.kind, "label": self.label, "conf": self.conf, "box": self.box,
             "points": self.points, "track_id": self.track_id, "data": self.data}
        return {k: enc(v) for k, v in d.items() if v is not None and not (isinstance(v, (str, dict)) and not v)}


@dataclass
class FrameCtx:
    idx: int
    t: float
    fps: float
    n_frames: int
    out_size: tuple[int, int]  # (w, h)
    scale: float  # analysis px → output px
    density: float
    hallucination: float
    rng: np.random.Generator
    generation: int = 0
    generations: int = 1
    results: dict[str, list[Obs]] = field(default_factory=dict)  # this frame's results so far (earlier modules)


class Analyzer:
    name: ClassVar[str]
    defaults: ClassVar[dict[str, Any]] = {}

    def __init__(self, opts: dict[str, Any]) -> None:
        self.opts = {"stride": 1, **self.defaults, **opts}
        self.stride = max(1, int(self.opts["stride"]))

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        raise NotImplementedError
