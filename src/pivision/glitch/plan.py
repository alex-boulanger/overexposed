"""Turn per-frame analysis signals into glitch events. The data decides where it breaks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Signals:
    """Per-frame real measurements collected during render."""

    flow: list[float] = field(default_factory=list)  # mean optical flow (px)
    info: list[int] = field(default_factory=list)  # number of drawn primitives
    new_tracks: list[int] = field(default_factory=list)  # tracks first seen this frame

    def add(self, flow: float, info: int, new_tracks: int) -> None:
        self.flow.append(flow)
        self.info.append(info)
        self.new_tracks.append(new_tracks)

    def __len__(self) -> int:
        return len(self.info)


@dataclass
class Events:
    keyframes: list[int]  # frames encoded as I-frames
    drops: list[int]  # I-frames removed (datamosh melt)
    blooms: list[tuple[int, int]]  # (frame, length): P-frame repeated `length` times
    load: np.ndarray  # 0..1 per frame, information density → corruption amount
    reasons: dict[int, str]  # keyframe → why
    level: np.ndarray | None = None  # glitch intensity per frame (None: the run's intensity everywhere)

    def at(self, i: int, intensity: float) -> float:
        return intensity if self.level is None else float(self.level[min(i, len(self.level) - 1)])

    def to_json(self) -> dict:
        return {
            "keyframes": self.keyframes, "drops": self.drops, "blooms": self.blooms,
            "reasons": {str(k): v for k, v in self.reasons.items()},
            "load": np.round(self.load, 4).tolist(),
            **({"level": np.round(self.level, 3).tolist()} if self.level is not None else {}),
        }


def chaos(n: int, fps: float, intensity: float, rng: np.random.Generator) -> np.ndarray:
    """Intensity per frame that jumps: held 0.1-1.5 s at 0, at full `intensity`, or (rarely) in between."""
    out = np.zeros(n)
    i = 0
    while i < n:
        j = min(n, i + max(1, round(fps * rng.uniform(0.1, 1.5))))
        u = rng.random()
        out[i:j] = 0.0 if u < 0.45 else intensity if u < 0.85 else intensity * rng.uniform(0.2, 0.8)
        i = j
    return out


def plan(sig: Signals, fps: float, intensity: float, rng: np.random.Generator,
         level: np.ndarray | None = None) -> Events:
    """`level`: intensity per frame (--chaos-visual). Nothing breaks where it is 0, and every jump up is a
    keyframe (a melt can start there)."""
    n = len(sig)
    flow = np.asarray(sig.flow, np.float64)
    info = np.asarray(sig.info, np.float64)
    new = np.asarray(sig.new_tracks)
    load = info / info.max() if n and info.max() > 0 else np.zeros(n)

    reasons: dict[int, str] = {}
    # motion spikes: flow well above its own median
    med = float(np.median(flow)) if n else 0.0
    for i in np.flatnonzero((flow > max(1.0, 3 * med))):
        reasons[int(i)] = f"flow {flow[i]:.2f}px > 3x median {med:.2f}"
    for i in np.flatnonzero(new > 0):
        reasons.setdefault(int(i), f"{int(new[i])} new track(s)")
    # fallback rhythm so static clips still get moshed: every 4s → 1s with intensity
    every = max(1, round(fps * (4 - 3 * intensity)))
    for i in range(every, n, every):
        reasons.setdefault(i, f"every {every} frames")
    if level is not None:
        for i in np.flatnonzero(np.diff(level) > 0) + 1:
            reasons[int(i)] = f"chaos jump {level[i - 1]:.2f} -> {level[i]:.2f}"
    reasons.pop(0, None)
    keyframes = sorted(reasons)

    k_at = (lambda i: intensity) if level is None else (lambda i: float(level[i]))  # noqa: E731
    drops = [k for k in keyframes if (level is None or k_at(k) > 0) and rng.random() < 0.3 + 0.7 * k_at(k)]

    blooms: list[tuple[int, int]] = []
    n_blooms = int(intensity * n / (fps * 2))  # up to one every ~2s
    taken = np.zeros(n, bool)
    taken[keyframes] = True  # keep blooms off keyframes
    for i in np.argsort(-flow):
        if len(blooms) >= n_blooms:
            break
        if level is not None and level[i] <= 0:
            continue
        length = max(2, int(fps * (0.2 + 0.8 * rng.random()) * k_at(i)))
        j = min(n, i + length + 1)
        if i == 0 or taken[i:j].any():
            continue
        taken[i:j] = True
        blooms.append((int(i), int(j - i - 1)))
    return Events(keyframes=keyframes, drops=drops, blooms=sorted(blooms), load=load, reasons=reasons, level=level)
