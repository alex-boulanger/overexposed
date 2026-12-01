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

    def to_json(self) -> dict:
        return {
            "keyframes": self.keyframes, "drops": self.drops, "blooms": self.blooms,
            "reasons": {str(k): v for k, v in self.reasons.items()},
            "load": np.round(self.load, 4).tolist(),
        }


def plan(sig: Signals, fps: float, intensity: float, rng: np.random.Generator) -> Events:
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
    reasons.pop(0, None)
    keyframes = sorted(reasons)

    p_drop = 0.3 + 0.7 * intensity
    drops = [k for k in keyframes if rng.random() < p_drop]

    blooms: list[tuple[int, int]] = []
    n_blooms = int(intensity * n / (fps * 2))  # up to one every ~2s
    taken = np.zeros(n, bool)
    taken[keyframes] = True  # keep blooms off keyframes
    for i in np.argsort(-flow):
        if len(blooms) >= n_blooms:
            break
        length = max(2, int(fps * (0.2 + 0.8 * rng.random()) * intensity))
        j = min(n, i + length + 1)
        if i == 0 or taken[i:j].any():
            continue
        taken[i:j] = True
        blooms.append((int(i), int(j - i - 1)))
    return Events(keyframes=keyframes, drops=drops, blooms=sorted(blooms), load=load, reasons=reasons)
