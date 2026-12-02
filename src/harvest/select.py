"""Where to cut and which extracts to keep.

Cuts snap to boundaries: scene changes, silences (the middle of a pause: no word chopped), strong onsets
(music). Every window between two boundaries that lasts min..max seconds is scored by how much happens in it
(motion, sound, voice, faces; minus dark, blurry or silent stretches) and by how clean its cuts are; the best
non-overlapping ones win, each new pick penalised for looking like the ones already chosen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from harvest.analyze import FPS, Timeline, kind, silences

BOUNDARY_WEIGHT = {  # audio kind → how much each boundary type counts
    "speech": {"silence": 1.0, "scene": 0.7, "onset": 0.0},
    "music": {"onset": 1.0, "scene": 0.8, "silence": 0.5},
    "other": {"scene": 1.0, "silence": 0.6, "onset": 0.3},
}
BY = ("auto", "scene", "speech", "music")
GRID = 0.05  # strength of a cut anywhere on the 1 s grid (the fallback)
VARIETY = 0.35  # penalty × similarity to an extract already chosen


@dataclass
class Boundary:
    t: float
    strength: float  # 0..1
    why: str


@dataclass
class Extract:
    start: Boundary
    end: Boundary
    score: float
    reasons: list[str]

    @property
    def length(self) -> float:
        return self.end.t - self.start.t


def _rank(x: np.ndarray) -> np.ndarray:
    """0..1 by rank (robust to scale and outliers)."""
    if len(x) < 2:
        return np.zeros_like(x, float)
    return np.argsort(np.argsort(x)) / (len(x) - 1)


def per_second(tl: Timeline) -> dict[str, np.ndarray]:
    secs = int(np.ceil(tl.duration))
    v = lambda a: np.array([a[int(s * FPS): int((s + 1) * FPS)].mean() if len(a[int(s * FPS): int((s + 1) * FPS)]) else 0  # noqa: E731
                            for s in range(secs)])
    au = lambda a: np.array([a[s * 100:(s + 1) * 100].mean() if len(a[s * 100:(s + 1) * 100]) else a.min()  # noqa: E731
                             for s in range(secs)])
    db = au(tl.audio_db)
    quiet = db < np.percentile(tl.audio_db, 95) - 30 if tl.has_audio else np.zeros(secs, bool)
    return {"motion": _rank(v(tl.motion)), "loud": _rank(db) if tl.has_audio else np.zeros(secs),
            "voice": au(tl.voiced.astype(float)), "faces": np.minimum(v(tl.faces), 2) / 2,
            "dark": v(tl.luma) < 0.06, "blur": _rank(v(tl.sharp)) < 0.1, "quiet": quiet}


def interest(f: dict[str, np.ndarray]) -> np.ndarray:
    return (0.3 * f["motion"] + 0.25 * f["loud"] + 0.2 * f["voice"] + 0.25 * f["faces"]
            - 1.0 * f["dark"] - 0.4 * f["blur"] - 0.4 * f["quiet"])


def boundaries(tl: Timeline, by: str) -> tuple[list[Boundary], str]:
    audio_kind = kind(tl) if by == "auto" else {"scene": "other", "speech": "speech", "music": "music"}[by]
    w = BOUNDARY_WEIGHT[audio_kind]
    out = [Boundary(0.0, 0.6, "start"), Boundary(tl.duration, 0.6, "end")]
    peaks, _ = find_peaks(tl.change, height=0.25, distance=FPS)  # scene cuts
    out += [Boundary(float(tl.t[i]), w["scene"] * min(1.0, tl.change[i] / 0.6), "scene") for i in peaks]
    out += [Boundary((a + b) / 2, w["silence"] * min(1.0, (b - a) / 1.0), "silence") for a, b in silences(tl)]
    if w["onset"]:
        on, _ = find_peaks(tl.onset, height=0.5, distance=50)
        out += [Boundary(i / 100, w["onset"] * 0.8 * float(tl.onset[i]), "onset") for i in on]
    out += [Boundary(float(s), GRID, "anywhere") for s in range(1, int(tl.duration))]
    out = sorted((b for b in out if b.strength > 0 and 0 <= b.t <= tl.duration), key=lambda b: (b.t, -b.strength))
    dedup: list[Boundary] = []
    for b in out:  # boundaries closer than 0.5 s: keep the stronger (the video's start and end always stay)
        if dedup and b.t - dedup[-1].t < 0.5:
            if dedup[-1].why != "start" and (b.why == "end" or b.strength > dedup[-1].strength):
                dedup[-1] = b
            continue
        dedup.append(b)
    return dedup, audio_kind


def choose(tl: Timeline, n: int = 5, lo: float = 30.0, hi: float = 60.0, by: str = "auto",
           rng: np.random.Generator | None = None) -> tuple[list[Extract], str]:
    """Up to `n` extracts, `lo`..`hi` s long, in time order. A video shorter than `hi` is one extract."""
    rng = rng if rng is not None else np.random.default_rng(0)
    bounds, audio_kind = boundaries(tl, by)
    if tl.duration <= hi:
        return [Extract(Boundary(0.0, 1.0, "start"), Boundary(tl.duration, 1.0, "end"), 0.0, ["whole video"])], audio_kind
    f = per_second(tl)
    score_s = interest(f)
    cum = np.concatenate([[0.0], np.cumsum(score_s)])
    hcum = np.concatenate([np.zeros((1, tl.hist.shape[1])), np.cumsum(tl.hist, axis=0)])
    mean = lambda a, b: (cum[min(int(b), len(score_s))] - cum[int(a)]) / max(1, int(b) - int(a))  # noqa: E731
    sig = lambda a, b: (hcum[min(int(b * FPS), len(tl.hist))] - hcum[int(a * FPS)]) / max(1, int(b * FPS) - int(a * FPS))  # noqa: E731

    cands = []
    ts = np.array([b.t for b in bounds])
    for i, a in enumerate(bounds):
        for j in range(np.searchsorted(ts, a.t + lo), np.searchsorted(ts, a.t + hi, side="right")):
            b = bounds[j]
            s = mean(a.t, b.t) + 0.25 * (a.strength + b.strength) / 2 + 0.03 * rng.random()
            cands.append((s, i, j))
    cands.sort(reverse=True)
    cands = cands[:20000]

    chosen: list[tuple[int, int, float, np.ndarray]] = []
    while len(chosen) < n:
        best = None
        for s, i, j in cands:
            if best is not None and s <= best[0]:  # sorted: nothing further down can beat it (penalties only lower)
                break
            a, b = bounds[i].t, bounds[j].t
            if any(a < cb and ca < b for ca, cb in ((bounds[x].t, bounds[y].t) for x, y, _, _ in chosen)):
                continue
            g = sig(a, b)
            sim = max((1 - 0.5 * float(np.abs(g - h).sum()) for *_, h in chosen), default=0.0)
            adj = s - VARIETY * sim
            if best is None or adj > best[0]:
                best = (adj, i, j, g)
        if best is None:
            break
        chosen.append((best[1], best[2], best[0], best[3]))
    out = [Extract(bounds[i], bounds[j], s, _reasons(f, bounds[i], bounds[j])) for i, j, s, _ in chosen]
    return sorted(out, key=lambda e: e.start.t), audio_kind


def _reasons(f: dict[str, np.ndarray], a: Boundary, b: Boundary) -> list[str]:
    sl = slice(int(a.t), max(int(a.t) + 1, int(b.t)))
    r = []
    if f["voice"][sl].mean() > 0.2:
        r.append(f"voice {f['voice'][sl].mean():.0%}")
    if f["faces"][sl].mean() > 0.1:
        r.append(f"faces {2 * f['faces'][sl].mean():.1f}")
    m = f["motion"][sl].mean()
    r.append("motion " + ("high" if m > 0.66 else "mid" if m > 0.33 else "low"))
    if f["loud"][sl].mean() > 0.66:
        r.append("loud")
    r.append(f"cut {a.why} → {b.why}")
    return r
