"""The machine's eye, shared by the looks that write words. What it names, frame by frame: YOLOE's masks (4585 words), followed over time so words hold still."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

SURE, DOUBT = 0.35, 0.05  # confidence a word needs in silence / at full loudness
SAME = 0.35  # mask overlap that makes two sightings one region
TWIN = 0.75  # overlap of two regions in one frame that makes them two words for one thing
KEEP = 0.3  # s a region outlives its last sighting
WORDS = 0.8  # s: memory of the votes for a word
CHANGE = 1.3  # a new word needs this much more vote than the current one …
HOLD = 0.25  # … for this long (s)
SMOOTH = 0.1  # s: edges
CUT = 0.35  # colour-histogram distance that is a new scene
RIVAL = 0.18  # share of the votes a word needs to be written beside the first one
MIXED = 3  # words at most in one region
STAY = 0.7  # s a word stays at least once it shows
WRITE = 0.4  # s to write a region in, or to erase it
SMALL = 4  # the masks are compared at 1/SMALL


@dataclass
class Seen:
    label: str
    conf: float
    mask: np.ndarray  # bool, detector resolution


@dataclass
class Region:
    id: int
    word: str
    conf: float
    soft: np.ndarray  # float mask (smoothed)
    colour: np.ndarray  # BGR, measured average
    born: float
    seen: float
    pin: np.ndarray  # px the text has travelled (x, y)
    votes: dict[str, float] = field(default_factory=dict)
    old: str = ""  # the word being typed over …
    changed: float = -9.0  # … since then
    rival: tuple[str, float] = ("", 0.0)
    mix: dict[str, float] = field(default_factory=dict)  # what it is torn between: word → share
    shown: bool = False
    since: float = -9.0  # shown since
    ink: float = 0.0  # 0..1: how much of it is written (top to bottom)

    @property
    def mask(self) -> np.ndarray:
        return self.soft > 0.5


class Eye:
    """YOLOE, prompt-free, with its masks."""

    def __init__(self, device: str = "auto") -> None:
        from core.lib.models import YOLOE_PF, resolve_device, yolo

        self.model, self.device = yolo(YOLOE_PF), resolve_device(device)

    def __call__(self, img: np.ndarray) -> list[Seen]:
        from core.lib.memo import memo

        return memo("yoloe-pf", img, lambda: self._look(img), 640, DOUBT, self.device)

    def _look(self, img: np.ndarray) -> list[Seen]:
        r = self.model.predict(img, imgsz=640, conf=DOUBT, device=self.device, verbose=False, max_det=200,
                               retina_masks=True)[0]
        if r.masks is None:
            return []
        return [Seen(r.names[int(c)], float(p), m > 0.5) for c, p, m in
                zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.masks.data.cpu().numpy())]


def _tiny(m: np.ndarray) -> np.ndarray:
    return m[SMALL // 2::SMALL, SMALL // 2::SMALL]


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overlap of every mask of `a` with every mask of `b` (n, pixels) × (m, pixels)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = a.reshape(len(a), -1).astype(np.float32), b.reshape(len(b), -1).astype(np.float32)
    both = a @ b.T
    return both / np.maximum(a.sum(1)[:, None] + b.sum(1)[None] - both, 1)


class Memory:
    """Regions over time: the same thing keeps its place, its text and (for a while) its word."""

    def __init__(self) -> None:
        self.regions: list[Region] = []
        self.n = 0
        self.cut = False  # the last frame started a new scene
        self.prev: np.ndarray | None = None
        self.prev_hist: np.ndarray | None = None

    def step(self, img: np.ndarray, seen: list[Seen], t: float, dt: float, need: float) -> list[Region]:
        """`need`: the confidence a word needs to show now. → the regions, largest first."""
        hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel()
        hist /= hist.sum()
        self.cut = self.prev_hist is not None and 0.5 * float(np.abs(hist - self.prev_hist).sum()) > CUT
        if self.cut:
            self.regions, self.prev = [], None
        self.prev_hist = hist
        grey = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=1 / SMALL, fy=1 / SMALL, interpolation=cv2.INTER_AREA)
        flow = None if self.prev is None or self.prev.shape != grey.shape else cv2.calcOpticalFlowFarneback(
            self.prev, grey, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        self.prev = grey

        # two words for one thing: the surer one is the region, the other still votes
        seen = sorted((s for s in seen if s.mask.sum() >= 60), key=lambda s: -s.conf)
        tiny = np.array([_tiny(s.mask) for s in seen]) if seen else np.zeros((0, 1))
        over = _iou(tiny, tiny)
        things: list[tuple[int, list[int]]] = []
        for i in range(len(seen)):
            for k, others in things:
                if over[i, k] > TWIN:
                    others.append(i)
                    break
            else:
                things.append((i, [i]))

        old = np.array([_tiny(r.mask) for r in self.regions]) if self.regions else np.zeros((0, 1))
        score = _iou(tiny[[k for k, _ in things]] if things else tiny, old)
        same = np.array([[0.15 * (seen[k].label == r.word) for r in self.regions] for k, _ in things]).reshape(score.shape)
        score = np.where(score > SAME, score + same, 0)
        taken: dict[int, int] = {}
        while score.size and score.max() > 0:
            i, j = np.unravel_index(int(score.argmax()), score.shape)
            taken[i] = j
            score[i], score[:, j] = 0, 0

        for i, (k, votes) in enumerate(things):
            s = seen[k]
            col = img[s.mask].mean(0)
            if i in taken:
                r = self.regions[taken[i]]
                a = 1 - np.exp(-dt / SMOOTH)
                r.soft += a * (s.mask - r.soft)
                r.colour += (1 - np.exp(-dt / 0.5)) * (col - r.colour)
                r.conf += (1 - np.exp(-dt / 0.3)) * (s.conf - r.conf)
                r.seen = t
            else:
                self.n += 1
                r = Region(self.n, s.label, s.conf, s.mask.astype(np.float32), col.astype(np.float64), t, t,
                           np.zeros(2), {})
                self.regions.append(r)
            for v in votes:
                r.votes[seen[v].label] = r.votes.get(seen[v].label, 0.0) + seen[v].conf * dt
        keep = []
        for r in self.regions:
            if t - r.seen > KEEP:
                continue
            for w in list(r.votes):
                r.votes[w] *= np.exp(-dt / WORDS)
                if r.votes[w] < 1e-4:
                    del r.votes[w]
            self._reconsider(r, t)
            if flow is not None:
                m = _tiny(r.mask)
                m = m[: flow.shape[0], : flow.shape[1]]
                if m.any():
                    r.pin += SMALL * np.median(flow[: m.shape[0], : m.shape[1]][m], axis=0)
            if r.shown:
                r.shown = r.conf >= 0.8 * need or t - r.since < STAY
            elif r.conf >= need and t - r.born >= 0.1:
                r.shown, r.since = True, t
            r.ink = float(np.clip(r.ink + (dt if r.shown else -dt) / WRITE, 0, 1))
            keep.append(r)
        self.regions = keep
        return sorted((r for r in self.regions if r.ink > 0), key=lambda r: -float(r.soft.sum()))

    @staticmethod
    def _hesitate(r: Region) -> None:
        """Follow the votes in steps: a share that barely moves rewrites nothing."""
        now = shares(r.votes) or {r.word: 1.0}
        if not r.mix or max(abs(now.get(w, 0) - r.mix.get(w, 0)) for w in {*now, *r.mix}) > 0.15:
            r.mix = now

    def _reconsider(self, r: Region, t: float) -> None:
        if not r.votes:
            return
        self._hesitate(r)
        best = max(r.votes, key=r.votes.get)
        if best == r.word or r.votes[best] < CHANGE * r.votes.get(r.word, 0.0):
            r.rival = ("", t)
        elif r.rival[0] != best:
            r.rival = (best, t)
        elif t - r.rival[1] >= HOLD:  # the machine changes its mind
            r.old, r.word, r.changed, r.rival = r.word, best, t, ("", t)


def shares(votes: dict[str, float]) -> dict[str, float]:
    """The words a region is torn between, by share of the votes (the first is the surest)."""
    total = sum(votes.values())
    top = sorted(((w, v / total) for w, v in votes.items() if v / total >= RIVAL), key=lambda x: -x[1])[:MIXED]
    kept = sum(v for _, v in top)
    return {w: v / kept for w, v in top}


def owners(regions: list[Region], shape: tuple[int, int]) -> np.ndarray:
    """Which region each pixel belongs to (index, -1 = no word): smaller ones on top."""
    out = np.full(shape, -1, np.int16)
    for i, r in enumerate(regions):
        m = r.mask
        if r.ink < 1:  # half-written: only its upper part is there yet
            rows = np.flatnonzero(m.any(1))
            if len(rows):
                m[rows[0] + int(r.ink * (rows[-1] + 1 - rows[0])):] = False
        out[m] = i
    return out


def doubt(level: np.ndarray, rate: float, smooth: float = 0.15) -> np.ndarray:
    """Loudness (dB) → the confidence a word needs: sure words in quiet, guesses when it is loud."""
    lo, hi = np.percentile(level, [10, 95])
    x = np.clip((level - lo) / max(hi - lo, 3.0), 0, 1)
    a = 1 - np.exp(-1 / (rate * smooth))
    for i in range(1, len(x)):
        x[i] = x[i - 1] + a * (x[i] - x[i - 1])
    return SURE * (DOUBT / SURE) ** x


LOOK = 640  # long side the machine looks at


def centre(src, info, duration: float, eye: Eye, glances: int = 9) -> tuple[float, float]:
    """Where a crop sits (source px): the middle of the people seen over the whole clip. Chosen once: a crop that
    follows them would be a camera move the video doesn't have."""
    from core.lib.media import read_frames

    k = LOOK / max(info.width, info.height)
    w, h = int(info.width * k) // 2 * 2, int(info.height * k) // 2 * 2
    at = []
    for frame in read_frames(src, width=w, height=h, fps=glances / duration, duration=duration):
        people = [s.mask for s in eye(frame) if s.label == "person" and s.conf > 0.4]
        if people:
            ys, xs = np.where(np.any(people, axis=0))
            at.append((xs.mean() / w * info.width, ys.mean() / h * info.height))
    return tuple(np.median(at, axis=0)) if at else (info.width / 2, info.height / 2)
