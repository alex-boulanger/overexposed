"""Splats instead of points: soft round blobs whose size follows the detail of the picture, and floaters.

Where the frame is flat (sky, a wall, the ground) one large blob stands for a whole patch, in its mean colour; where
the patch holds more (its brightness or distance spread: edges, faces, text, a jump in depth) it is split, down to small
blobs. Neighbours overlap and
blend, so the picture is made of soft light rather than dots: what a Gaussian-splat scene looks like.

Floaters: where the depth jumps (a person against what is behind), the model can't say what lies between the two. A
string of faint blobs fills the jump along the line of sight. From where the video was filmed they sit on one another
and can't be seen; as the camera turns they spread into the needles and streaks every splat capture shows when you
leave the path it was filmed from. Their length is the measured jump."""

from __future__ import annotations

import cv2
import numpy as np

CELLS = (32, 16, 8, 4)  # px (at 1080), largest to smallest: a patch is split while it holds detail
SPREAD = 0.045  # the spread of brightness in a patch (std, 0..1) under which it stays one blob
DEPTH_SPREAD = 0.02  # and of its distance (std of log distance)
JUMP = 0.12  # a jump in distance (between neighbouring smallest patches) that grows floaters
BEADS = 16  # blobs per floater
FLOAT_SIZE = 0.6  # a floater's blob, × the smallest patch
FLOAT_ALPHA = 0.8  # and how much of it shows
KEY = 0.8  # share of the scene (the farthest) keyed out into the grey
KEY_SOFT = 0.08  # the key's soft edge, ± this share of the distance
KEY_SMOOTH = 0.15  # how fast the key's distance follows the scene (per depth estimate)
DULL, VIVID = 0.45, 1.7  # colour (saturation ×) at the key's edge and at the nearest


def _pool(a: np.ndarray, c: int) -> np.ndarray:
    """Mean over c×c patches (a: padded to a multiple of c)."""
    h, w = a.shape[:2]
    return cv2.resize(a, (w // c, h // c), interpolation=cv2.INTER_AREA)


def points(img: np.ndarray, z: np.ndarray, moved: np.ndarray | None, f: float, scale: float = 1.0) -> np.ndarray:
    """Frame (BGR), distance per pixel, what moved → (n, 9) splats: x y z, r g b, moved, size (px), alpha."""
    h, w = z.shape
    base = max(1, round(CELLS[-1] * scale))
    cells = [base * (c // CELLS[-1]) for c in CELLS]  # each twice the next
    big = cells[0]
    ph, pw = -(-h // big) * big, -(-w // big) * big
    pad = lambda a: cv2.copyMakeBorder(a, 0, ph - h, 0, pw - w, cv2.BORDER_REPLICATE)  # noqa: E731
    g = pad(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
    lz = pad(np.log(z.astype(np.float32)))
    rgb = pad(img[..., ::-1].astype(np.float32) / 255)
    zz = pad(z.astype(np.float32))
    mv = pad((moved if moved is not None else np.zeros((h, w), bool)).astype(np.float32))
    out = []
    taken = None  # finer patches inside one already drawn whole
    for k, c in enumerate(cells):
        spread = lambda a: np.sqrt(np.maximum(_pool(a * a, c) - _pool(a, c) ** 2, 0))  # noqa: E731
        sg, sz = spread(g), spread(lz)
        last = k == len(cells) - 1
        here = np.ones_like(sg, bool) if last else (sg < SPREAD) & (sz < DEPTH_SPREAD)
        if taken is not None:
            free = ~np.repeat(np.repeat(taken, 2, 0), 2, 1)
            here &= free
            taken = ~free | here
        else:
            taken = here.copy()
        iy, ix = np.nonzero(here)
        cx, cy = (ix + 0.5) * c, (iy + 0.5) * c
        keep = (cx < w) & (cy < h)
        iy, ix, cx, cy = iy[keep], ix[keep], cx[keep], cy[keep]
        zc = _pool(zz, c)[iy, ix]
        col = _pool(rgb, c)[iy, ix]
        m = (_pool(mv, c)[iy, ix] > 0.1).astype(np.float32)
        u, v = (cx - w / 2) / f, (cy - h / 2) / f
        out.append(np.column_stack([u * zc, v * zc, zc, col, m, np.full_like(zc, c), np.ones_like(zc)]))
        if last:
            out.append(_floaters(_pool(zz, c), _pool(rgb, c), _pool(mv, c), c, w, h, f))
    return np.concatenate(out).astype(np.float32)


def _floaters(zc: np.ndarray, col: np.ndarray, mv: np.ndarray, c: int, w: int, h: int, f: float) -> np.ndarray:
    """Strings of faint blobs along the line of sight, across each jump in depth (nearest to farthest neighbour)."""
    k = np.ones((3, 3), np.uint8)
    near, far = cv2.erode(zc, k), cv2.dilate(zc, k)
    iy, ix = np.nonzero((far - near > JUMP) & (zc - near < 0.5 * (far - near)))  # on the near side: one string per jump
    cx, cy = (ix + 0.5) * c, (iy + 0.5) * c
    keep = (cx < w) & (cy < h)
    iy, ix, cx, cy = iy[keep], ix[keep], cx[keep], cy[keep]
    if not len(iy):
        return np.zeros((0, 9), np.float32)
    t = (np.arange(1, BEADS + 1) / (BEADS + 1))[None, :]
    z = (near[iy, ix][:, None] + t * (far - near)[iy, ix][:, None]).ravel()
    u = np.repeat((cx - w / 2) / f, BEADS)
    v = np.repeat((cy - h / 2) / f, BEADS)
    rgb = np.repeat(col[iy, ix], BEADS, 0)
    m = np.repeat((mv[iy, ix] > 0.1).astype(np.float32), BEADS)
    fade = np.tile(1 - np.abs(2 * t[0] - 1) * 0.6, len(iy))  # faintest at the ends
    return np.column_stack([u * z, v * z, z, rgb, m, np.full_like(z, FLOAT_SIZE * c), FLOAT_ALPHA * fade])


class Key:
    """What is kept, by measured distance and by the things the model outlines (people, cars, …), with a soft edge
    (the surface cuts it at ½: sharp). Modes: things+near (the farthest `share` keyed out into the grey, the things
    kept however far), things (only them), slice (a band of depth, shares of the scene from the nearest), inverted
    (the things cut out, the rest kept). The distances follow the scene slowly (at once after a cut). What is kept is
    coloured by how near it is: the nearest vivid, toward the cut dull (floaters, unsure, half as much)."""

    def __init__(self, share: float = KEY, mode: str = "things+near", band: tuple = (0.2, 0.5)) -> None:
        self.share, self.mode, self.band = share, mode, band
        self.q: dict[str, float] | None = None

    @property
    def far(self) -> float | None:
        return None if self.q is None else self.q["far"]

    def update(self, z: np.ndarray, cut: bool = False) -> None:
        sample = z[::4, ::4]
        q = {"near": float(np.quantile(sample, 0.02)), "top": float(np.quantile(sample, 0.98)),
             "far": float(np.quantile(sample, 1 - self.share)) if self.share > 0 else float(z.max()) * (1 + 2 * KEY_SOFT),
             "a": float(np.quantile(sample, self.band[0])), "b": float(np.quantile(sample, self.band[1]))}
        if self.q is None or cut:
            self.q = q
        else:
            self.q = {k: v + KEY_SMOOTH * (q[k] - v) for k, v in self.q.items()}

    @staticmethod
    def _step(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        t = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
        return t * t * (3 - 2 * t)

    def keep(self, z: np.ndarray, thing: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """→ how much is kept (0..1), how near (0..1: how vivid)."""
        q = self.q
        thing = np.zeros_like(z, np.float32) if thing is None else thing
        if self.mode == "things":
            kept = thing
            near = np.clip((q["top"] - z) / max(q["top"] - q["near"], 1e-3), 0, 1)
        elif self.mode == "slice":
            a, b = q["a"], q["b"]
            kept = self._step(z, a * (1 - KEY_SOFT), a * (1 + KEY_SOFT)) * (1 - self._step(z, b * (1 - KEY_SOFT), b * (1 + KEY_SOFT)))
            near = np.clip((b - z) / max(b - a, 1e-3), 0, 1)
        elif self.mode == "inverted":
            kept = 1 - thing
            near = np.clip((q["top"] - z) / max(q["top"] - q["near"], 1e-3), 0, 1)
        else:
            far = q["far"]
            kept = np.maximum(1 - self._step(z, far * (1 - KEY_SOFT), far * (1 + KEY_SOFT)), thing)
            near = np.maximum(np.clip((far - z) / max(far - q["near"], 1e-3), 0, 1), thing)
        return kept.astype(np.float32), near.astype(np.float32)

    def maps(self, z: np.ndarray, thing: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per pixel: kept (cut at ½), near (how vivid), and the distance from nearest to farthest (0..1)."""
        if self.q is None:
            one = np.ones_like(z, np.float32)
            return one, one, np.zeros_like(one)
        kept, near = self.keep(z, thing)
        dist = np.clip((z - self.q["near"]) / max(self.q["top"] - self.q["near"], 1e-3), 0, 1).astype(np.float32)
        return kept, near, dist

    def __call__(self, pts: np.ndarray, thing: np.ndarray | None = None) -> np.ndarray:
        """Splats (+ how much each is on a thing) → keyed (alpha) and coloured by nearness; the keyed-out ones dropped."""
        if self.q is None:
            return pts
        kept, near = self.keep(pts[:, 2], None if thing is None else thing.astype(np.float32))
        floats = pts[:, 8] < 1
        out = pts.copy()
        out[:, 8] *= kept
        shown = out[:, 8] > 0.02
        out, floats, near = out[shown], floats[shown], near[shown]
        near = np.where(floats, 0.5 * near, near)
        rgb = out[:, 3:6]
        y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
        sat = DULL + (VIVID - DULL) * near
        out[:, 3:6] = np.clip(y[:, None] + (rgb - y[:, None]) * sat[:, None], 0, 1)
        return out
