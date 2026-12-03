"""The wake: only what moves writes. Where a thing has been and is no longer, its last pixels stay (1), sorted by
brightness along the line it moved on, in streaks as long as it was fast (2), and pushed on by the motion around them
for as long as it lasts (3: datamosh). The longer a wake stays the more it is exposed, until it is the one colour; then
it goes, the oldest end first. Nothing moves, nothing happens. The camera's own motion is taken out; a cut leaves the
old wakes standing over the new scene."""

from __future__ import annotations

import cv2
import numpy as np

from autophagia.look import GREY, LUMA, Look, seen

SMALL = 4  # motion is measured at 1/SMALL
SPEED = 0.06  # frame widths per second from which something moves (lower when it is loud)
MOST = 0.06  # share of the frame that may write at once: the fastest
CUT = 35.0  # mean grey change that is a cut
AGAINST = 12.0  # how much a thing differs from what is usually there
GONE = 16.0  # how much the video must differ from when a wake was left: the thing is no longer there
STREAK = 0.8  # s of motion a streak is as long as …
SHORTEST, LONGEST = 24, 0.7  # … but at least so many px, at most this share of the frame
PUSH = 0.05  # how far around a moving thing (share of the frame width) its motion pushes the wakes …
CARRY = 0.35  # … and how much of it (all of it: the wake would stick to the thing)
TICK = 2  # frames between two sorts (a sorted wake is left as it is: sorting again changes nothing)
BINS = 8  # directions a streak can take (and their opposites)


class Wake:
    def __init__(self, size: tuple[int, int], fps: float, look: Look, rng: np.random.Generator, burn: float, life: float) -> None:
        self.w, self.h = size
        self.fps, self.look, self.rng, self.burn, self.life = fps, look, rng, burn, life
        z = (self.h, self.w)
        self.held = np.zeros((*z, 3), np.float32)  # the light of the wakes
        self.age = np.full(z, np.inf, np.float32)  # s since a pixel was left
        self.bin = np.zeros(z, np.int8)  # the direction it was moving in …
        self.sign = np.ones(z, np.int8)  # … which way along it …
        self.long = np.full(z, float(SHORTEST), np.float32)  # … and how long its streak is (px)
        self.was = np.zeros((self.h // SMALL, self.w // SMALL), np.float32)  # the video when it was left
        self.prev: np.ndarray | None = None
        self.usual: np.ndarray | None = None  # what is usually there (a slow average of the video)
        self.n = 0
        self.shown = np.zeros(z, bool)
        self.moving = np.zeros(z, bool)
        self.lines = self.rng.random(4096).astype(np.float32)  # where along each line the streaks break

    def _motion(self, src: np.ndarray, loud: float):
        g = cv2.resize(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY), (self.w // SMALL, self.h // SMALL), interpolation=cv2.INTER_AREA)
        obj, moving, cut = np.zeros((*g.shape, 2), np.float32), np.zeros(g.shape, bool), False
        if self.prev is not None:
            cut = float(np.abs(g.astype(np.float32) - self.prev).mean()) >= CUT
            if not cut:
                f = cv2.calcOpticalFlowFarneback(self.prev.astype(np.uint8), g, None, 0.5, 3, 11, 3, 5, 1.2, 0)
                obj = f - np.median(f.reshape(-1, 2), 0)  # what the camera did, taken out
                v = cv2.GaussianBlur(np.hypot(obj[..., 0], obj[..., 1]), (0, 0), 1.5) * self.fps / g.shape[1]
                least = SPEED * (1.3 - 0.7 * loud)
                moving = v > max(least, float(np.quantile(v, 1 - MOST)))
                moving = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        g = g.astype(np.float32)
        if self.usual is None or cut:
            self.usual = g.copy()
        thing = np.abs(g - self.usual) > AGAINST
        thing = cv2.morphologyEx(thing.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        self.usual += (g - self.usual) * np.where(moving, 1 / 8, 1.0) / self.fps  # 1 s where still, 8 s where it moves
        self.prev = g
        return g, obj, moving & thing, cut

    def _big(self, a: np.ndarray, how=cv2.INTER_NEAREST) -> np.ndarray:
        return cv2.resize(a, (self.w, self.h), interpolation=how)

    def _push(self, obj: np.ndarray, moving: np.ndarray) -> None:
        """(3) The motion around a moving thing carries the wakes on."""
        m = moving.astype(np.float32)
        s = PUSH * self.w / SMALL
        spread = cv2.GaussianBlur(m, (0, 0), s)
        if spread.max() < 1e-3:
            return
        f = cv2.GaussianBlur(obj * m[..., None], (0, 0), s) / (spread[..., None] + 1e-6)
        f *= CARRY * np.clip(spread / 0.08, 0, 1)[..., None]
        if np.abs(f).max() < 0.05:
            return
        F = self._big(f, cv2.INTER_LINEAR) * SMALL
        yy, xx = np.indices((self.h, self.w), dtype=np.float32)
        mx, my = xx - F[..., 0], yy - F[..., 1]
        r = lambda a: cv2.remap(a, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)  # noqa: E731
        self.held = r(self.held)
        self.age = cv2.remap(self.age, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1e9)
        self.bin, self.sign = r(self.bin), r(self.sign)
        self.long = r(self.long)

    def _leave(self, light: np.ndarray, grey: np.ndarray, obj: np.ndarray, moving: np.ndarray) -> None:
        """(1) What moves is left behind as it is now, with the direction and speed it has."""
        m = self._big(moving.astype(np.uint8)) > 0
        self.moving = m
        if not m.any():
            return
        o = cv2.GaussianBlur(obj, (0, 0), 1.5)
        ang = np.arctan2(o[..., 1], o[..., 0])
        b = np.round(np.mod(ang, np.pi) / np.pi * BINS).astype(int) % BINS
        th = b * np.pi / BINS
        sign = np.where(o[..., 0] * np.cos(th) + o[..., 1] * np.sin(th) >= 0, 1, -1)
        px = np.hypot(o[..., 0], o[..., 1]) * SMALL * self.fps * STREAK
        long = np.clip(px, SHORTEST * self.w / 1080, LONGEST * max(self.w, self.h))
        self.held[m] = light[m]
        self.age[m] = 0
        self.bin[m] = self._big(b.astype(np.int8))[m]
        self.sign[m] = self._big(sign.astype(np.int8))[m]
        self.long[m] = self._big(long.astype(np.float32))[m]
        self.was[moving] = grey[moving]

    def _sort(self, m: np.ndarray) -> None:
        """(2) Along the line each pixel moved on: runs as long as its streak, sorted by brightness, the bright end
        ahead (or behind, by seed). The same pixels, in another order."""
        ys, xs = np.nonzero(m)
        if not len(ys):
            return
        lum = self.held[ys, xs] @ LUMA * GREY
        lo, hi = self.look.band
        ok = (lum >= lo) & (lum <= hi)
        ys, xs, lum = ys[ok], xs[ok], lum[ok]
        if len(ys) < 2:
            return
        b, s, long = self.bin[ys, xs].astype(np.int64), self.sign[ys, xs].astype(np.int64), self.long[ys, xs]
        th = b * np.pi / BINS
        c, sn = np.cos(th), np.sin(th)
        pos = xs * c + ys * sn
        line = np.round(ys * c - xs * sn).astype(np.int64)
        order = np.lexsort((pos, line, s, b))
        b, s, line, pos, long = b[order], s[order], line[order], pos[order], long[order]
        q = np.floor((pos + self.lines[line % len(self.lines)] * long) / long)
        start = np.ones(len(order), bool)
        start[1:] = (b[1:] != b[:-1]) | (s[1:] != s[:-1]) | (line[1:] != line[:-1]) | (pos[1:] - pos[:-1] > 1.6) | (q[1:] != q[:-1])
        run = np.cumsum(start)
        ahead = 1 if self.look.down else -1
        key = lum[order] * s * ahead  # bright ahead of the motion (or behind)
        o2 = np.lexsort((key, run))
        Y, X = ys[order], xs[order]
        self.held[Y, X] = self.held[Y[o2], X[o2]]

    def step(self, src: np.ndarray, live: np.ndarray, loud: float = 0.5) -> np.ndarray:
        """`src`: the video frame, `live`: the picture as shown without wakes (both output size). → the picture."""
        grey, obj, moving, cut = self._motion(src, loud)
        self.n += 1
        self.age += 1 / self.fps
        if not cut:
            self._push(obj, moving)
        self._leave(live.astype(np.float32) / GREY, grey, obj, moving)
        gone = cv2.GaussianBlur(np.abs(grey - self.was), (0, 0), 1.5) > GONE
        show = (self.age < self.life) & ~self.moving & (self._big(gone.astype(np.uint8)) > 0)
        if self.n % TICK == 0:
            self._sort(show)
        self.shown = show
        if not show.any():
            return live
        lit = self.held[show] * (2 ** (self.age[show] / self.burn))[:, None]
        out = live.copy()
        out[show] = seen(lit[None], self.look)[0]
        return out
