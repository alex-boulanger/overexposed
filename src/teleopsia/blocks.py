"""The past as data: where a thing has been and is no longer, its ghost is drawn as big pixels coloured by its distance
(a few hard bands, near to far, like a false-colour depth map), each band filled with its own sign (a dither made of
glyphs). The palette is the seed's. The blocks are seen from where the video was filmed (they don't turn with the
cloud), change a few times a second, and a block keeps its colour while it lasts."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PALETTES = {  # near → far (RRGGBB)
    "poster": ("FF5A1F", "FF8FB1", "C8F04B", "2E6E73", "8A8F94"),
    "thermal": ("FFF35C", "FF9A1F", "E8336D", "7A2FA8", "1B1B5E"),
    "lidar": ("FF2D2D", "FFD23F", "3DFF8F", "2DB8FF", "3B3BFF"),
    "acid": ("D6FF00", "00F0B5", "FF3DCB", "6A00FF", "1A1A1A"),
    "ink": ("111111", "3C3C3C", "7A7A7A", "B5B5B5", "E6E6E6"),
    "coral": ("FF4F5E", "FFA07A", "FFE3B3", "4FB3A9", "2D3E50"),
}
SIGNS = ("x", "/", "dot", "colon", "plus", "none")  # what fills a band
WEIGHT = 0.25  # how much ghost a cell needs to show (the oldest drop out first, block by block) …
KEEP = 0.5  # … and, once shown, to stay (share of WEIGHT)
TICK = 4  # frames between two looks: the blocks change a few times a second
AHEAD = 0.1  # how much nearer than what is there now a ghost must be: the thing has gone


@dataclass(frozen=True)
class Blocks:
    palette: str = "poster"
    colours: tuple = ()  # BGR, near → far
    signs: tuple = ()  # one per band
    cell: int = 12  # px at 1080

    def describe(self) -> str:
        return f"ghosts: {self.palette} blocks of {self.cell} px, signs {' '.join(self.signs)}"


def draw(rng: np.random.Generator) -> Blocks:
    name = str(rng.choice(list(PALETTES)))
    cols = [tuple(int(h[i:i + 2], 16) for i in (4, 2, 0)) for h in PALETTES[name]]
    if rng.random() < 0.3:
        cols = cols[::-1]  # far is hot
    signs = tuple(str(s) for s in rng.permutation(SIGNS)[: len(cols)])
    return Blocks(name, tuple(cols), signs, int(rng.choice([24, 32, 40, 48])))


def tile(sign: str, n: int) -> np.ndarray:
    """The sign, as a mask of n × n px."""
    t = np.zeros((n, n), np.uint8)
    a, b, k = n // 5, n - 1 - n // 5, max(1, n // 8)
    if sign == "x":
        cv2.line(t, (a, a), (b, b), 1, k)
        cv2.line(t, (a, b), (b, a), 1, k)
    elif sign == "/":
        cv2.line(t, (a, b), (b, a), 1, k)
    elif sign == "dot":
        cv2.circle(t, (n // 2, n // 2), max(1, n // 6), 1, -1)
    elif sign == "colon":
        cv2.circle(t, (n // 3, n // 2), max(1, n // 9), 1, -1)
        cv2.circle(t, (2 * n // 3, n // 2), max(1, n // 9), 1, -1)
    elif sign == "plus":
        cv2.line(t, (n // 2, a), (n // 2, b), 1, k)
        cv2.line(t, (a, n // 2), (b, n // 2), 1, k)
    return t.astype(bool)


class Ghosts:
    def __init__(self, size: tuple[int, int], look: Blocks, near: float, far: float) -> None:
        self.w, self.h = size
        self.look, self.near, self.far = look, near, far
        self.cell = max(4, round(look.cell * min(size) / 1080))
        self.nx, self.ny = -(-self.w // self.cell), -(-self.h // self.cell)
        self.tiles = np.array([tile(s, self.cell) for s in look.signs])
        self.shown = np.zeros((self.h, self.w), bool)
        self.on = np.zeros((self.ny, self.nx), bool)  # the cells shown …
        self.band = np.zeros((self.ny, self.nx), int)  # … and their colour, kept while they last
        self.n = 0
        self.last: np.ndarray | None = None

    def _cells(self, a: np.ndarray) -> np.ndarray:
        pad = np.pad(a, [(0, self.ny * self.cell - self.h), (0, self.nx * self.cell - self.w)] + [(0, 0)] * (a.ndim - 2), mode="edge")
        return pad.reshape(self.ny, self.cell, self.nx, self.cell, *a.shape[2:]).mean((1, 3))

    def draw(self, pic: np.ndarray, data: np.ndarray, now: np.ndarray) -> np.ndarray:
        """`data`: (h, w, 2) the ghosts' weight × distance, and weight; `now`: the distance of what is drawn now (inf:
        nothing). → the picture with the ghosts that are no longer there, as coloured blocks of signs."""
        self.n += 1
        if self.last is None or self.n % TICK == 1 or TICK == 1:
            wz, w = self._cells(data[..., 0]), self._cells(data[..., 1])
            z = wz / np.maximum(w, 1e-6)
            here = self._cells(np.minimum(now, 1e3))
            gone = z < here * (1 - AHEAD)
            n = len(self.look.colours)
            band = np.clip(((z - self.near) / (self.far - self.near) * n).astype(int), 0, n - 1)
            new = (w >= WEIGHT) & gone & ~self.on
            self.band[new] = band[new]  # a block keeps the colour it came with
            self.on = new | self.on & (w >= KEEP * WEIGHT) & gone
            self.last = self.on.copy()
        show, band = self.on, self.band
        big = lambda a: np.repeat(np.repeat(a, self.cell, 0), self.cell, 1)[: self.h, : self.w]  # noqa: E731
        m, b = big(show), big(band)
        if not m.any():
            self.shown = m
            return pic
        cols = np.array(self.look.colours, np.uint8)
        yy, xx = np.indices((self.h, self.w))
        sign = self.tiles[b, yy % self.cell, xx % self.cell]
        ink = (cols * 0.45).astype(np.uint8)  # the sign: the band's colour, darker
        out = pic.copy()
        out[m] = np.where(sign[m][:, None], ink[b[m]], cols[b[m]])
        self.shown = m
        return out
