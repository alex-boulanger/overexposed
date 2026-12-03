"""A few things of the video, at their measured place (x, y in output pixels), named by what the machine sees there in
the picture it has made: where the video is intact, their own name; where it is eaten, whatever it has become."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paraphasia.grid import FIRA, FONTS
from paraphasia.see import Region

COLOURS = {"orange": "FF4F00", "blue": "0026FF", "red": "FF1020", "yellow": "FFE600", "green": "00F060", "magenta": "FF00B8"}
STYLES = {"axes": 0.5, "box": 0.5}  # two lines across the frame that meet on the thing / its bounding box
OVER = 0.5  # share of a thing the machine must see something on, in the picture it made, to name it that …
RENAME = 0.45  # … and how sure it must be: this, and at least as sure as of the real name
REAL = 0.5  # how sure of a thing in the video the machine must be to mark it
MOST = 3  # things marked at once
STAY = 0.8  # s a word stays once the machine has lost its thing
WAIT = 0.5  # s between two new words
DEAD = 0.015  # share of the frame a thing must move for its mark to follow
SOFT = 0.3  # s: a mark drifts after its thing …
FAST = 0.6  # … at most so many frame widths a second
BIGGEST = 0.6  # share of the frame above which a thing is a background
SMALL, LARGE = 30, 120  # px at 1080: a word's height, by the size of its thing


def bgr(name: str) -> tuple[int, int, int]:
    """A colour's name, or RRGGBB → BGR."""
    h = COLOURS.get(name, name).lstrip("#")
    try:
        if len(h) != 6:
            raise ValueError
        return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))
    except ValueError:
        raise ValueError(f"colour must be RRGGBB or one of {', '.join(COLOURS)}") from None


def rename(things: list[Region], seen: list[Region]) -> list[Region]:
    """Things found in the video, each named by what the machine sees most of it as in the picture it made (or by
    its own name, if it sees nothing there)."""
    out = []
    for r in things:
        if r.conf < REAL:
            continue
        m = r.mask
        best, name = OVER * max(1, m.sum()), None
        for s in seen:
            n = s.mask
            if n.shape != m.shape:
                n = cv2.resize(n.astype(np.uint8), m.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            if n.mean() > BIGGEST or n.sum() > 4 * m.sum():  # a scene, or something much bigger: not a name for it
                continue
            share = (m & n).sum()
            if share > best and s.conf >= max(RENAME, r.conf):
                best, name = share, s
        out.append(replace(r, word=name.word, conf=name.conf) if name else r)
    return out


@lru_cache(maxsize=64)
def _font(size: int) -> ImageFont.FreeTypeFont:
    path = FIRA / "FiraCode-Bold.ttf"
    if path.exists():
        return ImageFont.truetype(str(path), size)
    p, i = next((p, i) for p, i in FONTS if Path(p).exists())
    return ImageFont.truetype(p, size, index=i)


@dataclass
class Mark:
    word: str
    conf: float
    box: np.ndarray  # x0 y0 x1 y1 (output px)
    centre: np.ndarray
    born: float = 0.0
    to: np.ndarray | None = None  # where it drifts to (box, centre)
    size: float = 0.0  # px of the word, set once
    on: bool | None = None  # its plate is black (it was put where all is burnt): decided once per place


class Marker:
    def __init__(self, size: tuple[int, int], colour: tuple[int, int, int], style: str) -> None:
        self.w, self.h = size
        self.k = min(size) / 1080
        self.colour, self.style = colour, style
        self.light = np.array(colour) @ (0.114, 0.587, 0.299)
        self.marks: dict[int, Mark] = {}
        self.t, self.last = 0.0, -9.0
        self.plates = np.zeros((self.h, self.w), bool)  # where words are written

    def see(self, regions: list[Region], dt: float) -> None:
        """The surest things (with some size). A mark drifts after its thing, and new ones come one
        at a time."""
        self.t += dt
        good = {}
        for r in regions:
            m = r.mask
            if 0.002 < m.mean() < BIGGEST:
                good[r.id] = (r, m)
        for i in list(self.marks):
            m = self.marks[i]
            if i in good:
                m.born = self.t  # (last seen)
                m.word, m.conf = good[i][0].word.lower(), good[i][0].conf  # it may become something else
                to = self._place(good[i][1])
                if np.abs(to - m.to).max() > DEAD * max(self.w, self.h):
                    m.to = to
            elif self.t - m.born > STAY:
                del self.marks[i]
        a, most = 1 - np.exp(-dt / SOFT), FAST * self.w * dt
        for m in self.marks.values():
            m.box = m.box + np.clip(a * (m.to[:4] - m.box), -most, most)
            m.centre = m.centre + np.clip(a * (m.to[4:] - m.centre), -most, most)
        rank = sorted((i for i in good if i not in self.marks), key=lambda i: -(good[i][0].conf * good[i][1].mean() ** 0.25))
        for i in rank:
            if len(self.marks) >= MOST or (self.marks and self.t - self.last < WAIT):
                break
            r, m = good[i]
            to = self._place(m)
            area = max(0.0, (to[2] - to[0]) * (to[3] - to[1])) / (self.w * self.h)
            size = float(np.clip(SMALL + 110 * np.sqrt(area), SMALL, LARGE)) * self.k
            self.marks[i] = Mark(r.word.lower(), r.conf, to[:4].copy(), to[4:].copy(), self.t, to, size)
            self.last = self.t

    def _place(self, m: np.ndarray) -> np.ndarray:
        """x0 y0 x1 y1, then the centre, in output px."""
        sx, sy = self.w / m.shape[1], self.h / m.shape[0]
        ys, xs = np.where(m)
        return np.array([xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy, xs.mean() * sx, ys.mean() * sy])

    def draw(self, img: np.ndarray) -> np.ndarray:
        """Everything in the one colour; over the colour itself, in black."""
        mask = Image.new("L", (self.w, self.h))  # what is drawn …
        plate = Image.new("L", (self.w, self.h))  # … and the plates behind the words
        d, dp = ImageDraw.Draw(mask), ImageDraw.Draw(plate)
        line, small = max(1, round(3 * self.k)), _font(max(8, round(26 * self.k)))
        placed: list[tuple[int, int, int, int]] = []
        whose: list[Mark] = []
        order = list(self.marks.values())  # oldest first: a newcomer never pushes it
        for m in order:
            x, y = int(m.centre[0]), int(m.centre[1])
            x0, y0, x1, y1 = (int(v) for v in m.box)
            if self.style == "axes":
                d.line([(x, 0), (x, self.h)], 255, line)
                d.line([(0, y), (self.w, y)], 255, line)
            else:
                d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=255, width=line)
        for m in order:
            x, y = int(m.centre[0]), int(m.centre[1])
            x0, y0, x1, y1 = (int(v) for v in m.box)
            font = _font(max(8, int(m.size)))
            while font.getlength(m.word) > 0.8 * self.w and font.size > 10:
                font = _font(int(font.size * 0.85))
            data = f"x {x:04d}  y {y:04d}  {m.conf:.2f}"
            pad = max(2, round(8 * self.k))
            asc, desc = font.getmetrics()
            bw = int(max(font.getlength(m.word), small.getlength(data))) + 2 * pad
            bh = asc + desc + small.size + 3 * pad
            left, top = (x, y) if self.style == "axes" else (x0, y0)
            left, top = int(np.clip(left, 0, max(0, self.w - bw))), int(np.clip(top, 0, max(0, self.h - bh)))
            for _ in range(len(placed) + 1):  # below what is already written
                hit = next((b for b in placed if left < b[2] and left + bw > b[0] and top < b[3] and top + bh > b[1]), None)
                if hit is None:
                    break
                top = hit[3] + pad
            if top + bh > self.h:
                continue
            placed.append((left, top, left + bw, top + bh))
            whose.append(m)
            dp.rectangle([left, top, left + bw - 1, top + bh - 1], fill=255)
            d.rectangle([left, top, left + bw - 1, top + bh - 1], fill=0)
            d.text((left + pad, top + pad), m.word, fill=255, font=font)
            d.text((left + pad, top + asc + desc + 2 * pad), data, fill=255, font=small)
        out = img.copy()
        ink, p = np.asarray(mask) > 127, np.asarray(plate) > 0
        c = np.array(self.colour)
        burnt = cv2.blur((np.abs(img.astype(int) - c).max(2) < 40).astype(np.float32), (9, 9)) > 0.5
        out[ink & ~p] = np.where(burnt[ink & ~p][:, None], 0, c)
        # a plate is the colour, its words black; where all is burnt already, black with words in the colour (a dark colour: white words)
        self.plates = p
        for (l, t, r, b), m in zip(placed, whose):
            at = (slice(t, b), slice(l, r))
            m.on = bool(burnt[at].mean() > 0.4) if m.on is None else m.on
            on = m.on
            dark = self.light <= 70  # black on it, or it on black, would be lost
            back, fore = ((0, 0, 0), (255, 255, 255) if dark else self.colour) if on else (self.colour, (255, 255, 255) if dark else (0, 0, 0))
            out[at] = np.where(ink[at][..., None], fore, back)
        return out
