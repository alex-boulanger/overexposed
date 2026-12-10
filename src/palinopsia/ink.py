"""One reading set as a page over the picture it read. Each thing it names (sure enough, not the whole background)
becomes paper in the shape of its mask, set with what it said of it: its name and score, what it does, what it relates
to. Each string it reads becomes paper set with that string, in quotes. Its scene is the header, its reasoning the
footer. Nothing else: where it names nothing, the picture stays."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from palinopsia.look import Look
from palinopsia.read import Reading, Thing

REF = 1080  # sizes below are px at a 1080 short side
SIZES = (18, 64)  # a thing's type, smallest … largest
BAND = 22  # header and footer type
MARGIN = 28
LEADING = 1.2
SURE = 0.4  # a thing it is less sure of than this stays picture
WIDEST = 0.6  # a thing wider than this share of the picture is a background: it stays picture
SAME = 0.6  # how alike a string it reads must be to one it wrote, to be its own words


@lru_cache(maxsize=128)
def _font(path: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, max(6, px))


def _clean(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum() or c == " ").strip()


def own(read: str, written: list[str]) -> bool:
    """Is a string it read in the picture one of the strings it wrote there?"""
    a = _clean(read)
    return bool(a) and any(SequenceMatcher(None, a, _clean(w)).ratio() >= SAME for w in written if _clean(w))


@dataclass
class Layer:
    rgb: np.ndarray  # (h, w, 3) float32 BGR
    alpha: np.ndarray  # (h, w, 1) float32: paper and type
    type: np.ndarray  # (h, w) float32: the type alone
    written: list[str] = field(default_factory=list)  # every string set
    items: int = 0  # things, strings and band lines set
    _at: np.ndarray | None = None  # flat indices of the pixels it covers

    def over(self, picture: np.ndarray) -> np.ndarray:
        """The page over `picture` (float32 or uint8 BGR) → float32. Only covered pixels are blended."""
        if self._at is None:
            a = self.alpha.reshape(-1)
            self._at = np.flatnonzero(a)
            self._a = a[self._at, None]
            self._pre = self.rgb.reshape(-1, 3)[self._at] * self._a
        out = picture.astype(np.float32)  # a copy
        flat = out.reshape(-1, 3)
        flat[self._at] = flat[self._at] * (1 - self._a) + self._pre
        return out


def wrap(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    chars = max(4, int(width / max(1.0, font.getlength("m"))))
    return [row for line in text.split("\n") for row in textwrap.wrap(line, chars, break_long_words=True) or [""]]


def fit(text: str, path: str, box: tuple[int, int, int, int], s: float) -> tuple[ImageFont.FreeTypeFont, list[str], int]:
    """The largest type (within SIZES) that sets `text` inside `box` → font, rows, line step."""
    w, h = box[2] - box[0], box[3] - box[1]
    lo, hi = round(SIZES[0] * s), max(round(SIZES[0] * s), round(SIZES[1] * s))
    smallest = lo

    def setting(px: int):
        font = _font(path, px)
        return font, wrap(text, font, w), round(px * LEADING)

    best = None
    while lo <= hi:
        px = (lo + hi) // 2
        font, rows, step = setting(px)
        if len(rows) * step <= h and max(font.getlength(r) for r in rows) <= w:
            best, lo = (font, rows, step), px + 1
        else:
            hi = px - 1
    return best or setting(smallest)  # too small a place: the smallest type, cut by it


def _said(t: Thing, r: Reading) -> str:
    """All it said of a thing: name and score, what it does, what it relates to."""
    lines = [f"{t.name} {t.score:.2f}"]
    lines += [action for actor, action in r.events if actor == t.id]
    lines += [f"{pred} {r.names.get(obj, obj)}" for sub, pred, obj in r.relations if sub == t.id and obj != t.id]
    lines += [f"{r.names.get(sub, sub)} {pred} it" for sub, pred, obj in r.relations if obj == t.id and sub != t.id]
    return "\n".join(lines)


def page(r: Reading, look: Look, earlier: list[str] = ()) -> Layer:
    """Reading `r` as a page the size of the picture it read. `earlier`: what the generations before it set: a string
    it reads that is one of them is its own words, read back."""
    w, h = r.size
    s = min(w, h) / REF
    paper, ink = look.rgb("paper"), look.rgb("ink")
    sheet = np.zeros((h, w), np.uint8)  # paper
    type_ = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(type_)
    out = Layer(np.zeros(0), np.zeros(0), np.zeros(0))

    def setin(box, text: str, clip: np.ndarray | None = None) -> None:
        text = look.case(text)
        font, rows, step = fit(text, look.font, box, s)
        x0, y0, x1, _ = box
        layer = Image.new("L", (w, h), 0) if clip is not None else type_
        dd = ImageDraw.Draw(layer) if clip is not None else d
        for i, row in enumerate(rows):
            x = (x0 + x1) / 2 if look.align == "center" else x0
            dd.text((x, y0 + i * step), row, font=font, fill=255, anchor="ma" if look.align == "center" else "la")
        if clip is not None:  # the type only on its own paper
            type_.paste(255, mask=Image.fromarray(np.minimum(np.asarray(layer), clip)))
        out.written.append(text)
        out.items += 1

    full = w * h
    named = [t for t in r.things if t.score >= SURE and t.area <= WIDEST * full]
    for t in sorted(named, key=lambda t: -t.area):  # the biggest first, the smallest on top
        m = np.zeros((h, w), np.uint8)
        if t.polys:
            cv2.fillPoly(m, list(t.polys), 255)
        else:
            m[t.box[1]:t.box[3], t.box[0]:t.box[2]] = 255
        sheet = np.maximum(sheet, m)
        pad = round(6 * s)
        box = (t.box[0] + pad, t.box[1] + pad, t.box[2] - pad, t.box[3] - pad)
        if box[2] - box[0] > 8 and box[3] - box[1] > 8:
            setin(box, _said(t, r), clip=cv2.dilate(m, np.ones((5, 5), np.uint8)))
    for wd in r.text:
        x0, y0, x1, y1 = wd.box
        mine = own(wd.string, list(earlier))
        text = f"“{wd.string}” {wd.score:.2f}" + (" its own words" if mine else "")
        sheet[max(0, y0):y1, max(0, x0):x1] = 255
        d.rectangle(wd.box, fill=0)
        setin(wd.box, text)
    for top, lines in ((True, [f"{k}: {v}" for k, v in r.scene.items()]), (False, r.reasoning)):
        if not lines:
            continue
        px = round(BAND * s)
        font = _font(look.font, px)
        rows = wrap(look.case(" · ".join(lines)), font, w - 2 * MARGIN * s)
        step = round(px * LEADING)
        hh = round(2 * MARGIN * s / 2 + len(rows) * step)
        y = 0 if top else h - hh
        sheet[y:y + hh] = 255
        d.rectangle((0, y, w, y + hh), fill=0)
        for i, row in enumerate(rows):
            d.text((MARGIN * s, y + MARGIN * s / 2 + i * step), row, font=font, fill=255)
            out.items += 1
        out.written += rows
    t = np.asarray(type_, np.float32) / 255
    a = np.maximum(sheet.astype(np.float32) / 255, t)
    rgb = np.empty((h, w, 3), np.float32)
    rgb[:] = np.array(paper[::-1], np.float32)
    rgb = rgb * (1 - t[..., None]) + np.array(ink[::-1], np.float32) * t[..., None]
    out.rgb, out.alpha, out.type = rgb, a[..., None], t
    return out
