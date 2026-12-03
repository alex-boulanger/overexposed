"""The Chimera HUD: what the simulated speaker is doing, drawn from its own data. Two panels, one shown:

- MOUTH: a midsagittal vocal tract posed by Chimera's articulators (jaw, tongue body and tip, lips, velum),
  and the articulator values
- VOICE: a phone ticker (what was heard in the real voice above what Chimera says instead) and pitch (the
  real voice against Chimera's, measured from its output)
Everything is per-clip normalised (2nd-98th percentile) for drawing; numbers are raw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FG, DIM, ACCENT, WARN, BG = (255, 255, 255), (150, 150, 150), (255, 230, 0), (0, 170, 255), (0, 0, 0)  # BGR
KIND = {"kept": FG, "cipher": ACCENT, "free": WARN}
BARS = ("jaw", "lipAp", "lipProt", "lipWidth", "tbX", "tbY", "ttY", "velum")
_FONTS = ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
WINDOW = 3.0  # s of ticker / pitch shown (1/3 past … 2/3 ahead would spoil; the playhead sits at 2/3)


def font(size: int) -> ImageFont.ImageFont:
    for p in _FONTS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


@dataclass
class Phone:
    t0: float
    t1: float
    heard: str
    spoken: str
    kind: str  # "kept" | "cipher" | "free"


@dataclass
class HudData:
    phones: list[Phone]
    artic_keys: list[str]
    artic: np.ndarray  # (n, k) at `rate`
    f0_you: np.ndarray  # Hz at `rate`, 0 = unvoiced
    f0_voice: np.ndarray
    rate: float
    title: str
    norm: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for j, k in enumerate(self.artic_keys):
            lo, hi = np.percentile(self.artic[:, j], [2, 98]) if len(self.artic) else (0.0, 1.0)
            self.norm[k] = (float(lo), float(hi) if hi > lo + 1e-9 else float(lo) + 1.0)

    def raw(self, key: str, t: float) -> float:
        if key not in self.artic_keys or not len(self.artic):
            return 0.0
        i = min(len(self.artic) - 1, max(0, int(round(t * self.rate))))
        return float(self.artic[i, self.artic_keys.index(key)])

    def unit(self, key: str, t: float) -> float:
        lo, hi = self.norm.get(key, (0.0, 1.0))
        return float(np.clip((self.raw(key, t) - lo) / (hi - lo), 0, 1))


PARTS = ("mouth", "voice")  # mouth: vocal tract + articulator values; voice: heard/spoken IPA + pitch
CORNERS = ("tl", "tr", "bl", "br")
BOX_W, BOX_H = 0.38, 0.2  # of the frame: a corner box, clear of the middle (like hyperopsia's panels)
MARGIN = 0.035  # of the frame width


class ChimeraHud:
    """One boxed panel in a corner, like hyperopsia's: `mouth` or `voice` (seeded, with the corner)."""

    def __init__(self, data: HudData, size: tuple[int, int], rng: np.random.Generator | None = None,
                 part: str | None = None, corner: str | None = None) -> None:
        rng = rng if rng is not None else np.random.default_rng(0)
        self.d = data
        self.w, self.h = size
        self.part = part or str(rng.choice(PARTS))
        self.corner = corner or str(rng.choice(CORNERS))
        self.bw, self.bh = int(self.w * BOX_W), int(self.h * BOX_H)
        m = int(self.w * MARGIN)
        self.x0 = m if self.corner[1] == "l" else self.w - m - self.bw
        self.y0 = m if self.corner[0] == "t" else self.h - m - self.bh
        self.s = self.bh / 300  # line widths
        k = self.w / 1080
        self.big, self.small = font(max(12, int(24 * k))), font(max(10, int(14 * k)))
        self.past = WINDOW / 3

    @property
    def rect(self) -> tuple[float, float, float, float]:
        """x, y, w, h as shares of the frame (hyperopsia keeps out of it)."""
        return self.x0 / self.w, self.y0 / self.h, self.bw / self.w, self.bh / self.h

    def layer(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """The HUD alone → (premultiplied BGR, alpha): drawn on black and on white, the difference is the matte
        (for a tool that composites it itself, e.g. hyperopsia over its own HUD)."""
        black = np.zeros((self.h, self.w, 3), np.uint8)
        white = np.full((self.h, self.w, 3), 255, np.uint8)
        self.draw(black, t)
        self.draw(white, t)
        alpha = np.clip(255 - (white.astype(np.int16) - black).mean(axis=2), 0, 255).astype(np.uint8)
        return black, alpha

    def draw(self, frame: np.ndarray, t: float) -> np.ndarray:
        roi = frame[self.y0:self.y0 + self.bh, self.x0:self.x0 + self.bw]
        cv2.addWeighted(roi, 0.3, np.zeros_like(roi), 0.7, 0, dst=roi)
        cv2.rectangle(roi, (0, 0), (self.bw - 1, self.bh - 1), (90, 90, 90), 1)
        p = max(6, int(self.bh * 0.05))
        top = p + self.small.size + p
        body = self.bh - top - p
        texts: list[tuple[tuple[int, int], str, tuple, ImageFont.ImageFont]] = []
        texts.append(((p, p), f"{self.d.title}  ·  {self.part.upper()}", DIM, self.small))
        if self.part == "mouth":
            side = min(body, int(self.bw * 0.45))
            self._tract(roi, t, p, top, side)
            bx = 2 * p + side
            self._bars(roi, t, bx, top, self.bw - bx - p, body, texts)
        else:
            tick = int(body * 0.42)
            self._ticker(roi, t, p, top + self.small.size, self.bw - 2 * p, tick - self.small.size, texts)
            self._pitch(roi, t, p, top + tick + p, self.bw - 2 * p, body - tick - p, texts)
        self._text(roi, texts)
        return frame

    # midsagittal: lips on the right, larynx bottom-left; every moving part is an articulator value
    def _tract(self, img: np.ndarray, t: float, x: int, y: int, side: int) -> None:
        u = lambda k: self.d.unit(k, t)  # noqa: E731
        lw = max(1, int(2 * self.s))
        P = lambda px, py: (int(x + px * side), int(y + py * side))  # noqa: E731
        cv2.ellipse(img, P(0.5, 0.42), (int(0.36 * side), int(0.26 * side)), 0, 180, 360, DIM, lw, cv2.LINE_AA)  # palate
        vel = u("velum")
        cv2.line(img, P(0.16, 0.42), P(0.12 - 0.05 * vel, 0.5 + 0.08 * vel), ACCENT, lw, cv2.LINE_AA)  # velum lowers
        cv2.line(img, P(0.08, 0.5), P(0.08, 0.98), DIM, lw, cv2.LINE_AA)  # pharynx wall
        ang = np.deg2rad(4 + 22 * u("jaw"))  # the jaw swings open
        hinge = np.array([0.16, 0.55])
        tip = hinge + 0.66 * np.array([np.cos(ang), np.sin(ang)])
        cv2.line(img, P(*hinge), P(*tip), FG, lw, cv2.LINE_AA)
        cx, cy = 0.3 + 0.3 * u("tbX"), 0.75 - 0.25 * u("tbY")  # tongue body rides on the jaw
        cy += 0.12 * u("jaw")
        cv2.circle(img, P(cx, cy), int(0.14 * side), ACCENT, lw, cv2.LINE_AA)
        tx, ty = 0.62 + 0.14 * u("ttX"), 0.66 - 0.2 * u("ttY") + 0.1 * u("jaw")
        cv2.line(img, P(cx + 0.12, cy - 0.04), P(tx, ty), ACCENT, lw, cv2.LINE_AA)
        cv2.circle(img, P(tx, ty), max(2, int(4 * self.s)), ACCENT, -1, cv2.LINE_AA)
        ap, prot = 0.03 + 0.16 * u("lipAp"), 0.07 * u("lipProt")  # lips part and push forward
        lx = 0.86 + prot
        upper, lower = 0.47 - ap / 2, 0.47 + ap / 2 + 0.08 * u("jaw")
        cv2.line(img, P(0.8, 0.4), P(lx, upper), FG, lw * 2, cv2.LINE_AA)
        cv2.line(img, P(*tip), P(lx, lower), FG, lw * 2, cv2.LINE_AA)

    def _ticker(self, img: np.ndarray, t: float, x: int, y: int, w: int, h: int, texts: list) -> None:
        """Even slots around a fixed playhead: the phone being said in the middle, said ones left, coming right."""
        ph = self.d.phones
        cur = max((i for i, p in enumerate(ph) if p.t0 <= t), default=-1)
        talking = cur >= 0 and t < ph[cur].t1
        slot = int(self.big.size * 1.5)
        mid = x + w // 2
        cv2.line(img, (mid + slot // 2 - 2, y - 4), (mid + slot // 2 - 2, y + h), ACCENT, 1)
        for i in range(cur - w // (2 * slot), cur + w // (2 * slot) + 1):
            if not 0 <= i < len(ph):
                continue
            px = mid + (i - cur) * slot
            p = ph[i]
            live = i == cur and talking
            past = i <= cur
            texts.append(((px, y), p.heard, FG if live else DIM, self.small))
            texts.append(((px, y + self.small.size + 4), p.spoken, KIND[p.kind] if live else (DIM if past else (70, 70, 70)),
                          self.big))
        texts.append(((x + w - 9 * self.small.size, y - self.small.size - 2), "heard / spoken", DIM, self.small))

    def _pitch(self, img: np.ndarray, t: float, x: int, y: int, w: int, h: int, texts: list) -> None:
        r = self.d.rate
        i0, i1 = int((t - self.past) * r), int((t - self.past + WINDOW) * r)
        both = np.concatenate([self.d.f0_you, self.d.f0_voice])
        voiced = both[both > 0]
        lo, hi = (np.percentile(voiced, [2, 98]) if len(voiced) else (80.0, 300.0))
        lo, hi = float(lo) * 0.9, float(hi) * 1.1
        cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), 1)
        for track, col in ((self.d.f0_you, DIM), (self.d.f0_voice, ACCENT)):
            pts = []
            for i in range(max(i0, 0), min(i1, len(track))):
                f = track[i]
                if f <= 0:
                    if len(pts) > 1:
                        cv2.polylines(img, [np.array(pts, np.int32)], False, col, max(1, int(2 * self.s)), cv2.LINE_AA)
                    pts = []
                    continue
                px = x + (i - i0) / (i1 - i0) * w
                py = y + h - (np.log(f) - np.log(lo)) / (np.log(hi) - np.log(lo)) * h
                pts.append((int(px), int(np.clip(py, y, y + h))))
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, col, max(1, int(2 * self.s)), cv2.LINE_AA)
        head = x + int(self.past / WINDOW * w)
        cv2.line(img, (head, y), (head, y + h), ACCENT, 1)
        now = lambda a: a[min(len(a) - 1, int(t * r))] if len(a) else 0  # noqa: E731
        texts.append(((x + 4, y + 2), f"you {now(self.d.f0_you):5.0f} Hz", DIM, self.small))
        texts.append(((x + 4, y + 4 + self.small.size), f"chimera {now(self.d.f0_voice):5.0f} Hz", ACCENT, self.small))

    def _bars(self, img: np.ndarray, t: float, x: int, y: int, w: int, h: int, texts: list) -> None:
        row = h / len(BARS)
        label = int(w * 0.5)
        for j, k in enumerate(BARS):
            yy = int(y + j * row)
            bh = max(2, int(row * 0.45))
            cv2.rectangle(img, (x + label, yy + int(row * 0.3)), (x + w, yy + int(row * 0.3) + bh), (60, 60, 60), 1)
            cv2.rectangle(img, (x + label, yy + int(row * 0.3)), (x + label + int((w - label) * self.d.unit(k, t)),
                                                                   yy + int(row * 0.3) + bh), ACCENT, -1)
            texts.append(((x, yy), f"{k} {self.d.raw(k, t):.2f}", DIM, self.small))

    @staticmethod
    def _text(img: np.ndarray, texts: list) -> None:
        if not texts:
            return
        pil = Image.fromarray(img[..., ::-1])
        dr = ImageDraw.Draw(pil)
        for (x, y), s, col, f in texts:
            dr.text((x, y), s, fill=col[::-1], font=f)
        img[:] = np.asarray(pil)[..., ::-1]
