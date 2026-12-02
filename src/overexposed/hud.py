"""The Chimera HUD: what the simulated speaker is doing, drawn from its own data.

- a midsagittal vocal tract posed by Chimera's articulators (jaw, tongue body and tip, lips, velum)
- a phone ticker: what was heard (recognised in the real voice) above what Chimera says instead
- pitch: the real voice against Chimera's (measured from its output)
- articulator bars with raw values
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
HEIGHT = 0.17  # share of the frame height the HUD strip takes (pivision keeps its panels out of it)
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


class ChimeraHud:
    def __init__(self, data: HudData, size: tuple[int, int]) -> None:
        self.d = data
        self.w, self.h = size
        self.ph = int(self.h * HEIGHT)  # strip height
        self.y0 = self.h - self.ph
        self.s = self.ph / 360  # line widths
        k = self.w / 1080  # type follows the frame width: readable however short the strip
        self.big, self.small = font(max(12, int(24 * k))), font(max(10, int(14 * k)))
        self.past = WINDOW / 3

    def draw(self, frame: np.ndarray, t: float) -> np.ndarray:
        roi = frame[self.y0:]
        cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0, dst=roi)
        p = max(4, int(self.ph * 0.05))
        top = int(self.ph * 0.2)
        body = self.ph - top - p
        texts: list[tuple[tuple[int, int], str, tuple, ImageFont.ImageFont]] = []
        self._tract(roi, t, p, top, body)
        c2 = 2 * p + body
        c3 = c2 + int((self.w - c2) * 0.6)
        self._ticker(roi, t, c2, top, c3 - c2 - p, int(body * 0.45), texts)
        self._pitch(roi, t, c2, top + int(body * 0.5), c3 - c2 - p, body - int(body * 0.5), texts)
        self._bars(roi, t, c3, top, self.w - c3 - p, body, texts)
        texts.append(((p, int(p * 0.5)), self.d.title, DIM, self.small))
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
