"""Low-level drawing primitives (cv2, in place)."""

from __future__ import annotations

import cv2
import numpy as np

from hyperopsia.render.palette import Color

FONT = cv2.FONT_HERSHEY_PLAIN


def text(
    img: np.ndarray, s: str, org: tuple[int, int], color: Color, scale: float,
    bg: Color | None = None, thick: int = 1, pad: int = 2, font: int = FONT,
) -> tuple[int, int]:
    """Draw text with its baseline-left at `org`; returns (w, h) of the chip."""
    (tw, th), base = cv2.getTextSize(s, font, scale, thick)
    x, y = int(org[0]), int(org[1])
    if bg is not None:
        cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), bg, -1)
    cv2.putText(img, s, (x, y), font, scale, color, thick, cv2.LINE_AA)
    return tw + 2 * pad, th + base + 2 * pad


def bracket(img: np.ndarray, x1: float, y1: float, x2: float, y2: float, color: Color, t: int, frac: float = 0.22) -> None:
    """Corner brackets + hairline rectangle."""
    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    lx, ly = max(4, int((x2 - x1) * frac)), max(4, int((y2 - y1) * frac))
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * lx, cy), color, t)
        cv2.line(img, (cx, cy), (cx, cy + dy * ly), color, t)


def cross(img: np.ndarray, x: float, y: float, r: int, color: Color, t: int = 1) -> None:
    x, y = int(x), int(y)
    cv2.line(img, (x - r, y), (x + r, y), color, t)
    cv2.line(img, (x, y - r), (x, y + r), color, t)


def panel(img: np.ndarray, x: int, y: int, w: int, h: int, color: Color, alpha: float = 0.55) -> None:
    """Darken a rectangle (cheap translucent backing)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0, dst=roi)
