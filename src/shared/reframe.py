"""Force any source into a fixed canvas: Instagram reel 9:16 (the default everywhere) / post 4:5, or any W:H ratio."""

from __future__ import annotations

from enum import Enum

import cv2
import numpy as np


class Format(str, Enum):
    reel = "reel"  # 1080x1920, 9:16
    post = "post"  # 1080x1350, 4:5


FORMAT_SIZE: dict[Format, tuple[int, int]] = {
    Format.reel: (1080, 1920),
    Format.post: (1080, 1350),
}


class ReframeMode(str, Enum):
    crop = "crop"  # fill the canvas, crop around a (smoothed) focus point
    blurfill = "blurfill"  # whole source on top of a blurred, zoomed copy of itself


SHORT_SIDE = 1080
MAX_RATIO = 4.0


def parse_ratio(s: str) -> tuple[int, int]:
    """'16:9' → (16, 9)."""
    try:
        w, h = (int(v) for v in s.replace("x", ":").replace("/", ":").split(":"))
    except ValueError:
        raise ValueError(f"ratio must look like W:H (e.g. 9:16, 1:1), got '{s}'") from None
    if w <= 0 or h <= 0 or max(w / h, h / w) > MAX_RATIO:
        raise ValueError(f"ratio {s} out of range (between 1:{MAX_RATIO:.0f} and {MAX_RATIO:.0f}:1)")
    return w, h


def output_size(fmt: Format, scale: float = 1.0, ratio: str | None = None) -> tuple[int, int]:
    """Preset format, or `ratio` with a 1080 px short side."""
    if ratio:
        rw, rh = parse_ratio(ratio)
        w, h = (SHORT_SIDE, SHORT_SIDE * rh / rw) if rw <= rh else (SHORT_SIDE * rw / rh, SHORT_SIDE)
    else:
        w, h = FORMAT_SIZE[fmt]
    return int(w * scale) // 2 * 2, int(h * scale) // 2 * 2  # yuv420p needs even dims


class Reframer:
    def __init__(
        self,
        src_size: tuple[int, int],
        out_size: tuple[int, int],
        mode: ReframeMode = ReframeMode.crop,
        smoothing: float = 0.92,
    ) -> None:
        self.src_w, self.src_h = src_size
        self.out_w, self.out_h = out_size
        self.mode = mode
        self.smoothing = smoothing
        target = self.out_w / self.out_h
        if self.src_w / self.src_h > target:  # source wider → crop width
            self.crop_w, self.crop_h = round(self.src_h * target), self.src_h
        else:  # source taller → crop height
            self.crop_w, self.crop_h = self.src_w, round(self.src_w / target)
        self._focus = np.array([self.src_w / 2, self.src_h / 2], dtype=np.float64)
        self.last_crop: tuple[int, int, int, int] = (0, 0, self.crop_w, self.crop_h)

    def __call__(self, frame: np.ndarray, focus: tuple[float, float] | None = None) -> np.ndarray:
        """`focus` is an (x, y) point in source pixels the crop should follow (e.g. a detection)."""
        if self.mode is ReframeMode.blurfill:
            return self._blurfill(frame)
        return self._crop(frame, focus)

    def out_to_src(self, x: float, y: float) -> tuple[float, float] | None:
        """Map an output-frame point back to source pixels (crop mode only)."""
        if self.mode is not ReframeMode.crop:
            return None
        cx, cy, cw, ch = self.last_crop
        return cx + x * cw / self.out_w, cy + y * ch / self.out_h

    def _crop(self, frame: np.ndarray, focus: tuple[float, float] | None) -> np.ndarray:
        if focus is not None:
            self._focus = self.smoothing * self._focus + (1 - self.smoothing) * np.asarray(focus)
        cx, cy = self._focus
        x = int(np.clip(cx - self.crop_w / 2, 0, self.src_w - self.crop_w))
        y = int(np.clip(cy - self.crop_h / 2, 0, self.src_h - self.crop_h))
        self.last_crop = (x, y, self.crop_w, self.crop_h)
        roi = frame[y : y + self.crop_h, x : x + self.crop_w]
        return _resize(roi, self.out_w, self.out_h)

    def _blurfill(self, frame: np.ndarray) -> np.ndarray:
        # background: cover-fit, blurred, darkened
        x0 = (self.src_w - self.crop_w) // 2
        y0 = (self.src_h - self.crop_h) // 2
        # blur at 1/8 res then upscale: ~100x cheaper than a full-res large-sigma blur
        sw, sh = max(1, self.out_w // 8), max(1, self.out_h // 8)
        small = _resize(frame[y0 : y0 + self.crop_h, x0 : x0 + self.crop_w], sw, sh)
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=sw / 25)
        bg = cv2.resize(cv2.convertScaleAbs(small, alpha=0.55), (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
        # foreground: contain-fit, centered
        scale = min(self.out_w / self.src_w, self.out_h / self.src_h)
        fw, fh = max(1, round(self.src_w * scale)), max(1, round(self.src_h * scale))
        fg = _resize(frame, fw, fh)
        ox, oy = (self.out_w - fw) // 2, (self.out_h - fh) // 2
        bg[oy : oy + fh, ox : ox + fw] = fg
        self.last_crop = (0, 0, self.src_w, self.src_h)
        return bg


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    if img.shape[1] == w and img.shape[0] == h:
        return img
    interp = cv2.INTER_AREA if img.shape[1] > w else cv2.INTER_CUBIC
    return cv2.resize(img, (w, h), interpolation=interp)
