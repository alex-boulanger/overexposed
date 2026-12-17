"""How far each pixel is: Depth Anything V2 Small (Apache-2.0, 99 MB ONNX), one frame at a time. It gives relative
inverse depth; it is normalised per frame and smoothed over time, so the cloud doesn't breathe with every frame."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from core.lib.memo import memo

URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
SIDE = 392  # long side the model sees (a multiple of 14; 518, its own, is 1.8 times slower for 4 % of difference)
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
NEAR, FAR = 0.4, 1.0  # what the nearest and the farthest pixels become (inverse of the distance, relative)
SMOOTH = 0.3  # how much of the new frame's range is taken each time
HOLD = 0.5  # how much of the last distances a pixel keeps (the model sees each frame alone: it shimmers)


@lru_cache(maxsize=1)
def _model():
    import onnxruntime as ort

    from core.lib.models import fetch

    return ort.InferenceSession(fetch(URL, "depth_anything_v2_small.onnx"), providers=["CPUExecutionProvider"])


def disparity(img: np.ndarray) -> np.ndarray:
    """BGR → the model's inverse depth, at the image's size (bigger = nearer)."""
    h, w = img.shape[:2]
    k = SIDE / max(h, w)
    sh, sw = max(14, round(h * k / 14) * 14), max(14, round(w * k / 14) * 14)
    x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    m = _model()
    d = memo("depth-v2s", x, lambda: m.run(None, {m.get_inputs()[0].name: x})[0][0])
    return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)


class Depth:
    """Disparity → distance (relative, 1 … 2.5), with the range held steady across frames."""

    def __init__(self) -> None:
        self.range: tuple[float, float] | None = None
        self.last: np.ndarray | None = None

    def __call__(self, img: np.ndarray, cut: bool = False) -> np.ndarray:
        d = disparity(img)
        lo, hi = np.percentile(d, [2, 98])
        if self.range is None or cut:
            self.range = (lo, hi)
        else:
            self.range = tuple(a + SMOOTH * (b - a) for a, b in zip(self.range, (lo, hi)))
        lo, hi = self.range
        near = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
        z = 1 / (NEAR + (FAR - NEAR) * near)  # nearest 1, farthest 1 / NEAR (2.5)
        if self.last is not None and not cut and self.last.shape == z.shape:
            z = HOLD * self.last + (1 - HOLD) * z
        self.last = z
        return z
