"""Feedback loops (M3).

- temporal:   frame[t] = mix(source[t], T(composite[t-1]), α)     video-feedback trails / tunnels
- echo:       analyzers see mix(frame[t], composite[t-1], β)       the machine reads its own HUD
- generation: the glitched output goes back through the whole pipeline (see pipeline.run)
- anchor:     a share of the reframed source is always mixed back in: it never disappears
"""

from __future__ import annotations

import cv2
import numpy as np

from hyperopsia.analyze.base import Obs

MODES = ("zoom", "rotate", "flow", "none")


def transform(img: np.ndarray, mode: str, flow: list[Obs] | None = None) -> np.ndarray:
    """Displace the previous frame before it is fed back."""
    h, w = img.shape[:2]
    if mode == "zoom":
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.03)
    elif mode == "rotate":
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 1.5, 1.01)
    elif mode == "flow" and flow:
        # pull each pixel back along the measured motion: trails follow what really moved
        f = cv2.resize(flow[0].data["field"], (w, h), interpolation=cv2.INTER_LINEAR) * flow[0].data["factor"]
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return cv2.remap(img, gx - f[..., 0], gy - f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        return img
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def mix(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """(1-k)·a + k·b"""
    return a if k <= 0 else cv2.addWeighted(a, 1 - k, b, k, 0)
