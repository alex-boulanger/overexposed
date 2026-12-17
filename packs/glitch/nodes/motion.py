"""How much moves, frame by frame: what decides where a datamosh breaks."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from core.lib.media import read_frames

from .plan import Signals

REFERENCE = 1080  # flow is counted in px of a 1080 px short side, so a draft and an export break at the same frames


def measure(src: Path, size: tuple[int, int], fps: float, frames: int) -> Signals:
    w, h = size
    small = (max(16, w // 6), max(16, h // 6))
    factor = REFERENCE / min(small)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    sig, prev = Signals(), None
    with closing(read_frames(src, width=small[0], height=small[1], fps=fps, duration=frames / fps + 1, tolerant=True)) as it:
        for _ in range(frames):
            img = next(it, None)
            if img is None:
                sig.add(0.0, 1, 0)
                continue
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mean = 0.0
            if prev is not None:
                mean = float(np.linalg.norm(dis.calc(prev, g, None), axis=2).mean() * factor)
            prev = g
            sig.add(mean, 1 + int(mean > 1), 0)
    return sig
