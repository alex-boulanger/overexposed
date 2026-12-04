"""The things in the frame (people, cars, bikes, …) as a soft mask: YOLO instance segmentation, as hyperopsia's.

What the model outlines is kept whole in the cloud, however far it is; the mask is held a little (it doesn't flicker
when the model hesitates for a frame) and its edge is soft by a few pixels, no more: the outline is the model's."""

from __future__ import annotations

import cv2
import numpy as np

MODEL = "yolo26n-seg.pt"
LOOK = 640  # px, the long side the model sees
SURE = 0.3
HOLD = 0.5  # share of the previous mask kept (the rest: the new one)
SOFT = 3  # px (at 1080): the outline's soft edge


class Things:
    def __init__(self, size: tuple[int, int]) -> None:
        from hyperopsia.analyze.yolo import _load

        self.w, self.h = size
        self.model = _load(MODEL)
        self.mask = np.zeros((self.h, self.w), np.float32)
        self.names: list[str] = []

    def __call__(self, img: np.ndarray, cut: bool = False) -> np.ndarray:
        """Frame (BGR, output size) → (h, w) 0..1: how much each pixel is a thing."""
        k = LOOK / max(self.w, self.h)
        small = cv2.resize(img, (round(self.w * k), round(self.h * k)), interpolation=cv2.INTER_AREA)
        r = self.model.predict(small, imgsz=LOOK, conf=SURE, device="cpu", verbose=False)[0]
        new = np.zeros((self.h, self.w), np.uint8)
        self.names = []
        if r.masks is not None:
            for poly, c in zip(r.masks.xy, r.boxes.cls.cpu().numpy().astype(int)):
                if len(poly) >= 3:
                    cv2.fillPoly(new, [np.round(poly / k).astype(np.int32)], 1)
                    self.names.append(r.names[c])
        soft = max(1, round(SOFT * min(self.w, self.h) / 1080))
        m = cv2.GaussianBlur(new.astype(np.float32), (0, 0), soft)
        self.mask = m if cut else HOLD * self.mask + (1 - HOLD) * m
        return self.mask

    def at(self, pts: np.ndarray, f: float) -> np.ndarray:
        """Splats → how much each is on a thing (where it was in the frame)."""
        x = np.clip(np.round(f * pts[:, 0] / pts[:, 2] + self.w / 2 - 0.5), 0, self.w - 1).astype(int)
        y = np.clip(np.round(f * pts[:, 1] / pts[:, 2] + self.h / 2 - 0.5), 0, self.h - 1).astype(int)
        return self.mask[y, x]
