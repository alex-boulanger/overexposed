"""Words in 3D: a few things the machine (YOLOE) is sure of in the video, written at their place and their distance in
the cloud, so they turn with it; with x, y (px in the frame) and z (relative distance). All measured."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from autophagia.mark import _font
from teleopsia.cloud import BACK, turn

LOOK = 640  # long side the machine looks at
EVERY = 4  # frames between two looks
SURE = 0.5  # how sure it must be
MOST = 3
BIGGEST = 0.5  # share of the frame above which a thing is a scene, not a thing
SOFT = 0.3  # s: a word glides to its new place


@dataclass
class Word:
    word: str
    conf: float
    at: np.ndarray  # u, v (px in the frame), z
    seen: float


class Words:
    def __init__(self, size: tuple[int, int], f: float) -> None:
        from paraphasia.see import Eye, Memory

        self.w, self.h, self.f = size[0], size[1], f
        self.k = min(size) / 1080
        k = LOOK / max(size)
        self.look = (int(size[0] * k) // 2 * 2, int(size[1] * k) // 2 * 2)
        self.eye, self.memory = Eye(), Memory()
        self.words: dict[int, Word] = {}
        self.n = 0

    def see(self, img: np.ndarray, z: np.ndarray, fps: float) -> None:
        """Every few frames: what is there, where, how far."""
        self.n += 1
        t = self.n / fps
        if (self.n - 1) % EVERY:
            return
        small = cv2.resize(img, self.look, interpolation=cv2.INTER_AREA)
        regions = self.memory.step(small, self.eye(small), t, EVERY / fps, SURE)
        good = [r for r in regions if r.conf >= SURE and 0.003 < r.mask.mean() < BIGGEST]
        good = sorted(good, key=lambda r: -r.conf * r.mask.mean() ** 0.25)[:MOST]
        a = 1 - np.exp(-EVERY / fps / SOFT)
        for r in good:
            ys, xs = np.nonzero(r.mask)
            u, v = xs.mean() * self.w / r.mask.shape[1], ys.mean() * self.h / r.mask.shape[0]
            m = cv2.resize(r.mask.astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_NEAREST) > 0
            at = np.array([u, v, float(np.median(z[m])) if m.any() else float(np.median(z))])
            if r.id in self.words:
                w = self.words[r.id]
                w.at, w.word, w.conf, w.seen = w.at + a * (at - w.at), r.word.lower(), r.conf, t
            else:
                self.words[r.id] = Word(r.word.lower(), r.conf, at, t)
        for i in [i for i, w in self.words.items() if t - w.seen > 0.8]:
            del self.words[i]

    def draw(self, pic: np.ndarray, yaw: float, pitch: float, pivot: float) -> np.ndarray:
        """The words where their things are, seen from the camera now."""
        if not self.words:
            return pic
        rot = turn(yaw, pitch)
        img = Image.fromarray(pic[..., ::-1])
        d = ImageDraw.Draw(img)
        big, small = _font(max(8, round(40 * self.k))), _font(max(8, round(22 * self.k)))
        pad = max(2, round(8 * self.k))
        for w in self.words.values():
            u, v, z = w.at
            p = np.array([(u + 0.5 - self.w / 2) / self.f * z, (v + 0.5 - self.h / 2) / self.f * z, z])
            p = rot @ (p - (0, 0, pivot)) + (0, 0, pivot * (1 + BACK))  # (the camera stands back, as the cloud's)
            if p[2] < 0.2:
                continue
            x, y = self.f * p[0] / p[2] + self.w / 2, self.f * p[1] / p[2] + self.h / 2
            data = f"x {int(u):04d}  y {int(v):04d}  z {z:.2f}"
            bw = int(max(big.getlength(w.word), small.getlength(data))) + 2 * pad
            asc, desc = big.getmetrics()
            bh = asc + desc + small.size + 3 * pad
            x0, y0 = int(np.clip(x - bw / 2, 0, self.w - bw)), int(np.clip(y - bh / 2, 0, self.h - bh))
            d.rectangle([x0, y0, x0 + bw, y0 + bh], fill=(0, 0, 0))
            d.text((x0 + pad, y0 + pad), w.word, fill=(255, 255, 255), font=big)
            d.text((x0 + pad, y0 + asc + desc + 2 * pad), data, fill=(255, 255, 255), font=small)
        return np.asarray(img)[..., ::-1].copy()
