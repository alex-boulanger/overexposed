"""The camera is driven by the picture: it turns the way things move in the video, as far as there is motion, and
jolts when a motion starts; a slow drift of the seed's keeps it from ever standing quite still. It moves in jolts, a
few positions a second, like a scanner."""

from __future__ import annotations

import cv2
import numpy as np

SPEED = 0.06  # frame widths per second from which something moves (the camera's own motion taken out) …
MOST = 0.1  # … and at most this share of the frame: the fastest
FULL = 0.06  # share of the frame moving for the camera to turn all the way
JOLT = 6  # positions a second
SUDDEN = 0.03  # a jump of the moving share this big, from one frame to the next, jolts at once
DRIFT = 0.15  # share of the angle the drift takes


def motion(a: np.ndarray, b: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Two small grey frames → what moved (bool, same size) and the flow (the camera's own motion taken out)."""
    f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 11, 3, 5, 1.2, 0)
    f -= np.median(f.reshape(-1, 2), 0)
    v = cv2.GaussianBlur(np.hypot(f[..., 0], f[..., 1]), (0, 0), 1.5) * fps / a.shape[1]
    m = v > max(SPEED, float(np.quantile(v, 1 - MOST)))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return m, f


class Camera:
    def __init__(self, angle: float, fps: float, rng: np.random.Generator) -> None:
        self.angle, self.fps = angle, fps
        self.periods = rng.uniform(6, 12), rng.uniform(8, 16)
        self.phase = rng.uniform(0, 2 * np.pi, 2)
        self.much, self.way = 0.0, np.zeros(2)  # how much moves, and which way (smoothed)
        self.share = 0.0
        self.n = 0
        self.held = (0.0, 0.0)

    def step(self, moved: np.ndarray | None = None, flow: np.ndarray | None = None) -> tuple[float, float]:
        """What moved and its flow, this frame (None: nothing measured) → yaw, pitch (degrees)."""
        t = self.n / self.fps
        self.n += 1
        share = float(moved.mean()) if moved is not None else 0.0
        sudden = share - self.share > SUDDEN
        self.share = share
        a = 1 - np.exp(-1 / (0.4 * self.fps))
        self.much += a * (min(1.0, share / FULL) - self.much)
        if moved is not None and moved.any():
            d = flow[moved].mean(0)
            d = d / max(float(np.hypot(*d)), 1e-6)
            self.way += (1 - np.exp(-1 / (0.6 * self.fps))) * (d - self.way)
        drift = np.sin(2 * np.pi * t / np.array(self.periods) + self.phase)
        yaw = self.angle * (DRIFT * drift[0] + (1 - DRIFT) * self.much * self.way[0])
        pitch = 0.4 * self.angle * (DRIFT * drift[1] + (1 - DRIFT) * self.much * self.way[1])
        if sudden or (self.n - 1) % max(1, round(self.fps / JOLT)) == 0:  # jolts: held between two positions
            self.held = (float(np.clip(yaw, -self.angle, self.angle)), float(np.clip(pitch, -self.angle, self.angle)))
        return self.held
