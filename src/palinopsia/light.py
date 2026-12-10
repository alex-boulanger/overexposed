"""Overexposure and glitch, both from what the machine says. What it keeps saying (a thing found again where it was, by
the next look or by its own next reading of its own page, its own words read back) gains light: the page there, type
and all, fades to white; what it stops saying comes back. Where it changes its mind (a thing gone or renamed, a new
one, a new setting) the last reading's type stays printed there in the second ink, off register, then lifts."""

from __future__ import annotations

import cv2
import numpy as np

from palinopsia.read import Reading, Thing

SMALL = 4  # the light is kept at 1/SMALL
SAME = 0.3  # box overlap that makes two sightings one thing
SELF = 0.5  # a thing found again in its own page gains this share of the light
SURE = 0.5  # a change of mind about something it was less sure of than this doesn't misregister
MOST = 2  # misregistered boxes at most per look, at intensity 1
HOLD = (0.3, 1.2)  # s the old type stays, at intensity 0 … 1
SHIFT = (3, 28)  # px at 1080 it is off register, at intensity 0 … 1
OVERPRINT = 0.7  # opacity of the second ink
VIDEO = 0.4  # stops the video is always over


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def again(t: Thing, others: list[Thing]) -> bool:
    """Is `t` among `others`: the same name, at the same place?"""
    return any(o.name == t.name and iou(o.box, t.box) >= SAME for o in others)


def changes(before: Reading | None, now: Reading) -> tuple[list[tuple[int, int, int, int]], bool]:
    """Where it changed its mind (things it was fairly sure of, gone or renamed; new ones), and whether the scene
    changed (its setting: the other terms waver from look to look)."""
    if before is None:
        return [], False
    gone = [t for t in before.things if t.score >= SURE and not again(t, now.things)]
    new = [t for t in now.things if t.score >= SURE and not again(t, before.things)]
    a, b = before.scene.get("setting"), now.scene.get("setting")
    return [t.box for t in sorted(gone + new, key=lambda t: -t.area)], bool(a and b and a != b)


def video(picture: np.ndarray, bw: bool) -> np.ndarray:
    """The video as it shows under the page: always a little over, maybe black and white."""
    if bw:
        picture = cv2.cvtColor(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return cv2.convertScaleAbs(picture, alpha=2 ** VIDEO)


class Burn:
    """Stops of light per pixel, from what is said again."""

    def __init__(self, size: tuple[int, int], burn: float, trail: float) -> None:
        self.size, self.burn, self.trail = size, burn, trail
        self.stops = np.zeros((size[1] // SMALL, size[0] // SMALL), np.float32)

    def _mask(self, things: list[Thing], boxes=()) -> np.ndarray:
        m = np.zeros_like(self.stops, np.uint8)
        for t in things:
            if t.polys:
                cv2.fillPoly(m, [(p // SMALL).astype(np.int32) for p in t.polys], 1)
            else:
                boxes = (*boxes, t.box)
        for x0, y0, x1, y1 in boxes:
            m[max(0, y0) // SMALL:y1 // SMALL + 1, max(0, x0) // SMALL:x1 // SMALL + 1] = 1
        return m.astype(np.float32)

    def step(self, readings: list[Reading], before: Reading | None, own: list[tuple[int, int, int, int]], dt: float) -> float:
        """One look (its generations), `dt` s after the last → the share of the picture said again."""
        self.stops *= np.exp(-dt / self.trail)
        gain = np.zeros_like(self.stops)
        if before is not None:
            gain += self._mask([t for t in readings[0].things if again(t, before.things)])
        for a, b in zip(readings, readings[1:]):
            gain += SELF * self._mask([t for t in b.things if again(t, a.things)])
        gain += self._mask([], own)
        self.stops += np.minimum(gain, 2) * dt / self.burn
        return float((gain > 0).mean())

    def __call__(self, picture: np.ndarray) -> np.ndarray:
        """Picture (BGR) → the same, faded toward white by its stops (type included: one stop halves the ink)."""
        up = cv2.resize(cv2.GaussianBlur(self.stops, (0, 0), 1.5), self.size, interpolation=cv2.INTER_LINEAR)
        k = np.exp2(-up)[..., None]
        return (255 - (255 - picture.astype(np.float32)) * k).astype(np.uint8)


class Misregister:
    """The last reading's type, printed again in the second ink, off register, where it changed its mind."""

    def __init__(self, size: tuple[int, int], fps: float, intensity: float, colour: tuple[int, int, int],
                 rng: np.random.Generator) -> None:
        self.size, self.fps, self.intensity, self.rng = size, fps, intensity, rng
        self.colour = np.array(colour, np.float32)  # BGR
        self.held: list[tuple[tuple[int, int, int, int], np.ndarray, int]] = []  # box, type alpha (shifted), frames left

    def change(self, type_: np.ndarray | None, boxes: list[tuple[int, int, int, int]], scene: bool) -> int:
        """Keep the old type (h, w alpha) in these boxes (everywhere if the setting changed) → how many."""
        if self.intensity <= 0 or type_ is None:
            return 0
        w, h = self.size
        boxes = [(0, 0, w, h)] if scene else boxes[: max(1, round(MOST * self.intensity))]
        frames = round(self.fps * (HOLD[0] + (HOLD[1] - HOLD[0]) * self.intensity))
        px = max(1, round((SHIFT[0] + (SHIFT[1] - SHIFT[0]) * self.intensity) * min(w, h) / 1080))
        dx, dy = (self.rng.uniform(-1, 1, 2) * px).round().astype(int)
        shifted = np.roll(type_, (dy, dx), (0, 1))
        n = 0
        for x0, y0, x1, y1 in boxes:
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 - x0 >= 8 and y1 - y0 >= 8 and shifted[y0:y1, x0:x1].any():
                self.held.append(((x0, y0, x1, y1), shifted[y0:y1, x0:x1].copy(), frames))
                n += 1
        return n

    def __call__(self, picture: np.ndarray) -> np.ndarray:
        out = picture
        if self.held:
            out = picture.copy()
            for (x0, y0, x1, y1), a, left in self.held:
                a = a[..., None] * OVERPRINT * min(1.0, left / (0.3 * self.fps))  # lifts at the end
                region = out[y0:y1, x0:x1].astype(np.float32)
                out[y0:y1, x0:x1] = (region * (1 - a) + self.colour * a).astype(np.uint8)
            self.held = [(b, a, n - 1) for b, a, n in self.held if n > 1]
        return out
