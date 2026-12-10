"""What a seed decides about a render, once, and how light past white turns into the one colour."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LUMA = np.array([0.114, 0.587, 0.299], np.float32)
GREY = 0.85  # the picture is dimmed this much, so that the colour stands out
OVERFLOWS = {  # what happens past white
    "clip": 0.5,  # flat colour
    "fold": 0.25,  # the colour comes back down to black (solarisation)
    "wrap": 0.25,  # the colour starts again from black (an 8-bit overflow)
}


COLOURS = {"orange": "FF4F00", "blue": "0026FF", "red": "FF1020", "yellow": "FFE600", "green": "00F060", "magenta": "FF00B8"}
STYLES = {"axes": 0.5, "box": 0.5}  # two lines across the frame that meet on the thing / its bounding box


def bgr(name: str) -> tuple[int, int, int]:
    """A colour's name, or RRGGBB → BGR."""
    h = COLOURS.get(name, name).lstrip("#")
    try:
        if len(h) != 6:
            raise ValueError
        return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))
    except ValueError:
        raise ValueError(f"colour must be RRGGBB or one of {', '.join(COLOURS)}") from None

@dataclass(frozen=True)
class Look:
    colour: tuple[int, int, int] = (0, 79, 255)  # BGR
    overflow: str = "clip"
    style: str = "axes"
    down: bool = True  # in a streak the bright end is ahead of the motion (or behind)
    band: tuple[float, float] = (40.0, 220.0)  # brightness a pixel needs to be sorted
    bw: bool = False  # everything but the colour in black and white

    def describe(self) -> str:
        hexa = "".join(f"{c:02X}" for c in self.colour[::-1])
        return (f"#{hexa} ({self.overflow}), words on {self.style}, streaks bright {'ahead' if self.down else 'behind'}, "
                f"sorted through {self.band[0]:.0f}–{self.band[1]:.0f}")


def draw(rng: np.random.Generator) -> Look:
    def pick(d: dict):
        keys = list(d)
        return keys[int(rng.choice(len(keys), p=np.array(list(d.values())) / sum(d.values())))]

    colour, overflow, style = bgr(str(rng.choice(list(COLOURS)))), pick(OVERFLOWS), pick(STYLES)
    down = bool(rng.random() < 0.6)
    band = (float(rng.uniform(0, 25)), float(rng.uniform(225, 255)))  # nearly all of a wake is sorted
    return Look(colour, overflow, style, down, band)


def seen(light: np.ndarray, look: Look) -> np.ndarray:
    """Light (float BGR, may pass 255) → what is shown: the picture up to white, then the one colour."""
    y = light.astype(np.float32) @ LUMA
    if look.overflow == "clip":
        v = np.ones_like(y)
    elif look.overflow == "fold":
        v = np.abs(np.mod(y - 255, 510) - 255) / 255  # full colour as it crosses white
    else:
        v = 1 - np.mod(y - 255, 256) / 256
    base = np.repeat(y[..., None], 3, 2) if look.bw else light
    base = GREY * np.minimum(base, 255)
    hot = v[..., None] * np.array(look.colour, np.float32)
    return np.where((y > 255.5)[..., None], hot, base).astype(np.uint8)
