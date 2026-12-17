"""Color schemes (BGR)."""

from __future__ import annotations

import colorsys
import zlib
from dataclasses import dataclass, replace

Color = tuple[int, int, int]


def _hsv(h: float, s: float = 1.0, v: float = 1.0) -> Color:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return int(b * 255), int(g * 255), int(r * 255)


@dataclass(frozen=True)
class Scheme:
    fg: Color
    accent: Color
    dim: Color
    warn: Color
    err: Color
    bg: Color
    rainbow: bool  # per-label hues instead of `accent`
    shift: float = 0.0  # hue rotation (0..1) of every colour but white/grey and the error red

    def label(self, name: str) -> Color:
        if not self.rainbow:
            return self.accent
        return _hsv(zlib.crc32(name.encode()) / 2**32 + self.shift, 0.85, 1.0)

    def hue(self, h: float) -> Color:
        return _hsv(h + self.shift) if self.rainbow else self.accent

    def rotated(self, shift: float) -> Scheme:
        if not shift:
            return self
        rot = lambda c: _rotate(c, shift)  # noqa: E731
        return replace(self, fg=rot(self.fg), accent=rot(self.accent), dim=rot(self.dim), warn=rot(self.warn),
                       bg=rot(self.bg), shift=shift)


def _rotate(c: Color, shift: float) -> Color:
    b, g, r = (v / 255 for v in c)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if s < 0.05:  # white / grey / black stay
        return c
    r, g, b = colorsys.hsv_to_rgb((h + shift) % 1.0, s, v)
    return int(b * 255), int(g * 255), int(r * 255)


SCHEMES: dict[str, Scheme] = {
    "debug": Scheme(fg=(255, 255, 255), accent=(0, 255, 255), dim=(140, 140, 140), warn=(0, 200, 255),
                    err=(40, 40, 255), bg=(0, 0, 0), rainbow=True),
    "terminal": Scheme(fg=(120, 255, 120), accent=(0, 255, 0), dim=(0, 170, 0), warn=(0, 255, 200),
                       err=(60, 60, 255), bg=(0, 20, 0), rainbow=False),
    "corporate": Scheme(fg=(255, 255, 255), accent=(255, 160, 40), dim=(160, 120, 80), warn=(0, 200, 255),
                        err=(60, 60, 230), bg=(90, 40, 10), rainbow=False),
    "error": Scheme(fg=(255, 255, 255), accent=(40, 40, 255), dim=(60, 60, 150), warn=(0, 220, 255),
                    err=(0, 0, 255), bg=(0, 0, 60), rainbow=False),
}
