"""Sixteen palettes: paper, ink and three hues, hottest first; inverted = their colour negative. And a pure colour for
what burns out, as far as possible from all of them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PALETTES: dict[str, tuple[str, str, tuple[str, str, str]]] = {
    "rose": ("E3E3E3", "0B0B0B", ("F0476A", "F59A3C", "A9EACB")),
    "tangerine": ("FFFFFF", "000000", ("EE6427", "3FA46C", "F7CFA6")),
    "ultramarine": ("E6E6E6", "101014", ("4A46F5", "9C9AF7", "B2ECCF")),
    "signal": ("FFE600", "1400C8", ("FF2A1F", "00B894", "FFFFFF")),
    "riso": ("FFD9EC", "1B1464", ("FF48B0", "0078BF", "FFE800")),
    "lichen": ("DDE26A", "1E3B2F", ("E4572E", "4E8D7C", "FFF3B0")),
    "orchid": ("F3C4FB", "3A0CA3", ("F72585", "4CC9F0", "FFEE93")),
    "kiln": ("FFB38A", "3D0C11", ("D7263D", "1B998B", "FFF1D0")),
    "acid": ("C6FF00", "2B0057", ("FF0080", "00C2FF", "FFFFFF")),
    "petrol": ("7FE0D4", "06283D", ("FF6B35", "256D85", "FDFFB6")),
    "blood": ("FFC9C9", "4A0011", ("E5002B", "7B2CBF", "FFE3A3")),
    "sodium": ("FFB703", "0B1E5B", ("FB3B1E", "219EBC", "FFF0B5")),
    "cobalt": ("A8C7FF", "001B8E", ("FF5400", "0047FF", "FFF75E")),
    "moss": ("B5E48C", "12372A", ("FF4D6D", "52B69A", "FDF0D5")),
    "cerise": ("FF9EC7", "2D004F", ("D6006E", "6A4CFF", "FFE45E")),
    "mint": ("B8F2E6", "5B0E2D", ("FF6F59", "00A896", "FFF8B8")),
}
PURE = ("FFFF00", "0000FF", "FF00FF", "00FFFF", "FF2200", "00FF66", "FF8800", "7A00FF")
LUMA = np.array([0.114, 0.587, 0.299])  # of BGR


def _bgr(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (4, 2, 0)], np.float32)


@dataclass(frozen=True)
class Palette:
    name: str
    paper: np.ndarray
    ink: np.ndarray
    hues: tuple[np.ndarray, np.ndarray, np.ndarray]
    burn: np.ndarray
    inverted: bool

    def hexa(self, c: np.ndarray) -> str:
        return "".join(f"{int(v):02X}" for v in c[::-1])


def pick(rng: np.random.Generator, name: str | None = None, invert: bool | None = None) -> Palette:
    drawn, flip, turn = str(rng.choice(list(PALETTES))), bool(rng.random() < 0.5), int(rng.integers(3))
    paper, ink, hues = PALETTES[name or drawn]
    p, i, h = _bgr(paper), _bgr(ink), [_bgr(x) for x in hues]
    inv = flip if invert is None else invert
    if inv:
        if np.ptp(p) < 12:  # the negative of white is black: a neutral paper takes a colour first
            p = h[2]
        p, i, h = 255 - p, 255 - i, [255 - x for x in h]
    # the burn: one of the three pure colours farthest from everything else in the picture
    far = sorted((_bgr(c) for c in PURE), key=lambda c: -min(float(np.abs(c - x).sum()) for x in (p, i, *h)))
    return Palette(name or drawn, p, i, tuple(h), far[turn], inv)
