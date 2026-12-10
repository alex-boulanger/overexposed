"""What a seed decides about a render, once: the page (paper, ink, a second ink for misregistration, type)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autophagia.mark import bgr
from paraphasia.grid import FIRA

PAPERS = {"white": "FFFFFF", "newsprint": "F1EDE4", "grey": "E4E4E1"}
INKS = {"black": "111111", "carbon": "23262B", "blue-black": "141B3A"}
SECONDS = {"red": "FF1020", "blue": "0026FF", "magenta": "FF00B8", "orange": "FF4F00", "green": "00A050"}  # misregistration
WEIGHTS = ("Light", "Regular", "Medium", "SemiBold", "Bold")
ALIGNS = ("left", "center")


@dataclass(frozen=True)
class Look:
    paper: str = "FFFFFF"
    ink: str = "111111"
    second: str = "FF1020"
    weight: str = "Medium"
    align: str = "left"
    upper: bool = False  # the type set in capitals
    bw: bool = False  # the video in black and white
    font_file: str | None = None  # your own font, else Fira Code in `weight`

    def describe(self) -> str:
        return (f"paper #{self.paper}, ink #{self.ink}, second ink #{self.second}, "
                f"{self.font_file or f'Fira Code {self.weight}'}, {self.align}{', capitals' if self.upper else ''}"
                f"{', video black and white' if self.bw else ''}")

    @property
    def font(self) -> str:
        return self.font_file or str(FIRA / f"FiraCode-{self.weight}.ttf")

    def rgb(self, name: str) -> tuple[int, int, int]:
        return bgr(getattr(self, name))[::-1]

    def case(self, s: str) -> str:
        return s.upper() if self.upper else s


def draw(rng: np.random.Generator) -> Look:
    pick = lambda d: d[str(rng.choice(list(d)))]
    return Look(pick(PAPERS), pick(INKS), pick(SECONDS), str(rng.choice(WEIGHTS)), str(rng.choice(ALIGNS)),
                bool(rng.random() < 0.3), bool(rng.random() < 0.4))
