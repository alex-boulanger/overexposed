"""The look of a render, drawn by its seed: every render differs, the same seed gives the same one.

pixel   the video's pixel on the surface: 1 = sharp, more = big pixels (the cut stays sharp)
mesh    the surface's grid: fine = smooth extrusion, coarse = faceted
colour  vivid (saturation by nearness), chroma (one hue, the video's light), bands (hard colours by distance, the
        blocks' palette), true (the video's colours)
mask    what is kept: things+near (the things the machine outlines and the nearest), things (only them), slice (a
        band of depth: a cross-section), inverted (the things cut out, the rest kept: grey holes walking)
grey    the space the frame floats in
depth   how deep the relief is (× the measured)
back    how far the camera stands back (share of the distance to the middle)
ghosts  how the past shows: fog (soft splats), blocks (data), both, none
outline the cut's edge drawn in the hue
past    the colour half a stop past white, or none

`wild` (the roulette preset) opens every range and makes every mode as likely (but the past: blocks most of the time)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autophagia.mark import COLOURS, bgr

COLOUR_MODES = ("vivid", "chroma", "bands", "true")
MASKS = ("things+near", "things", "slice", "inverted")
GHOSTS = ("fog", "blocks", "both", "none")


@dataclass(frozen=True)
class Look:
    pixel: int = 1  # px at 1080
    mesh: int = 4  # px at 1080
    colour: str = "vivid"
    hue: tuple = (0, 79, 255)  # BGR
    hue_name: str = "orange"
    mask: str = "things+near"
    slice: tuple = (0.2, 0.5)  # with mask slice: the band kept, as shares of the scene by distance (from the nearest)
    grey: int = 150
    depth: float = 1.0
    back: float = 0.12
    ghosts: str = "both"
    outline: bool = False
    past: str | None = None  # the colour half a stop past white (none: white)

    def describe(self) -> str:
        bits = [f"mask {self.mask}" + (f" {self.slice[0]:.0%}–{self.slice[1]:.0%}" if self.mask == "slice" else ""),
                f"colour {self.colour}" + (f" {self.hue_name}" if self.colour == "chroma" or self.outline else ""),
                f"pixel {self.pixel}", f"mesh {self.mesh}", f"grey {self.grey}", f"depth ×{self.depth:.1f}",
                f"back {self.back:.0%}", f"ghosts {self.ghosts}"] + (["outline"] if self.outline else [])
        bits += [f"past white {self.past}"] if self.past else []
        return "look: " + "  ".join(bits)


def _pick(rng: np.random.Generator, items: tuple, weights: tuple | None, wild: bool):
    p = None if wild or weights is None else np.array(weights, float) / sum(weights)
    return items[int(rng.choice(len(items), p=p))]


def draw(rng: np.random.Generator, wild: bool = False) -> Look:
    hue_name = str(rng.choice(list(COLOURS)))
    a = float(rng.uniform(0.05, 0.4) if wild else rng.uniform(0.1, 0.35))
    width = float(rng.uniform(0.15, 0.4))
    return Look(
        pixel=int(_pick(rng, (1, 4, 8, 16, 24), None if wild else (6, 2, 2, 1, 0), wild)),
        mesh=int(_pick(rng, (4, 8, 16, 32, 48), None if wild else (5, 3, 2, 1, 0), wild)),
        colour=str(_pick(rng, COLOUR_MODES, (4, 2, 2, 2), wild)),
        hue=bgr(hue_name), hue_name=hue_name,
        mask=str(_pick(rng, MASKS, (5, 3, 2, 2), wild)),
        slice=(a, min(1.0, a + width)),
        grey=int(rng.integers(90, 211) if wild else rng.integers(135, 176)),
        depth=float(rng.uniform(0.6, 2.2) if wild else rng.uniform(0.8, 1.4)),
        back=float(rng.uniform(0.04, 0.45) if wild else rng.uniform(0.08, 0.2)),
        ghosts=str(_pick(rng, GHOSTS, (1, 3, 5, 0.5), False)),  # (wild too: the glyphs most of the time)
        outline=bool(rng.random() < (0.5 if wild else 0.25)),
        past=str(rng.choice(list(COLOURS))) if rng.random() < (0.5 if wild else 0.2) else None,
    )
