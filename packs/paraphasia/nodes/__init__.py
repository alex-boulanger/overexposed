"""paraphasia: the picture replaced by a grid of the words a machine has for it. Colour is motion, stillness burns."""

from __future__ import annotations

from pathlib import Path

from core.node import Ctx, Param, node

from . import grid, look
from . import render as whole
from .palette import PALETTES

P = "paraphasia"


@node(P, "paraphasia", kind="clip", version=1, look=True, weight=1.5, params={
    "words": Param(0.5, 0, 1, random=(0.15, 0.9), help="share of the possible words written"),
    "video": Param(-1.0, -1, 1, random=(-1.0, 0.1, 0.5, 0.9), help="share of the grid that shows the video (-1: the seed picks)"),
    "burn": Param(float(grid.BURN), 0.1, 6, random=(0.5, 3.0), help="seconds for a sure, still word to burn out"),
    "glitch_intensity": Param(0.5, 0, 1, random=(0.0, 0.6), help="the cells break when the machine changes its mind"),
    "palette": Param("auto", choices=("auto", *PALETTES)),
    "invert": Param("auto", choices=("auto", "yes", "no")),
    "temperament": Param("none", choices=("none", "random", *look.TEMPERAMENTS), random=("none", "none", "random"),
                         help="push the look to an extreme"),
})
def paraphasia(ctx: Ctx, src: Path, out: Path, *, words: float, video: float, burn: float, glitch_intensity: float,
               palette: str, invert: str, temperament: str) -> Path:
    """The whole paraphasia look: a grid of words, coloured by motion, burnt out where it is still."""
    return whole.render(ctx, src, out, palette=None if palette == "auto" else palette,
                        invert=None if invert == "auto" else invert == "yes", burn=burn,
                        glitch_intensity=glitch_intensity, words=words, video=None if video < 0 else video,
                        temperament=None if temperament == "none" else temperament)
