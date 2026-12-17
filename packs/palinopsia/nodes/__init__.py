"""palinopsia: what the machine names becomes paper set with its words; then it reads that page, again and again."""

from __future__ import annotations

from pathlib import Path

from core.node import Ctx, Param, node

from . import look as looks
from . import render as whole

P = "palinopsia"


@node(P, "palinopsia", kind="clip", version=1, look=True, weight=1.0, params={
    "generations": Param(3, 1, 6, random=(1, 6), help="readings of its own page per look"),
    "rate": Param(4.0, 0.5, 12, random=(2, 8), help="looks per second"),
    "burn": Param(2.0, 0.2, 8, random=(0.5, 5), help="seconds of being said again for one stop toward white"),
    "trail": Param(3.0, 0.2, 10, random=(1, 8), help="seconds for what is no longer said to come back"),
    "glitch_intensity": Param(0.3, 0, 1, random=(0.0, 0.4), help="misregistration where it changes its mind"),
    "second_ink": Param("auto", choices=("auto", *looks.SECONDS), help="the misregistered ink"),
    "black_and_white": Param("auto", choices=("auto", "yes", "no"), help="the video in black and white"),
})
def palinopsia(ctx: Ctx, src: Path, out: Path, *, generations: int, rate: float, burn: float, trail: float,
               glitch_intensity: float, second_ink: str, black_and_white: str) -> Path:
    """The whole palinopsia look: paper, inks, type; the machine reads its own pages."""
    return whole.render(ctx, src, out, generations=generations, rate=rate, burn=burn, trail=trail,
                        glitch_intensity=glitch_intensity, second_ink=None if second_ink == "auto" else second_ink,
                        black_and_white=None if black_and_white == "auto" else black_and_white == "yes")
