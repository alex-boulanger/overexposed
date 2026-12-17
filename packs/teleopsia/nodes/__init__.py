"""teleopsia: the video as depth surfaces in grey space, seen from a camera that isn't quite where it was filmed."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from core.lib.ink import COLOURS
from core.node import Ctx, Param, node

from . import look as looks
from . import render as whole

P = "teleopsia"


@node(P, "teleopsia", kind="clip", version=1, look=True, weight=1.5, params={
    "angle": Param(10.0, 0, 45, random=(4, 18), help="degrees the camera turns when much moves"),
    "trail": Param(2.0, 0, 8, random=(1, 5), help="seconds the splats of the past stay"),
    "exposure": Param(0.5, 0, 2, random=(0.3, 1.0), help="stops of light a thing still for the whole trail gains"),
    "key": Param(0.8, 0, 0.9, random=(0.4, 0.9), help="share of the scene, the farthest, keyed out into the grey"),
    "lag": Param(0, 0, 48, random=(0, 0, 4, 10), help="frames the shape lags behind the colours"),
    "ghosts": Param("auto", choices=("auto", "fog", "blocks", "both", "none"), help="how the past shows (auto: the seed)"),
    "colour": Param("auto", choices=("auto", "none", *COLOURS), help="half a stop past white, this colour"),
    "words": Param(False, random=(False, False, True), help="a few things the machine is sure of, written in the cloud"),
    "wild": Param(False, random=(False, False, True), help="the seed draws the look from every range"),
})
def teleopsia(ctx: Ctx, src: Path, out: Path, *, angle: float, trail: float, exposure: float, key: float, lag: int,
              ghosts: str, colour: str, words: bool, wild: bool) -> Path:
    """The whole teleopsia look: splats at their depth, a camera that drifts, ghosts of the last seconds."""
    lk = looks.draw(np.random.default_rng([ctx.seed, 2]), wild=wild)
    if ghosts != "auto":
        lk = replace(lk, ghosts=ghosts)
    shown = lk.ghosts
    return whole.render(ctx, src, out, angle=angle, trail=0.0 if shown == "none" else trail, exposure=exposure, key=key,
                        colour=lk.past if colour == "auto" else None if colour == "none" else colour,
                        data=shown in ("blocks", "both"), lag=lag, words=words, look=lk, fog=shown in ("fog", "both"))
