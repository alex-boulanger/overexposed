"""autophagia: what moves leaves a wake of pixels sorted along its motion, burnt in past white."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.node import Ctx, Param, node

from . import look as looks
from . import render as whole
from .wake import Wake

P = "autophagia"
COLOURS = ("auto", *looks.COLOURS)


@node(P, "autophagia", kind="clip", version=1, look=True, weight=1.5, params={
    "trail": Param(2.5, 0.2, 10, random=(1.5, 8), help="seconds a wake stays"),
    "burn": Param(2.0, 0.2, 8, random=(1.5, 5), help="seconds a wake stays for one stop of light"),
    "colour": Param("auto", choices=COLOURS, help="the one colour (auto: the seed picks)"),
    "black_and_white": Param(False, random=(False, False, True), help="everything but the one colour in grey"),
    "marks": Param(True, random=(True, False), help="x/y of things, named by what the machine sees in the picture made"),
})
def autophagia(ctx: Ctx, src: Path, out: Path, *, trail: float, burn: float, colour: str, black_and_white: bool,
               marks: bool) -> Path:
    """The whole autophagia look: wakes, burn, the one colour, and the machine's marks."""
    return whole.render(ctx, src, out, burn=burn, trail=trail, colour=None if colour == "auto" else colour,
                        black_and_white=black_and_white, marks=marks)


@node(P, "wake", kind="frame", version=1, params={
    "trail": Param(2.5, 0.2, 6, random=(0.8, 3.2), help="seconds a wake stays"),
    "burn": Param(2.0, 0.2, 6, random=(0.6, 2.8), help="seconds per stop of light"),
})
def wake(ctx: Ctx, *, trail: float, burn: float):
    """Only the wakes: autophagia's sorted trails, without its words or marks."""
    lk = looks.draw(ctx.rng)
    w = Wake(ctx.size, ctx.fps, lk, ctx.rng, burn, trail)
    return lambda frame: w.step(frame, looks.seen(frame, lk))
