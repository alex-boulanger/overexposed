"""autophagia as a node: what moves leaves its wake, streaked along its motion and burnt in.

From pivision's autophagia CLI. Changes: it reads the chain's window (already at the canvas size, so no crop of its
own), writes a silent lossless video, and has no glitch overlay of its own (chain glitch/datamosh after it)."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from core.lib.media import LOUDNESS_RATE, VideoWriter, loudness, read_frames
from core.lib.see import LOOK, SURE, Eye, Memory
from core.node import Ctx

from . import look as looks
from . import mark
from .wake import Wake

LOSSLESS = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]
SEE = 2  # frames between two looks (at 24 fps)
DEFAULTS = {"burn": 2.0, "trail": 2.5, "colour": None, "black_and_white": False, "marks": True}


def _loud(level: np.ndarray) -> np.ndarray:
    """dB → 0..1, for this clip (quiet: 0.5)."""
    if not len(level):
        return np.full(1, 0.5)
    lo, hi = np.percentile(level, [10, 95])
    return np.clip((level - lo) / max(hi - lo, 3.0), 0, 1)


def render(ctx: Ctx, src: Path, out: Path, *, burn: float, trail: float, colour: str | None, black_and_white: bool,
           marks: bool) -> Path:
    size, fps = ctx.size, ctx.fps
    lk = replace(looks.draw(np.random.default_rng(ctx.seed)), bw=black_and_white)
    if colour:
        lk = replace(lk, colour=mark.bgr(colour))
    loud = _loud(loudness(ctx.source, ctx.work, ctx.duration, ctx.start))
    wake = Wake(size, fps, lk, np.random.default_rng([ctx.seed, 1]), burn, trail)
    eye, memory, named = (Eye(), Memory(), Memory()) if marks else (None, None, None)
    marker = mark.Marker(size, lk.colour, lk.style)
    k = LOOK / max(size)
    small_size = (int(size[0] * k) // 2 * 2, int(size[1] * k) // 2 * 2)
    see_every = max(1, round(SEE * fps / 24))
    things: list = []
    made = None
    with closing(read_frames(src, width=size[0], height=size[1], fps=fps, duration=ctx.duration + 1)) as frames, \
            VideoWriter(out, width=size[0], height=size[1], fps=fps, codec_args=LOSSLESS) as w:
        for i, full in enumerate(frames):
            if i >= ctx.frames:
                break
            if i % 8 == 0:
                ctx.progress(i / ctx.frames)
            t, at = i / fps, int(i / fps * LOUDNESS_RATE)
            live = looks.seen(full.astype(np.float32), lk)
            if marks and i % see_every == 0:  # where things are: in the video; what they are: in the picture it made
                dt = see_every / fps
                real = cv2.resize(full, small_size, interpolation=cv2.INTER_AREA)
                things = memory.step(real, eye(real), t, dt, SURE)
                small = cv2.resize(made if made is not None else live, small_size, interpolation=cv2.INTER_AREA)
                seen = named.step(small, eye(small), t, dt, SURE)  # no guesses: what it is sure of
                marker.see(mark.rename(things, seen), dt)
            pic = wake.step(full, live, float(loud[min(len(loud) - 1, at)]))
            made = pic
            if marks:
                pic = marker.draw(pic)
            w.write(pic)
    return out
