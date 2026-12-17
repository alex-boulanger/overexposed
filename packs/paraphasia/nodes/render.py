"""paraphasia as a node: the picture as a grid of the words a machine has for it.

From pivision's paraphasia CLI. Changes: it reads the chain's window (already at the canvas size), writes a silent
lossless video at the window's rate, and has no glitch overlay of its own (chain glitch/datamosh after it)."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from core.lib import see
from core.lib.media import LOUDNESS_RATE, VideoWriter, loudness, read_frames
from core.node import Ctx

from . import grid, look
from .palette import pick

LOSSLESS = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]
TICK = 12  # Hz: the cells tick


def render(ctx: Ctx, src: Path, out: Path, *, palette: str | None, invert: bool | None, burn: float,
           glitch_intensity: float, words: float, video: float | None, temperament: str | None,
           font: Path | None = None) -> Path:
    size, fps, seed = ctx.size, ctx.fps, ctx.seed
    rng = np.random.default_rng(seed)
    pal = pick(rng, palette, invert)
    cell = grid.CELLS[int(rng.choice(len(grid.CELLS), p=grid.OFTEN))]
    lk = replace(look.draw(rng), words=words)
    if video is not None:
        lk = replace(lk, open=video, reach=True, front=True)
    trng = np.random.default_rng([seed, 8])  # its own stream: without a temperament nothing else moves
    names = look.temperament(temperament, trng)
    lk, pushed = look.push(lk, names, trng)
    cell = pushed or cell
    g = grid.Grid(size, cell, pal, np.random.default_rng([seed, 1]), glitch_intensity, burn, font, lk)

    level = loudness(ctx.source, ctx.work, ctx.duration, ctx.start)
    need = see.doubt(level, LOUDNESS_RATE) if len(level) else np.full(1, 0.2)
    eye, mem = see.Eye(), see.Memory()
    k = see.LOOK / max(size)
    small_size = (int(size[0] * k) // 2 * 2, int(size[1] * k) // 2 * 2)
    tick = min(TICK, fps)
    last_tick, pic = -1, None
    with closing(read_frames(src, width=size[0], height=size[1], fps=fps, duration=ctx.duration + 1)) as frames, \
            VideoWriter(out, width=size[0], height=size[1], fps=fps, codec_args=LOSSLESS) as w:
        for j, full in enumerate(frames):
            if j >= ctx.frames:
                break
            i = int(j * tick / fps)
            if i != last_tick:  # a new tick: the machine looks again
                last_tick = i
                if i % 4 == 0:
                    ctx.progress(j / ctx.frames)
                t = i / tick
                img = cv2.resize(full, small_size, interpolation=cv2.INTER_AREA)
                th = float(need[min(len(need) - 1, int(t * LOUDNESS_RATE))])
                regions = mem.step(img, eye(img), t, 1 / tick, th)
                loud = float(np.log(th / see.SURE) / np.log(see.DOUBT / see.SURE))
                g.step(img, regions, loud, t, 1 / tick, mem.cut)
                pic = g.draw(regions, small_size, t, full)
            w.write(pic)
    return out
