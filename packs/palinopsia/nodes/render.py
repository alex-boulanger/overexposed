"""palinopsia as a node: what the machine names becomes paper set with its words, then it reads that page.

From pivision's palinopsia CLI. Changes: it reads the chain's window (already at the canvas size), writes a silent
lossless video at the window's rate, and has no glitch overlay of its own (chain glitch/datamosh after it)."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from core.lib.ink import bgr
from core.lib.media import VideoWriter, read_frames
from core.node import Ctx

from . import ink
from . import look as looks
from .light import Burn, Misregister, changes, video
from .read import Mirage, Reading

LOSSLESS = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]


@lru_cache(maxsize=1)
def _eye() -> Mirage:
    return Mirage()


def compose(base: np.ndarray, layers: list[ink.Layer]) -> np.ndarray:
    """The video, each generation's page over it."""
    pic = base.astype(np.float32)
    for layer in layers:
        pic = layer.over(pic)
    return np.clip(pic, 0, 255).astype(np.uint8)


def render(ctx: Ctx, src: Path, out: Path, *, generations: int, rate: float, burn: float, trail: float,
           glitch_intensity: float, second_ink: str | None, black_and_white: bool | None) -> Path:
    size, seed, FPS = ctx.size, ctx.seed, ctx.fps
    eye = _eye()
    lk = looks.draw(np.random.default_rng(seed))
    lk = replace(lk, **{k: v for k, v in {"bw": black_and_white,
                                          "second": looks.SECONDS.get(second_ink, second_ink) if second_ink else None
                                          }.items() if v is not None})
    gens, every = int(generations), max(1, round(FPS / rate))
    light = Burn(size, burn, trail)
    misreg = Misregister(size, FPS, glitch_intensity, bgr(lk.second), np.random.default_rng([seed, 1]))
    before, layers = None, []
    with closing(read_frames(src, width=size[0], height=size[1], fps=FPS, duration=ctx.duration + 1)) as frames, \
            VideoWriter(out, width=size[0], height=size[1], fps=FPS, codec_args=LOSSLESS) as w:
        for i, full in enumerate(frames):
            if i >= ctx.frames:
                break
            if i % 8 == 0:
                ctx.progress(i / ctx.frames)
            base = video(full, lk.bw)
            if i % every == 0:  # a look: read, set the page, read the page …
                old = layers[0].type if layers else None  # what it said of the video, not of its own pages
                readings, layers, written, own = [], [], [], []
                pic = base
                for k in range(gens):
                    r: Reading = eye(pic)
                    layer = ink.page(r, lk, written)
                    if k:
                        own += [wd.box for wd in r.text if ink.own(wd.string, written)]
                    written += layer.written
                    readings.append(r)
                    layers.append(layer)
                    pic = compose(pic, [layer])
                light.step(readings, before, own, every / FPS)
                boxes, scene = changes(before, readings[0])
                misreg.change(old, boxes, scene)
                before = readings[0]
            w.write(misreg(light(compose(base, layers))))
    return out
