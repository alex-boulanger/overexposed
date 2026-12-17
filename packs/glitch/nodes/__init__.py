"""glitch: codec-level breakage. Datamosh, generation loss, chroma abuse, video feedback."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import numpy as np

from core.lib.media import VideoWriter, read_frames
from core.node import Ctx, Param, node

from . import feedback as fb
from . import motion, video
from .plan import chaos as chaos_curve, plan

LOSSLESS = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]
P = "glitch"


@node(P, "datamosh", kind="clip", version=1, weight=2.0, params={
    "intensity": Param(0.6, 0, 1, random=(0.45, 0.95), help="how much breaks: dropped keyframes, held motion"),
    "bytes": Param(False, random=(False, False, True), help="also corrupt bytes of the bitstream"),
    "chaos": Param(False, random=(False, True), help="the breakage jumps between none and full"),
})
def datamosh(ctx: Ctx, src: Path, out: Path, *, intensity: float, bytes: bool, chaos: bool) -> Path:
    """Keyframes dropped where things move: the picture melts into the motion of what comes next."""
    if intensity <= 0:
        return src
    sig = motion.measure(src, ctx.size, ctx.fps, ctx.frames)
    ctx.progress(0.3)
    level = chaos_curve(len(sig), ctx.fps, intensity, np.random.default_rng([ctx.seed, 2])) if chaos else None
    events = plan(sig, ctx.fps, intensity, ctx.rng, level=level)
    steps = ["datamosh", "bytes"] if bytes else ["datamosh"]
    m4v, args, _ = video.mosh_bitstream(src, ctx.work, "mosh", events, steps=steps, fps=ctx.fps,
                                        intensity=level if level is not None else intensity, rng=ctx.rng)
    ctx.progress(0.6)
    with closing(read_frames(m4v, width=ctx.width, height=ctx.height, fps=ctx.fps, duration=ctx.duration + 1,
                             input_args=args, tolerant=True)) as frames, \
            VideoWriter(out, width=ctx.width, height=ctx.height, fps=ctx.fps, codec_args=LOSSLESS) as w:
        last = next(frames, None)
        if last is None:
            raise ValueError("datamosh decoded no frames")
        w.write(last)
        for _ in range(1, ctx.frames):
            last = next(frames, last)
            w.write(last)
    return out


@node(P, "genloss", kind="clip", version=1, params={
    "passes": Param(2, 1, 6, random=(1, 4), help="lossy re-encodes in a row"),
})
def genloss(ctx: Ctx, src: Path, out: Path, *, passes: int) -> Path:
    """Generation loss: re-encoded again and again, a little smaller each time, until the codec shows."""
    return video.genloss(src, ctx.work, passes=passes, size=ctx.size)


@node(P, "chroma", kind="frame", version=1, params={
    "mode": Param("intensity", choices=("intensity", "offset"), help="misread the colour planes, or slide them"),
    "intensity": Param(0.35, 0, 1, random=(0.18, 0.6), help="intensity mode: how far the planes are misread"),
    "x": Param(0.0, -0.25, 0.25, random=(-0.08, 0.08), help="offset mode: horizontal slide (share of the width)"),
    "y": Param(0.0, -0.25, 0.25, help="offset mode: vertical slide"),
    "border": Param("wrap", choices=("wrap", "clamp")),
    "swap": Param(False, help="swap the two colour planes"),
})
def chroma(ctx: Ctx, *, mode: str, intensity: float, x: float, y: float, border: str, swap: bool):
    """The colour of the picture slides off its light: the image read with the wrong chroma planes."""
    if mode == "offset":
        return lambda f: video.chroma_offset(f, x, y, border, swap)
    return lambda f: video.chroma_abuse(f, intensity)


@node(P, "feedback", kind="frame", version=1, params={
    "amount": Param(0.55, 0, 0.95, random=(0.35, 0.75), help="how much of the last frame stays"),
    "mode": Param("zoom", choices=("zoom", "rotate", "none"), random=("zoom", "rotate", "none")),
})
def feedback(ctx: Ctx, *, amount: float, mode: str):
    """Each frame keeps a ghost of the last one, pushed a little: trails, tunnels."""
    prev = None

    def step(frame: np.ndarray) -> np.ndarray:
        nonlocal prev
        if prev is not None and amount > 0:
            frame = fb.mix(frame, fb.transform(prev, mode), amount)
        prev = frame
        return frame

    return step
