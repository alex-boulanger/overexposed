"""hud: what the machine sees, drawn over the picture (hyperopsia's analysis and HUD, without its glitch)."""

from __future__ import annotations

import traceback
from functools import lru_cache

import cv2
import numpy as np

from core.node import Ctx, Param, node

from . import analyze
from .analyze import FrameCtx
from .render.hud import Renderer, composite
from .render.layout import draw_layout, fixed

P = "hud"
ANALYSIS = 640  # long side the detectors look at
ANALYSIS_SEED = 0  # the analysis is a measurement: the seed varies the look, not what is seen

SEES = {  # which detectors run
    "everything": [],
    "objects": ["edges", "corners", "orb", "lines"],  # yolo, pose, faces, words, flow, palette, stats
    "geometry": ["yolo", "yoloe", "pose", "faces", "cls", "clip"],  # no models: flow, edges, corners, lines…
    "motion": ["yolo", "yoloe", "pose", "faces", "cls", "clip", "edges", "corners", "orb", "lines", "palette"],
}


@lru_cache(maxsize=4)
def _analyzers(off: tuple[str, ...]):
    return analyze.build({name: {"enabled": False} for name in off})


@node(P, "hud", kind="frame", version=1, weight=2.0, params={
    "sees": Param("objects", choices=tuple(SEES), random=("everything", "objects", "objects", "geometry", "motion"),
                  help="which detectors run (geometry and motion need no model)"),
    "density": Param(1.0, 0.1, 3.0, random=(0.6, 1.8), help="how much is drawn"),
    "hallucination": Param(0.0, 0, 1, random=(0.0, 0.6), help="0 sane, 1 the machine sees everything"),
    "layout": Param("seed", choices=("seed", "fixed"), help="seed: panels, type and colours drawn from the seed"),
    "palette": Param("auto", choices=("auto", "debug", "terminal", "corporate", "error"),
                     random=("auto", "auto", "debug", "terminal", "corporate", "error")),
    "opacity": Param(1.0, 0, 1, random=(0.6, 1.0), help="of the HUD layer"),
    "glow": Param(True, help="masks, edges and the flow field lit into the picture under the HUD"),
})
def hud(ctx: Ctx, *, sees: str, density: float, hallucination: float, layout: str, palette: str, opacity: float,
        glow: bool):
    """Machine-vision HUD: boxes, masks, skeletons, words, flow, panels of measured data over the picture."""
    scheme = None if palette == "auto" else palette
    lay = fixed(scheme) if layout == "fixed" else draw_layout(np.random.default_rng([ctx.seed, 1]), scheme)
    renderer = Renderer(ctx.size, rng=np.random.default_rng(ctx.seed), layout=lay)
    mods = _analyzers(tuple(SEES[sees]))
    k = min(1.0, ANALYSIS / max(ctx.size))
    small_size = (round(ctx.width * k), round(ctx.height * k))
    rng = np.random.default_rng(ANALYSIS_SEED)
    for a in mods:  # a fresh clip: trackers and flow forget the last one
        if hasattr(a, "prev"):
            a.prev = None
    results: dict = {}
    idx = 0

    def step(frame: np.ndarray) -> np.ndarray:
        nonlocal idx
        small = cv2.resize(frame, small_size, interpolation=cv2.INTER_AREA)
        fc = FrameCtx(idx=idx, t=idx / ctx.fps, fps=ctx.fps, n_frames=ctx.frames, out_size=ctx.size,
                      scale=ctx.width / small_size[0], density=density, hallucination=hallucination, rng=rng,
                      results=results)
        errors: dict[str, str] = {}
        for a in mods:
            if idx % a.stride:
                continue
            try:
                results[a.name] = a(small, fc)
            except Exception as err:  # a broken detector becomes part of the picture
                results[a.name] = []
                errors[a.name] = f"{type(err).__name__}: {err}"
                if idx == 0:
                    traceback.print_exc(limit=2)
        idx += 1
        color, alpha = renderer.hud(results, fc, {}, errors)
        if opacity < 1:
            color = cv2.convertScaleAbs(color, alpha=opacity)
            alpha = cv2.convertScaleAbs(alpha, alpha=opacity)
        base = renderer.base(frame, results, fc) if glow else frame
        return composite(base, color, alpha)

    return step
