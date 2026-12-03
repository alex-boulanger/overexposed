"""Values drawn per seed, for every tool's presets: a fixed value, a `[low, high]` range (uniform), a list of choices
under `choice:`, or `random` (what it means, option by option, below)."""

from __future__ import annotations

from typing import Any

import numpy as np

GLITCH_STEPS = ("genloss", "datamosh", "bytes", "chroma", "audio")
MODULES = ("yolo", "yoloe", "pose", "faces", "cls", "clip", "flow", "edges", "corners", "orb", "lines", "palette", "stats")
KEEP_ON = 4  # `off: random` always leaves at least this many modules on


def _subset(rng: np.random.Generator, items: tuple[str, ...], p: float, least: int) -> list[str]:
    while True:
        picked = [x for x in items if rng.random() < p]
        if len(picked) >= least:
            return picked


RANDOM = {  # what `random` means, option by option
    "sing": lambda rng: round(float(rng.uniform(0, 1)), 2),
    "strangeness": lambda rng: round(float(rng.uniform(0, 1)), 2),
    "voice": lambda rng: str(rng.choice(["male", "female", "child"])),
    "hud": lambda rng: bool(rng.random() < 0.5),
    "glitch_intensity": lambda rng: round(float(rng.uniform(0, 1)), 2),
    "glitch_overlay": lambda rng: round(float(rng.uniform(0, 0.5)), 2),
    "glitch_audio": lambda rng: round(float(rng.uniform(0, 1)), 2),
    "glitch_chaos": lambda rng: bool(rng.random() < 0.5),
    "glitch_step": lambda rng: _subset(rng, GLITCH_STEPS, 0.55, 1),
    "off": lambda rng: [m for m in MODULES if m not in _subset(rng, MODULES, 0.65, KEEP_ON)],
    "density": lambda rng: round(float(rng.uniform(0.5, 2)), 2),
    "hallucination": lambda rng: round(float(rng.uniform(0, 1)), 2),
    "layout": lambda rng: str(rng.choice(["seed", "fixed"])),
    "palette": lambda rng: str(rng.choice(["debug", "terminal", "corporate", "error"])),
}


def draw(key: str, spec: Any, rng: np.random.Generator) -> Any:
    if spec == "random":
        if key not in RANDOM:
            raise ValueError(f"`{key}: random` isn't defined (random works for: {', '.join(sorted(RANDOM))})")
        return RANDOM[key](rng)
    if isinstance(spec, list) and len(spec) == 2 and all(isinstance(v, (int, float)) for v in spec):
        return round(float(rng.uniform(*spec)), 2)
    if isinstance(spec, dict) and "choice" in spec:
        v = spec["choice"][int(rng.integers(len(spec["choice"])))]
        return v
    return spec


def ranged(spec: Any) -> bool:
    """Is this a value to draw (rather than a fixed one)?"""
    return (spec == "random" or isinstance(spec, dict) and "choice" in spec
            or isinstance(spec, list) and len(spec) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in spec))
