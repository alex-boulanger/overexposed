"""Presets for whole renders: fixed values, ranges and `random`, drawn from the run's seed.

    xenolalia:            # xenolalia's own options (names as in the CLI, with _)
      sing: random
      strangeness: [0.3, 0.6]
    pivision:             # turned into pivision options (implies --pivision)
      glitch_audio: 0
      glitch_intensity: [0, 0.5]
      glitch_step: random
      off: random

A value is fixed, a `[low, high]` range (uniform), a list of choices under `choice:`, or `random`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

PRESET_DIR = Path(__file__).parent / "presets"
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


def load(name: str) -> dict[str, dict[str, Any]]:
    path = Path(name) if name.endswith((".yaml", ".yml")) else PRESET_DIR / f"{name}.yaml"
    if not path.exists():
        names = ", ".join(sorted(p.stem for p in PRESET_DIR.glob("*.yaml")))
        raise ValueError(f"unknown preset '{name}' (available: {names})")
    data = yaml.safe_load(path.read_text()) or {}
    bad = set(data) - {"xenolalia", "pivision"}
    if bad:
        raise ValueError(f"preset {path.name}: unknown sections {', '.join(sorted(bad))} (xenolalia, pivision)")
    # YAML 1.1 reads the keys `off` / `on` as booleans: give them their names back
    named = lambda d: {({False: "off", True: "on"}[k] if isinstance(k, bool) else k): v for k, v in (d or {}).items()}  # noqa: E731
    return {k: named(data.get(k)) for k in ("xenolalia", "pivision")}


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


def resolve(name: str, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """→ (xenolalia values, pivision values), drawn for this seed (its own stream: the rest of the run's
    choices don't move)."""
    data = load(name)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    return ({k: draw(k, v, rng) for k, v in data["xenolalia"].items()},
            {k: draw(k, v, rng) for k, v in data["pivision"].items()})


def pivision_args(values: dict[str, Any]) -> list[str]:
    """pivision values → its CLI options."""
    args: list[str] = []
    for k, v in values.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                args.append(flag)
        elif isinstance(v, list):
            if k == "glitch_step" and not v:
                args += [flag, "none"]
            elif v:
                args += [flag, ",".join(map(str, v))]
        else:
            args += [flag, str(v)]
    return args


def describe(x: dict[str, Any], p: dict[str, Any]) -> str:
    fmt = lambda v: ",".join(map(str, v)) if isinstance(v, list) else str(v)  # noqa: E731
    return "  ".join([f"{k} {fmt(v)}" for k, v in x.items()] + [f"pivision:{k} {fmt(v) or '-'}" for k, v in p.items()])
