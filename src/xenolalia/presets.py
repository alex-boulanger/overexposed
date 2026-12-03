"""Presets for whole renders: fixed values, ranges and `random`, drawn from the run's seed.

    xenolalia:            # xenolalia's own options (names as in the CLI, with _)
      sing: random
      strangeness: [0.3, 0.6]
    hyperopsia:             # turned into hyperopsia options (implies --hyperopsia)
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

from shared.presets import GLITCH_STEPS, KEEP_ON, MODULES, RANDOM, draw  # noqa: F401 (shared by every tool)

PRESET_DIR = Path(__file__).parent / "presets"
def load(name: str) -> dict[str, dict[str, Any]]:
    path = Path(name) if name.endswith((".yaml", ".yml")) else PRESET_DIR / f"{name}.yaml"
    if not path.exists():
        names = ", ".join(sorted(p.stem for p in PRESET_DIR.glob("*.yaml")))
        raise ValueError(f"unknown preset '{name}' (available: {names})")
    data = yaml.safe_load(path.read_text()) or {}
    bad = set(data) - {"xenolalia", "hyperopsia"}
    if bad:
        raise ValueError(f"preset {path.name}: unknown sections {', '.join(sorted(bad))} (xenolalia, hyperopsia)")
    # YAML 1.1 reads the keys `off` / `on` as booleans: give them their names back
    named = lambda d: {({False: "off", True: "on"}[k] if isinstance(k, bool) else k): v for k, v in (d or {}).items()}  # noqa: E731
    return {k: named(data.get(k)) for k in ("xenolalia", "hyperopsia")}


def resolve(name: str, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """→ (xenolalia values, hyperopsia values), drawn for this seed (its own stream: the rest of the run's
    choices don't move)."""
    data = load(name)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    return ({k: draw(k, v, rng) for k, v in data["xenolalia"].items()},
            {k: draw(k, v, rng) for k, v in data["hyperopsia"].items()})


def hyperopsia_args(values: dict[str, Any]) -> list[str]:
    """hyperopsia values → its CLI options."""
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
    return "  ".join([f"{k} {fmt(v)}" for k, v in x.items()] + [f"hyperopsia:{k} {fmt(v) or '-'}" for k, v in p.items()])
