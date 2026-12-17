"""Presets are saved chains: packs/<pack>/presets/<name>.yaml.

    # what it gives you
    chain:
    - node: glitch/datamosh
      params: {intensity: [0.4, 0.8], bytes: true}   # a value, a [low, high] range or {choice: [...]}
    - node: hud/hud

Ranges are drawn per seed, so one preset gives a family of takes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import yaml

from core import paths
from core.chain import Step
from core.lib.presets import draw
from core.node import find


@dataclass(frozen=True)
class Preset:
    pack: str
    name: str
    about: str
    chain: tuple[dict, ...]

    @property
    def key(self) -> str:
        return f"{self.pack}/{self.name}"

    def steps(self, rng: np.random.Generator) -> list[Step]:
        out = []
        for s in self.chain:
            n = find(s["node"])
            params = {k: draw(k, v, rng) for k, v in (s.get("params") or {}).items()}
            checked = n.settings(params)  # clamps types (a drawn 4.37 frames → 4), fails on a typo
            params = {k: checked[k] for k in params}
            out.append(Step(n.key, params, int(rng.integers(1_000_000))))
        return out


def presets() -> list[Preset]:
    out = []
    for f in sorted(paths.PACKS.glob("*/presets/*.yaml")):
        if f.parts[-3].startswith("_"):
            continue
        text = f.read_text()
        spec = yaml.safe_load(text) or {}
        if "chain" not in spec:
            continue
        about = " ".join(line.lstrip("# ").strip() for line in text.splitlines()[:1] if line.startswith("#"))
        out.append(Preset(f.parts[-3], f.stem, about, tuple(spec["chain"])))
    return out


def find_preset(name: str) -> Preset:
    hits = [p for p in presets() if name in (p.key, p.name)]
    if len(hits) != 1:
        known = ", ".join(p.key for p in presets())
        raise ValueError(f"{'ambiguous' if hits else 'unknown'} preset {name!r} (known: {known})")
    return hits[0]
