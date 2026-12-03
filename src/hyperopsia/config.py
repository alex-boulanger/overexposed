"""Run config: YAML preset + CLI overrides, validated by pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, Field, field_validator

from shared.presets import draw, ranged
from hyperopsia.ffmpeg import HyperopsiaError
from hyperopsia.reframe import Format, ReframeMode

PRESETS_DIR = Path(__file__).parent / "presets"
MAX_DURATION = 60.0


class Config(BaseModel, extra="forbid"):
    format: Format = Format.reel
    ratio: str | None = None  # "W:H", overrides format (short side 1080 px)
    reframe: ReframeMode = ReframeMode.crop
    fps: float | None = Field(None, gt=0, le=30, description="None = source fps capped at 30")
    trim: bool = False  # truncate inputs longer than MAX_DURATION instead of rejecting
    draft: bool = False  # half res, 12 fps: fast iteration
    seed: int | None = None  # None = random each run (printed, saved in metadata)
    crf: int = Field(18, ge=0, le=51)
    keep_intermediates: bool = False
    cache: bool = True  # reuse analysis results when only the look changes
    density: float = Field(1.0, ge=0, le=3, description="how much gets drawn")
    hallucination: float = Field(0.0, ge=0, le=1, description="0 = sane thresholds, 1 = report everything")
    palette: str | None = None  # None: the layout picks (the debug palette with --layout fixed)
    reserve: tuple[float, float, float, float] | None = None  # x, y, w, h (shares): another tool's HUD box
    overlay: str | None = None  # another tool's HUD layer (packed colour | alpha video), drawn over ours
    layout: str = "seed"  # "seed": every run (and generation) draws its own HUD layout; "fixed": the classic one
    analysis_size: int = Field(640, ge=160, le=1920, description="long side (px) frames are analyzed at")
    modules: dict[str, dict[str, Any]] = {}
    glitch_step: list[str] = ["genloss", "datamosh", "bytes", "chroma", "audio"]
    glitch_intensity: float = Field(0.5, ge=0, le=1, description="glitch strength")
    glitch_overlay: float = Field(0.25, ge=0, le=1, description="light glitch over image+HUD, relative to intensity")
    glitch_audio: float = Field(1.0, ge=0, le=1, description="audio glitch, relative to intensity (0 = clean audio)")
    glitch_chaos: bool = False  # the visual glitch jumps between 0 and intensity over the clip
    feedback: float = Field(0.0, ge=0, le=0.95, description="previous composite fed into the next frame")
    feedback_mode: str = "zoom"
    echo: float = Field(0.0, ge=0, le=0.9, description="previous composite mixed into what the analyzers see")
    generations: int = Field(1, ge=1, le=8, description="glitched output re-processed as input")
    anchor: float = Field(0.15, ge=0.05, le=1, description="source share always mixed back in (never disappears)")
    drawn: dict[str, Any] = {}  # preset values drawn per seed (range, choice, random): resolved when the seed is known

    @field_validator("layout")
    @classmethod
    def _layout(cls, v: str) -> str:
        if v not in ("seed", "fixed"):
            raise ValueError(f"unknown layout '{v}' (seed, fixed)")
        return v

    @field_validator("feedback_mode")
    @classmethod
    def _fb_mode(cls, v: str) -> str:
        from hyperopsia.feedback import MODES

        if v not in MODES:
            raise ValueError(f"unknown feedback mode '{v}' (available: {', '.join(MODES)})")
        return v

    @field_validator("glitch_step")
    @classmethod
    def _glitch(cls, v: list[str]) -> list[str]:
        from hyperopsia.glitch import STEPS

        bad = set(v) - set(STEPS)
        if bad:
            raise ValueError(f"unknown glitch steps: {', '.join(sorted(bad))} (available: {', '.join(STEPS)})")
        return v

    @field_validator("ratio")
    @classmethod
    def _ratio(cls, v: str | None) -> str | None:
        from hyperopsia.reframe import parse_ratio

        if v:
            parse_ratio(v)
        return v or None

    @field_validator("palette")
    @classmethod
    def _palette(cls, v: str | None) -> str | None:
        from hyperopsia.render.palette import SCHEMES

        if v is not None and v not in SCHEMES:
            raise ValueError(f"unknown palette '{v}' (available: {', '.join(SCHEMES)})")
        return v


def resolve(cfg: Config) -> tuple[Config, dict[str, Any]]:
    """Draw the preset's ranges for this seed (its own stream: the rest of the run's choices don't move)."""
    if not cfg.drawn:
        return cfg, {}
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 7]))
    values = {k: draw(k, v, rng) for k, v in cfg.drawn.items()}
    return Config(**{**cfg.model_dump(), **values, "drawn": {}}), values


def list_presets() -> list[str]:
    return sorted(p.stem for p in PRESETS_DIR.glob("*.yaml"))


def load_config(preset: str = "default", **overrides: Any) -> Config:
    path = Path(preset)
    if not path.suffix:
        path = PRESETS_DIR / f"{preset}.yaml"
    if not path.exists():
        raise HyperopsiaError(f"unknown preset '{preset}' (available: {', '.join(list_presets())})")
    data = yaml.safe_load(path.read_text()) or {}
    data["drawn"] = {k: data.pop(k) for k in [k for k, v in data.items() if ranged(v)]}
    bad = set(data["drawn"]) - set(Config.model_fields)
    if bad:
        raise HyperopsiaError(f"preset {path.name}: unknown options {', '.join(sorted(bad))}")
    for k, v in overrides.items():  # what you typed wins
        if v is not None:
            data["drawn"].pop(k, None)
    data.update({k: v for k, v in overrides.items() if v is not None and k not in ("only", "off")})
    modules = data.setdefault("modules", {})
    from hyperopsia.analyze import REGISTRY

    bad = set(overrides.get("only") or []) | set(overrides.get("off") or [])
    if bad - set(REGISTRY):
        raise HyperopsiaError(f"unknown modules: {', '.join(sorted(bad - set(REGISTRY)))} (available: {', '.join(REGISTRY)})")
    if overrides.get("only"):
        for name in REGISTRY:
            modules.setdefault(name, {})["enabled"] = name in overrides["only"]
    for name in overrides.get("off") or []:
        modules.setdefault(name, {})["enabled"] = False
    return Config(**data)
