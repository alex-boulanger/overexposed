"""Chimera plumbing: the chimera-tools binaries (creatures, singer, speaker) and generated voices."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CHIMERA_DIR = ROOT / "vendor" / "chimera"
TOOLS_DIR = ROOT / "crates" / "chimera-tools"
_BIN = TOOLS_DIR / "target" / "release"
CREATURES, SINGER, SPEAKER = _BIN / "chimera-creatures", _BIN / "chimera-singer", _BIN / "chimera-speaker"
FS = 48000


class SynthError(RuntimeError):
    pass


def run(cmd: list[str], cwd: Path | None = None) -> None:
    out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if out.returncode:
        raise SynthError(f"{Path(cmd[0]).name} failed: {(out.stderr or out.stdout).strip()[-800:]}")


def ensure_binaries() -> None:
    """Build the renderers on first use (needs cargo)."""
    if not (CHIMERA_DIR / "Cargo.toml").exists():
        raise SynthError(f"Chimera missing: clone https://github.com/jamesondh/chimera-vocal-synth into {CHIMERA_DIR}")
    if shutil.which("cargo"):  # incremental: a no-op when up to date, rebuilds after a source change
        run(["cargo", "build", "--release", "-q"], cwd=TOOLS_DIR)
    elif not all(b.exists() for b in (CREATURES, SINGER, SPEAKER)):
        raise SynthError("cargo not found: install Rust (https://rustup.rs) to build Chimera")


BODIES = ("male", "female", "child")


@dataclass
class Singer:
    """One generated voice: anatomy (blend of the three bodies) and source (Chimera's VoiceSource fields)."""
    female: float
    child: float
    source: dict[str, float]
    vibrato: float  # cents on held vowels

    @property
    def body(self) -> dict[str, float]:
        return {"female": self.female, "child": self.child}


def singer(rng: np.random.Generator, preset: str) -> Singer:
    """A random person near a body preset: anything from a breathy child to a pressed, rough baritone."""
    f, c = {"male": (rng.uniform(0, 0.4), rng.uniform(0, 0.15)),
            "female": (rng.uniform(0.6, 1), rng.uniform(0, 0.35)),
            "child": (rng.uniform(0, 1), rng.uniform(0.55, 1))}[preset]
    source = {
        "pressure": float(rng.uniform(7, 12)),
        "tension": float(rng.uniform(0.3, 0.85)),
        "breathiness": float(rng.uniform(0.03, 0.5) ** 1.3),
        "roughness": float(rng.uniform(0, 0.35) ** 1.5),
        "fry": float(rng.uniform(0, 0.25) * (1 - c) * (rng.random() < 0.4)),
        "brightness": float(rng.uniform(0.1, 0.6)),
        "drift": float(rng.uniform(3, 14)),
        "vibratoRate": float(rng.uniform(4.5, 6.8)),
    }
    return Singer(float(f), float(c), source, vibrato=float(rng.uniform(8, 45)))


def speaker(rng: np.random.Generator, preset: str) -> Singer:
    """A random person for speech: a singer's body and source, made less sung (no steady vibrato, a looser,
    breathier, slightly uneven voice: a perfectly periodic source is what sounds robotic)."""
    who = singer(rng, preset)
    src = dict(who.source)
    src["breathiness"] = min(0.6, src["breathiness"] + 0.06)
    src["tension"] = src["tension"] * 0.85
    src["roughness"] = max(0.06, src["roughness"])
    src["drift"] = max(8.0, src["drift"])
    src["glide"] = 0.03  # s: pitch follows the measured contour closely (the default 60 ms lags into vowels)
    return Singer(who.female, who.child, src, who.vibrato)


def resample(frames: np.ndarray, rate: float, to: float, seconds: float) -> np.ndarray:
    """Linear resample of (n, k) tracks to `to` Hz over `seconds` (holding the last value)."""
    t_src = np.arange(len(frames)) / rate
    t_dst = np.arange(int(round(seconds * to))) / to
    return np.stack([np.interp(t_dst, t_src, frames[:, j]) for j in range(frames.shape[1])], axis=1)


def fit(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))
