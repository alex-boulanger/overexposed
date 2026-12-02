"""Offline GPU render (ModernGL, headless) of the choir shader, one frame per video frame."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

SHADER = Path(__file__).parent / "shaders" / "choir.glsl"
VERT = """#version 410 core
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }
"""


def palette(rng: np.random.Generator) -> list[tuple[float, float, float]]:
    """Related hues per seed (human, songbird, seal) + a deep one for the bass, linear RGB."""
    h0 = rng.random()
    spread = rng.uniform(0.08, 0.33)
    hues = (h0, h0 + spread, h0 - spread, h0 + 0.5)
    sats = (rng.uniform(0.35, 0.6), rng.uniform(0.6, 0.9), rng.uniform(0.5, 0.8), rng.uniform(0.5, 0.8))
    vals = (1.0, 1.0, 1.0, 0.55)
    return [tuple(c**2.2 for c in colorsys.hsv_to_rgb(h % 1, s, v)) for h, s, v in zip(hues, sats, vals)]


@dataclass
class FrameData:
    """Per video frame, all real signals from the piece."""

    amp: np.ndarray  # (n, 4) loudness 0..1: lead, songbird, seal, bass
    choir: np.ndarray  # (n, 3) loudness 0..1: choir low, mid, high
    mouth: np.ndarray  # (n, 4) lead's simulated articulators 0..1: jaw, lip aperture, lip protrusion, tongue height
    creatures: np.ndarray  # (n, 4) simulation state 0..1: seal pulsing, bird two-voice spread, bird drive, alligator chaos
    arc: np.ndarray  # (n,) the composition's shape 0..1


MOUTH_KEYS = ("jaw", "lipAp", "lipProt", "tbY")


def articulators(artic: dict | None, n: int) -> np.ndarray:
    """Chimera's articulator tracks → (n, 4), each normalised over the piece (2nd-98th percentile)."""
    if artic is None:
        return np.zeros((n, 4))
    keys = artic["keys"]
    f = artic["frames"][:n]
    f = np.pad(f, ((0, n - len(f)), (0, 0)), mode="edge") if len(f) < n else f
    out = []
    for k in MOUTH_KEYS:
        x = f[:, keys.index(k)]
        lo, hi = np.percentile(x, [2, 98])
        out.append(np.clip((x - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros(n))
    return np.stack(out, axis=1)


ROUGH = {"songbird": "drive", "seal": "pulse", "alligator": "chaos", "elephant": "chaos"}  # 0..1 each


def creature_state(tele: dict[str, dict | None], n: int, cast: dict[str, str]) -> np.ndarray:
    """Creature telemetry (smoothed simulation params) → (n, 4) in 0..1, on the params' physical ranges:
    mid role's activity, high role's two-voice spread (songbird only), high role's activity, low role's."""

    def track(voice: str, key: str, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
        t = tele.get(voice)
        if t is None or key not in t["keys"]:
            return np.zeros(n)
        x = t["frames"][:n, t["keys"].index(key)]
        x = np.pad(x, (0, n - len(x)), mode="edge") if len(x) < n else x
        return np.clip((x - lo) / (hi - lo), 0, 1)

    return np.stack([
        track("seal", ROUGH[cast["seal"]]),
        np.abs(track("songbird", "interval", -12.0, 12.0) - 0.5) * 2 if cast["songbird"] == "songbird" else np.zeros(n),
        track("songbird", ROUGH[cast["songbird"]]),
        track("bass", ROUGH[cast["bass"]]),
    ], axis=1)


def frames(size: tuple[int, int], data: FrameData, rng: np.random.Generator,
           on_frame: Callable[[int], None] = lambda i: None) -> Iterator[np.ndarray]:
    """Yield BGR uint8 frames."""
    import moderngl

    w, h = size
    ctx = moderngl.create_standalone_context(require=410)
    try:
        prog = ctx.program(vertex_shader=VERT, fragment_shader=SHADER.read_text())
        vbo = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], np.float32).tobytes())  # one big triangle
        vao = ctx.vertex_array(prog, [(vbo, "2f", "pos")])
        fbo = ctx.simple_framebuffer((w, h), components=3)
        fbo.use()
        prog["uRes"].value = (w, h)
        prog["uSeed"].value = tuple(rng.uniform(-50, 50, 3))
        prog["uCol"].value = palette(rng)
        n = len(data.arc)
        f = lambda a, i: tuple(float(x) for x in a[i])  # noqa: E731
        for i in range(n):
            prog["uPhase"].value = i / n
            prog["uAmp"].value = f(data.amp, i)
            prog["uChoir"].value = f(data.choir, i)
            prog["uMouth"].value = f(data.mouth, i)
            prog["uCreature"].value = f(data.creatures, i)
            prog["uArc"].value = float(data.arc[i])
            vao.render(moderngl.TRIANGLES)
            buf = fbo.read(components=3, alignment=1)
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)[::-1]
            on_frame(i)
    finally:
        ctx.release()
