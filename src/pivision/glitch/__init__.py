"""Glitch stage.

1. base:  clean render → (genloss) → (datamosh/bytes via MPEG-4 Part 2) → (chroma)   full intensity
2. comp:  glitched base ⊕ clean HUD layer (premultiplied over)
3. top:   comp → (datamosh/bytes) on the same moments, fewer/shorter         intensity × top_glitch
4. final: + glitched audio → mp4
"""

from __future__ import annotations

from dataclasses import replace
import time
from pathlib import Path
from typing import Callable

import numpy as np

from pivision.ffmpeg import VideoWriter, read_frames
from pivision.glitch import video
from pivision.glitch.audio import glitch_audio
from pivision.glitch.plan import Events, Signals, plan
from pivision.render.hud import composite

STEPS = ("genloss", "datamosh", "bytes", "chroma", "audio")
MAX_GENLOSS_PASSES = 6
HUD_LOSSLESS = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]

__all__ = ["HUD_LOSSLESS", "STEPS", "Events", "Signals", "apply"]


def _mosh(src: Path, work: Path, name: str, events: Events, *, steps: list[str], fps: float,
          intensity: float, rng: np.random.Generator, encoded: bool = False) -> tuple[Path, list[str] | None, dict]:
    """MPEG-4 Part 2 round trip with I-frame drops, P-frame blooms and byte corruption.

    `encoded`: `src` is already the clean m4v (see `_keyframes`).
    """
    if "datamosh" not in steps and "bytes" not in steps:
        return src, None, {}
    rep: dict = {}
    m4v = src if encoded else video.encode_m4v(src, work / f"{name}_clean.m4v", fps=fps,
                                               keyframes=_keyframes(events, steps))
    header, vops = video.split_vops(m4v.read_bytes())
    rep["vops"] = {"count": len(vops), "i_frames": sum(video.vop_type(v) == video.I_VOP for v in vops)}
    if "datamosh" in steps:
        vops, rep["datamosh"] = video.datamosh(vops, events)
    if "bytes" in steps:
        vops, rep["bytes_corrupted"] = video.corrupt_bytes(vops, events.load, intensity, rng)
    out = video.write_m4v(work / f"{name}_glitched.m4v", header, vops)
    return out, ["-f", "m4v", "-r", f"{fps}"], rep


def _keyframes(events: Events, steps: list[str]) -> list[int]:
    return events.keyframes if "datamosh" in steps else []


def _lighter(events: Events, k: float, rng: np.random.Generator) -> Events:
    """Same moments as the base, fewer and shorter (keyframes kept → it heals fast)."""
    return replace(
        events,
        drops=[d for d in events.drops if rng.random() < k],
        blooms=[(f, max(1, round(n * k))) for f, n in events.blooms if rng.random() < k],
    )


def apply(
    render: Path, hud: Path, output: Path, work: Path, *, steps: list[str], signals: Signals,
    audio: Path | None, fps: float, size: tuple[int, int], intensity: float, top_glitch: float, crf: int,
    audio_glitch: float = 1.0,
    rng: np.random.Generator, status: Callable[[str], None] = lambda s: None,
) -> dict:
    n = len(signals)
    w, h = size
    events = plan(signals, fps, intensity, rng)
    report: dict = {"steps": steps, "intensity": intensity, "top_glitch": top_glitch, "events": events.to_json()}
    timing: dict[str, float] = report.setdefault("seconds", {})
    clock = {"name": None, "t": time.perf_counter()}
    _status = status

    def status(msg: str) -> None:  # noqa: F811 - wraps the caller's status with per-stage timing
        now = time.perf_counter()
        if clock["name"]:
            timing[clock["name"]] = round(now - clock["t"], 2)
        clock.update(name=msg, t=now)
        _status(msg)

    # ── base: full glitch ──
    src = render
    if "genloss" in steps and (passes := round(intensity * MAX_GENLOSS_PASSES)):
        status(f"genloss ×{passes}")
        src = video.genloss(src, work, passes=passes, size=size)
        report["genloss_passes"] = passes
    status("mosh base")
    base_src, base_args, report["base"] = _mosh(src, work, "base", events, steps=steps, fps=fps,
                                                intensity=intensity, rng=rng)
    applied = report["base"].get("datamosh", {"dropped": [], "bloomed": []})
    events.drops, events.blooms = applied["dropped"], applied["bloomed"]  # what really happened

    if audio is not None and "audio" in steps and audio_glitch > 0:
        status("audio")
        a_events = events if audio_glitch >= 1 else _lighter(events, audio_glitch, rng)  # fewer stutters / bursts
        audio, report["audio"] = glitch_audio(audio, work, a_events, fps=fps, intensity=intensity * audio_glitch, rng=rng)

    top_steps = [s for s in steps if s in ("datamosh", "bytes")]
    top = top_glitch > 0 and bool(top_steps)

    # ── composite: glitched base + clean HUD ──
    status("composite")
    chroma = "chroma" in steps
    dur = n / fps + 1
    base_frames = read_frames(base_src, width=w, height=h, fps=fps, duration=dur, input_args=base_args, tolerant=True)
    hud_frames = read_frames(hud, width=2 * w, height=h, fps=fps, duration=dur)
    comp_path = work / "top_clean.m4v"
    last = np.zeros((h, w, 3), np.uint8)
    if top:  # straight into the MPEG-4 encoder for the light global glitch
        writer = VideoWriter(comp_path, width=w, height=h, fps=fps, codec_args=video.m4v_args(fps, _keyframes(events, top_steps)))
    else:
        writer = VideoWriter(output, width=w, height=h, fps=fps, audio=audio, crf=crf)
    with writer:
        for i in range(n):
            last = next(base_frames, last)  # corrupted streams may decode short: hold the last frame
            frame = video.chroma_abuse(last, intensity * float(events.load[i]) ** 2) if chroma else last
            packed = next(hud_frames)
            writer.write(composite(frame, packed[:, :w], packed[:, w:, 1]))
    base_frames.close()
    hud_frames.close()
    if not top:
        status("done")
        return report

    # ── top: light global glitch over everything ──
    status("top glitch")
    top_src, top_args, report["top"] = _mosh(comp_path, work, "top", _lighter(events, top_glitch, rng), steps=top_steps,
                                             fps=fps, intensity=intensity * top_glitch, rng=rng, encoded=True)
    status("final encode")
    frames = read_frames(top_src, width=w, height=h, fps=fps, duration=dur, input_args=top_args, tolerant=True)
    with VideoWriter(output, width=w, height=h, fps=fps, audio=audio, crf=crf) as writer:
        for _ in range(n):
            last = next(frames, last)
            writer.write(last)
    frames.close()
    status("done")
    return report
