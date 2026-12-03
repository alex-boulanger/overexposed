"""autophagia CLI: what moves leaves its wake, streaked along its motion and burnt in."""

from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Optional

import cv2
import numpy as np
import typer
from rich.console import Console
from rich.progress import track

from autophagia import look as looks
from autophagia import mark
from autophagia.wake import Wake
from shared.media import MediaError, VideoWriter, extract_audio, probe, read_frames, require_ffmpeg
from shared.reframe import Format, Reframer, ReframeMode, output_size
from paraphasia.cli import LOOK, RATE, _centre, _global_glitch, _preset, _targets, _values, loudness
from paraphasia.see import SURE, Eye, Memory
from hyperopsia.glitch import Signals

FPS = 24
PRESET_DIR = Path(__file__).parent / "presets"
DEFAULTS = {"burn": 2.0, "trail": 2.5, "glitch_overlay": 0.0, "colour": None, "black_and_white": False, "marks": True}
SEE = 2  # frames between two looks

app = typer.Typer(add_completion=False, help="What moves leaves its wake, streaked along its motion and burnt in.")
console = Console()


@app.command()
def run(
    name: Annotated[str, typer.Argument(help="Video or folder in input/ (or a path). A folder: every video in it.")],
    seed: Annotated[Optional[int], typer.Option("--seed", help="Seed: colour, overflow, streaks, words (a folder: N, N+1, …).")] = None,
    preset: Annotated[Optional[str], typer.Option("--preset", help="A preset (name in src/autophagia/presets, or a YAML path); your options win.")] = None,
    trail: Annotated[Optional[float], typer.Option("--trail", min=0.2, help="Seconds a wake stays (2.5).")] = None,
    burn: Annotated[Optional[float], typer.Option("--burn", min=0.2, help="Seconds a wake stays for one stop of light (2).")] = None,
    glitch_overlay: Annotated[Optional[float], typer.Option("--glitch-overlay", min=0, max=1, help="Light global glitch over the finished picture, 0 = none (0).")] = None,
    colour: Annotated[Optional[str], typer.Option("--colour", help=f"The one colour: {', '.join(mark.COLOURS)} or RRGGBB (default: the seed picks).")] = None,
    black_and_white: Annotated[Optional[bool], typer.Option("--black-and-white/--no-black-and-white", help="Everything but the one colour in black and white (off).")] = None,
    marks: Annotated[Optional[bool], typer.Option("--marks/--no-marks", help="x/y of things in the video, named by what the machine sees there in the output (on).")] = None,
    seconds: Annotated[Optional[float], typer.Option("--seconds", help="Only the first N seconds.", min=0.5)] = None,
    format: Annotated[Format, typer.Option("--format", help="reel (9:16) or post (4:5).")] = Format.reel,
    ratio: Annotated[Optional[str], typer.Option("--ratio", help="Any W:H, e.g. 1:1, 16:9 (overrides --format).")] = None,
) -> None:
    """Only what moves writes: its wake stays, streaked along the way it went, pushed on by the motion, burnt in."""
    try:
        require_ffmpeg()
        spec = _preset(preset, PRESET_DIR, DEFAULTS) if preset else {}
        sources, out_dir = _targets(name)
        size = output_size(format, ratio=ratio)
        if colour:
            mark.bgr(colour)
    except (MediaError, ValueError) as err:
        console.print(f"[bold red]ERROR[/] {err}")
        raise typer.Exit(1)
    failed = 0
    for i, src in enumerate(sources):
        s = seed + i if seed is not None else int(np.random.default_rng().integers(1_000_000))
        if len(sources) > 1:
            console.rule(f"{i + 1}/{len(sources)}  {src.name}")
        try:
            v = _values(spec, s, {"burn": burn, "trail": trail, "glitch_overlay": glitch_overlay, "colour": colour,
                                  "black_and_white": black_and_white, "marks": marks}, DEFAULTS)
            if preset:
                console.print(f"preset [bold]{preset}[/]  " + "  ".join(f"{k} {v[k]}" for k in spec))
            _render(src, s, out_dir, size, seconds=seconds, **v)
        except (MediaError, ValueError) as err:
            console.print(f"[bold red]ERROR[/] {src.name}: {err}")
            failed += 1
    if failed:
        raise typer.Exit(1)


def _loud(level: np.ndarray) -> np.ndarray:
    """dB → 0..1, for this clip (quiet: 0.5)."""
    if not len(level):
        return np.full(1, 0.5)
    lo, hi = np.percentile(level, [10, 95])
    return np.clip((level - lo) / max(hi - lo, 3.0), 0, 1)


def _render(src: Path, seed: int, out_dir: Path, size: tuple[int, int], burn: float, trail: float, glitch_overlay: float,
            seconds: float | None, colour: str | None, black_and_white: bool, marks: bool) -> None:
    t0 = time.perf_counter()
    info = probe(src)
    duration = min(info.duration, seconds or info.duration)
    lk = replace(looks.draw(np.random.default_rng(seed)), bw=black_and_white)
    if colour:
        lk = replace(lk, colour=mark.bgr(colour))
    console.print(f"{src.name}  seed [bold]{seed}[/]")
    console.print(f"[dim]look[/] {lk.describe()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"auto_{src.stem}_s{seed}.mp4"
    with tempfile.TemporaryDirectory(prefix="auto_") as tmp:
        work = Path(tmp)
        audio = extract_audio(src, work / "audio.wav", duration=duration) if info.has_audio else None
        level = loudness(src, work, duration) if audio else np.zeros(0)
        wake = Wake(size, FPS, lk, np.random.default_rng([seed, 1]), burn, trail)
        loud = _loud(level)
        eye, memory, named = Eye(), Memory(), Memory()  # where things are (the video), what they are (the picture made)
        marker = mark.Marker(size, lk.colour, lk.style)
        k = LOOK / max(size)
        look = (int(size[0] * k) // 2 * 2, int(size[1] * k) // 2 * 2)
        words: dict[str, int] = {}
        raw = work / "grid.mp4" if glitch_overlay > 0 else out
        frame_r = Reframer((info.width, info.height), size, ReframeMode.crop, smoothing=0.0)
        focus = _centre(src, info, duration, eye)
        signals, frozen, moved = Signals(), [], []
        things: list = []
        made = None
        frames = read_frames(src, width=info.width, height=info.height, fps=FPS, duration=duration)
        with VideoWriter(raw, width=size[0], height=size[1], fps=FPS, audio=None if glitch_overlay > 0 else audio,
                         **({"crf": 10} if glitch_overlay > 0 else {})) as w:
            for i, frame in enumerate(track(frames, total=int(duration * FPS), description="moving", console=console, transient=True)):
                t, at = i / FPS, int(i / FPS * RATE)
                full = frame_r(frame, focus=focus)
                live = looks.seen(full.astype(np.float32), lk)
                if marks and i % SEE == 0:  # where things are: in the video; what they are: in the picture it made
                    dt = SEE / FPS
                    real = cv2.resize(full, look, interpolation=cv2.INTER_AREA)
                    things = memory.step(real, eye(real), t, dt, SURE)
                    small = cv2.resize(made if made is not None else live, look, interpolation=cv2.INTER_AREA)
                    seen = named.step(small, eye(small), t, dt, SURE)  # no guesses: what it is sure of
                    marker.see(mark.rename(things, seen), dt)
                    for m in marker.marks.values():
                        words[m.word] = words.get(m.word, 0) + 1
                pic = wake.step(full, live, float(loud[min(len(loud) - 1, at)]))
                made = pic
                if marks:
                    pic = marker.draw(pic)
                w.write(pic)
                frozen.append(float(wake.shown.mean()))
                moved.append(float(wake.moving.mean()))
                signals.add(flow=10 * moved[-1], info=len(things), new_tracks=0)
        if glitch_overlay > 0:
            _global_glitch(raw, out, work, size, audio, signals, seed, glitch_overlay)
    if words:
        top = sorted(words, key=words.get, reverse=True)
        console.print(f"{len(words)} words: {', '.join(top[:12])}{' …' if len(top) > 12 else ''}")
    console.print(f"moving: {np.mean(moved):.0%} of the picture on average  ·  wakes: {np.mean(frozen):.0%} on average, {np.max(frozen):.0%} at most")
    console.print(f"[green]done[/] {out}  [dim]({time.perf_counter() - t0:.1f}s)[/]")
