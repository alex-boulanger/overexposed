"""paraphasia CLI: a video in, the words a machine has for it out."""

from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Optional

import cv2
import numpy as np
import typer
import yaml
from PIL import ImageFont
from rich.console import Console
from rich.progress import track

from shared.media import MediaError, VideoWriter, extract_audio, ffmpeg, probe, read_frames, require_ffmpeg
from shared.reframe import Format, Reframer, ReframeMode, output_size
from hyperopsia import glitch as mosh
from hyperopsia.glitch import Signals
from paraphasia import grid, look, see
from paraphasia.palette import PALETTES, pick
from shared.presets import draw

INPUT_DIR, OUTPUT_DIR, FONT_DIR = Path("input"), Path("output"), Path("fonts")
PRESET_DIR = Path(__file__).parent / "presets"
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
LOOK = 640  # long side the machine looks at
FPS = 12  # the cells tick
GLANCES = 9  # frames looked at to place the crop
RATE = 50  # Hz of the loudness track

app = typer.Typer(add_completion=False, help="The image replaced by the words a machine has for it.")
console = Console()


def _targets(name: str) -> tuple[list[Path], Path]:
    """A video → [it], output/. A folder (a path, or in input/) → its videos, output/<folder>/."""
    for p in (Path(name), INPUT_DIR / name):
        if p.is_file():
            return [p], OUTPUT_DIR
        if p.is_dir():
            files = sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTS)
            if not files:
                raise MediaError(f"no videos in {p}/")
            return files, OUTPUT_DIR / p.name
    raise MediaError(f"not found: {name} (nor {INPUT_DIR / name})")


DEFAULTS = {"palette": None, "invert": None, "burn": grid.BURN, "glitch_intensity": 0.5, "glitch_overlay": 0.25,
            "words": 0.5, "video": None, "temperament": None}


def _preset(name: str, folder: Path = PRESET_DIR, defaults: dict = DEFAULTS) -> dict:
    """option → a fixed value, a [low, high] range, or {choice: [...]}"""
    path = Path(name) if name.endswith((".yaml", ".yml")) else folder / f"{name}.yaml"
    if not path.exists():
        raise MediaError(f"unknown preset '{name}' (available: {', '.join(sorted(p.stem for p in folder.glob('*.yaml')))})")
    spec = yaml.safe_load(path.read_text()) or {}
    bad = set(spec) - set(defaults)
    if bad:
        raise MediaError(f"preset {path.name}: unknown options {', '.join(sorted(bad))} ({', '.join(defaults)})")
    return spec


def _values(spec: dict, seed: int, given: dict, defaults: dict = DEFAULTS) -> dict:
    """What was given, else what the preset draws for this seed, else the defaults."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    drawn = {k: draw(k, v, rng) for k, v in spec.items()}
    return {k: given[k] if given[k] is not None else drawn.get(k, d) for k, d in defaults.items()}


def _font(name: str) -> Path:
    """A font file: a path, or a name (with or without its extension) anywhere in fonts/."""
    inside = [p for p in sorted(FONT_DIR.rglob("*")) if p.suffix.lower() in (".ttf", ".otf", ".ttc") and name in (p.name, p.stem)]
    for p in (Path(name), *inside):
        if p.is_file():
            try:
                ImageFont.truetype(str(p), 20)
            except OSError:
                raise MediaError(f"not a font: {p}")
            return p
    raise MediaError(f"font not found: {name} (nor in {FONT_DIR}/)")


def loudness(src: Path, work: Path, duration: float) -> np.ndarray:
    """dB at RATE."""
    import soundfile as sf

    ffmpeg("-i", str(src), "-t", f"{duration:.3f}", "-vn", "-ac", "1", "-ar", "16000", str(work / "a.wav"))
    x, fs = sf.read(work / "a.wav", dtype="float32")
    hop = fs // RATE
    n = len(x) // hop
    return 10 * np.log10((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-9)


@app.command()
def run(
    name: Annotated[str, typer.Argument(help="Video or folder in input/ (or a path). A folder: every video in it.")],
    seed: Annotated[Optional[int], typer.Option("--seed", help="Seed: palette, inversion, grid, glitch (a folder: N, N+1, …).")] = None,
    words: Annotated[Optional[float], typer.Option("--words", min=0, max=1, help="Share of the possible words written, 0 = none (0.5).")] = None,
    video: Annotated[Optional[float], typer.Option("--video", min=0, max=1, help="Share of the grid that shows the video (default: the seed picks).")] = None,
    preset: Annotated[Optional[str], typer.Option("--preset", help="A preset (name in src/paraphasia/presets, or a YAML path); your options win.")] = None,
    temperament: Annotated[Optional[str], typer.Option("--temperament", help=f"Push the look to extremes: random, or {', '.join(look.TEMPERAMENTS)} (several: a,b).")] = None,
    palette: Annotated[Optional[str], typer.Option("--palette", help="A palette by name (default: the seed picks).")] = None,
    invert: Annotated[Optional[bool], typer.Option("--invert/--no-invert", help="The palette's colour negative (default: the seed picks).")] = None,
    font: Annotated[Optional[str], typer.Option("--font", help="A font file (a path, or a name in fonts/).")] = None,
    burn: Annotated[Optional[float], typer.Option("--burn", min=0.2, help=f"Seconds for a sure word, loud and still, to burn out ({grid.BURN}).")] = None,
    glitch_intensity: Annotated[Optional[float], typer.Option("--glitch-intensity", min=0, max=1, help="Cell glitch strength, 0 = none (0.5).")] = None,
    glitch_overlay: Annotated[Optional[float], typer.Option("--glitch-overlay", min=0, max=1, help="Light global glitch over the finished picture, 0 = none (0.25).")] = None,
    seconds: Annotated[Optional[float], typer.Option("--seconds", help="Only the first N seconds.", min=0.5)] = None,
    format: Annotated[Format, typer.Option("--format", help="reel (9:16) or post (4:5).")] = Format.reel,
    ratio: Annotated[Optional[str], typer.Option("--ratio", help="Any W:H, e.g. 1:1, 16:9 (overrides --format).")] = None,
) -> None:
    """A video as a grid of the machine's words: colour is motion, stillness burns out."""
    try:
        require_ffmpeg()
        if palette is not None and palette not in PALETTES:
            raise MediaError(f"--palette must be one of {', '.join(PALETTES)}")
        look.temperament(temperament, np.random.default_rng(0))  # a typo fails before any work
        typeface = _font(font) if font else None
        spec = _preset(preset) if preset else {}
        sources, out_dir = _targets(name)
        size = output_size(format, ratio=ratio)
    except (MediaError, ValueError) as err:
        console.print(f"[bold red]ERROR[/] {err}")
        raise typer.Exit(1)
    failed = 0
    for i, src in enumerate(sources):
        s = seed + i if seed is not None else int(np.random.default_rng().integers(1_000_000))
        if len(sources) > 1:
            console.rule(f"{i + 1}/{len(sources)}  {src.name}")
        try:
            v = _values(spec, s, {"palette": palette, "invert": invert, "burn": burn, "glitch_intensity": glitch_intensity,
                                  "glitch_overlay": glitch_overlay, "words": words, "video": video,
                                  "temperament": temperament})
            if preset:
                console.print(f"preset [bold]{preset}[/]  " + "  ".join(f"{k} {v[k]}" for k in spec))
            _render(src, s, out_dir, v["palette"], v["invert"], v["burn"], v["glitch_intensity"], seconds, size, typeface,
                    v["glitch_overlay"], v["words"], v["video"], v["temperament"], (words, video))
        except (MediaError, ValueError) as err:
            console.print(f"[bold red]ERROR[/] {src.name}: {err}")
            failed += 1
    if failed:
        raise typer.Exit(1)


def _render(src: Path, seed: int, out_dir: Path, palette: str | None, invert: bool | None, burn: float,
            glitch_intensity: float, seconds: float | None, size: tuple[int, int], font: Path | None = None,
            glitch_overlay: float = 0.25, words_share: float = 1.0, video: float | None = None,
            temperament: str | None = None, asked: tuple[float | None, float | None] = (None, None)) -> None:
    t0 = time.perf_counter()
    info = probe(src)
    rng = np.random.default_rng(seed)
    pal = pick(rng, palette, invert)
    cell = grid.CELLS[int(rng.choice(len(grid.CELLS), p=grid.OFTEN))]
    lk = replace(look.draw(rng), words=words_share)
    if video is not None:
        lk = replace(lk, open=video, reach=True, front=True)
    # its own stream: without a temperament nothing else that the seed draws moves
    trng = np.random.default_rng([seed, 8])
    names = look.temperament(temperament, trng)
    lk, pushed = look.push(lk, names, trng)
    cell = pushed or cell
    if asked[0] is not None:  # what was typed wins over the temperament
        lk = replace(lk, words=asked[0])
    if asked[1] is not None:
        lk = replace(lk, open=asked[1], reach=True, front=True)
    g = grid.Grid(size, cell, pal, np.random.default_rng([seed, 1]), glitch_intensity, burn, font, lk)
    duration = min(info.duration, seconds or info.duration)
    console.print(f"{src.name}  seed [bold]{seed}[/]  {pal.name}{' inverted' if pal.inverted else ''}  {g.nx}×{g.ny} cells{'  temperament [bold]' + ' + '.join(names) + '[/]' if names else ''}")
    console.print(f"[dim]look[/] {lk.describe()}  (pure: #{pal.hexa(pal.burn)})")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"para_{src.stem}_s{seed}.mp4"
    with tempfile.TemporaryDirectory(prefix="para_") as tmp:
        work = Path(tmp)
        audio = extract_audio(src, work / "audio.wav", duration=duration) if info.has_audio else None
        need = see.doubt(loudness(src, work, duration), RATE) if audio else np.full(1, 0.2)
        raw = work / "grid.mp4" if glitch_overlay > 0 else out
        words, burnt, signals = _write(src, info, raw, size, duration, None if glitch_overlay > 0 else audio, need, g)
        if glitch_overlay > 0:
            _global_glitch(raw, out, work, size, audio, signals, seed, glitch_overlay)
    top = sorted(words, key=words.get, reverse=True)
    console.print(f"{len(words)} words: {', '.join(top[:12])}{' …' if len(top) > 12 else ''}")
    console.print(f"burnt out: {np.mean(burnt):.0%} of the cells on average, {np.max(burnt):.0%} at worst  ·  {g.events} glitches")
    console.print(f"[green]done[/] {out}  [dim]({time.perf_counter() - t0:.1f}s)[/]")


def _centre(src: Path, info, duration: float, eye) -> tuple[float, float]:
    """Where the crop sits (source px): the middle of the people seen over the whole clip. Chosen once: a crop that
    follows them would be a camera move the video doesn't have."""
    k = LOOK / max(info.width, info.height)
    w, h = int(info.width * k) // 2 * 2, int(info.height * k) // 2 * 2
    at = []
    for frame in read_frames(src, width=w, height=h, fps=GLANCES / duration, duration=duration):
        people = [s.mask for s in eye(frame) if s.label == "person" and s.conf > 0.4]
        if people:
            ys, xs = np.where(np.any(people, axis=0))
            at.append((xs.mean() / w * info.width, ys.mean() / h * info.height))
    return tuple(np.median(at, axis=0)) if at else (info.width / 2, info.height / 2)


def _write(src: Path, info, out: Path, size: tuple[int, int], duration: float, audio: Path | None, need: np.ndarray,
           g: grid.Grid) -> tuple[dict[str, float], list[float], Signals]:
    eye, mem = see.Eye(), see.Memory()
    frame_r = Reframer((info.width, info.height), size, ReframeMode.crop, smoothing=0.0)
    k = LOOK / max(size)
    look = (int(size[0] * k) // 2 * 2, int(size[1] * k) // 2 * 2)
    words: dict[str, float] = {}
    burnt, signals, events = [], Signals(), 0
    focus = _centre(src, info, duration, eye)
    frames = read_frames(src, width=info.width, height=info.height, fps=FPS, duration=duration)
    with VideoWriter(out, width=size[0], height=size[1], fps=2 * FPS, audio=audio, **({} if audio else {"crf": 10})) as w:
        for i, frame in enumerate(track(frames, total=int(duration * FPS), description="reading", console=console, transient=True)):
            t = i / FPS
            full = frame_r(frame, focus=focus)
            img = cv2.resize(full, look, interpolation=cv2.INTER_AREA)
            seen = eye(img)
            th = float(need[min(len(need) - 1, int(t * RATE))])
            regions = mem.step(img, seen, t, 1 / FPS, th)
            loud = float(np.log(th / see.SURE) / np.log(see.DOUBT / see.SURE))
            g.step(img, regions, loud, t, 1 / FPS, mem.cut)
            pic = g.draw(regions, look, t, full)
            w.write(pic)
            w.write(pic)  # the cells tick at FPS, the file runs at twice that
            for j in range(2):  # what the global glitch feeds on: motion, number of things, breaks
                signals.add(flow=float(g.heat.mean()) * 10, info=len(regions), new_tracks=int(g.events > events and j == 0))
            events = g.events
            burnt.append(float((g.e > grid.GONE).mean()))
            for r in regions:
                words[r.word] = words.get(r.word, 0.0) + 1 / FPS
    return words, burnt, signals


def _global_glitch(raw: Path, out: Path, work: Path, size: tuple[int, int], audio: Path | None, signals: Signals, seed: int,
                   amount: float) -> None:
    """hyperopsia's datamosh and byte corruption, lightly, over everything. The sound stays clean."""
    w, h = size
    with VideoWriter(work / "none.mkv", width=2 * w, height=h, fps=2 * FPS, codec_args=mosh.HUD_LOSSLESS) as hud:
        blank = np.zeros((h, 2 * w, 3), np.uint8)
        for _ in range(len(signals)):
            hud.write(blank)
    mosh.apply(work / "grid.mp4", work / "none.mkv", out, work, steps=["datamosh", "bytes"], signals=signals, audio=audio,
               fps=2 * FPS, size=size, intensity=amount, top_glitch=0.0, crf=18, audio_glitch=0.0,
               rng=np.random.default_rng([seed, 2]))
