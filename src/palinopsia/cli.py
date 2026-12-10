"""palinopsia CLI: the machine reads the video; what it names becomes paper set with its words; it reads that page."""

from __future__ import annotations

import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Optional

import numpy as np
import typer
from rich.console import Console
from rich.progress import track

from autophagia.mark import bgr
from hyperopsia.glitch import Signals
from palinopsia import ink, look as looks
from palinopsia.light import Burn, Misregister, changes, video
from palinopsia.read import Mirage, Reading
from paraphasia.cli import _font, _global_glitch, _preset, _targets, _values
from shared.media import MediaError, VideoWriter, extract_audio, probe, read_frames, require_ffmpeg
from shared.reframe import Format, Reframer, ReframeMode, output_size

FPS = 24
GLANCES = 9  # frames read to place the crop
PEOPLE = {"person", "man", "woman", "boy", "girl", "child", "people", "face", "hand"}
PRESET_DIR = Path(__file__).parent / "presets"
DEFAULTS = {"generations": 3, "rate": 4.0, "burn": 2.0, "trail": 3.0, "glitch_intensity": 0.3, "glitch_overlay": 0.0,
            "second_ink": None, "black_and_white": None}

app = typer.Typer(add_completion=False, help="What the machine names becomes paper set with its words; it reads that page.")
console = Console()


@app.command()
def run(
    name: Annotated[str, typer.Argument(help="Video or folder in input/ (or a path). A folder: every video in it.")],
    seed: Annotated[Optional[int], typer.Option("--seed", help="Seed: paper, inks, type (a folder: N, N+1, …).")] = None,
    preset: Annotated[Optional[str], typer.Option("--preset", help="A preset (name in src/palinopsia/presets, or a YAML path); your options win.")] = None,
    generations: Annotated[Optional[int], typer.Option("--generations", min=1, max=6, help="Readings of its own page per look (3).")] = None,
    rate: Annotated[Optional[float], typer.Option("--rate", min=0.5, max=12, help="Looks per second (4).")] = None,
    burn: Annotated[Optional[float], typer.Option("--burn", min=0.2, help="Seconds of being said again for one stop toward white (2).")] = None,
    trail: Annotated[Optional[float], typer.Option("--trail", min=0.2, help="Seconds for what is no longer said to come back (3).")] = None,
    glitch_intensity: Annotated[Optional[float], typer.Option("--glitch-intensity", min=0, max=1, help="Misregistration where it changes its mind: how far and how long, 0 = none (0.3).")] = None,
    glitch_overlay: Annotated[Optional[float], typer.Option("--glitch-overlay", min=0, max=1, help="Light global pixel glitch over everything, 0 = none (0).")] = None,
    second_ink: Annotated[Optional[str], typer.Option("--second-ink", help=f"The misregistered ink: {', '.join(looks.SECONDS)} or RRGGBB (the seed picks).")] = None,
    font: Annotated[Optional[str], typer.Option("--font", help="A font file (a path, or a name in fonts/).")] = None,
    black_and_white: Annotated[Optional[bool], typer.Option("--black-and-white/--no-black-and-white", help="The video in black and white (the seed picks).")] = None,
    seconds: Annotated[Optional[float], typer.Option("--seconds", help="Only the first N seconds.", min=0.5)] = None,
    format: Annotated[Format, typer.Option("--format", help="reel (9:16) or post (4:5).")] = Format.reel,
    ratio: Annotated[Optional[str], typer.Option("--ratio", help="Any W:H, e.g. 1:1, 16:9 (overrides --format).")] = None,
) -> None:
    """Mirage reads the video; what it names becomes paper set with what it said; it reads that page, N times."""
    try:
        require_ffmpeg()
        spec = _preset(preset, PRESET_DIR, DEFAULTS) if preset else {}
        sources, out_dir = _targets(name)
        size = output_size(format, ratio=ratio)
        if second_ink:
            bgr(looks.SECONDS.get(second_ink, second_ink))
        typeface = str(_font(font)) if font else None
    except (MediaError, ValueError) as err:
        console.print(f"[bold red]ERROR[/] {err}")
        raise typer.Exit(1)
    eye = Mirage()
    failed = 0
    for i, src in enumerate(sources):
        s = seed + i if seed is not None else int(np.random.default_rng().integers(1_000_000))
        if len(sources) > 1:
            console.rule(f"{i + 1}/{len(sources)}  {src.name}")
        try:
            v = _values(spec, s, {"generations": generations, "rate": rate, "burn": burn, "trail": trail,
                                  "glitch_intensity": glitch_intensity, "glitch_overlay": glitch_overlay,
                                  "second_ink": second_ink, "black_and_white": black_and_white}, DEFAULTS)
            if preset:
                console.print(f"preset [bold]{preset}[/]  " + "  ".join(f"{k} {v[k]}" for k in spec))
            _render(src, s, out_dir, size, eye, seconds=seconds, font=typeface, **v)
        except (MediaError, ValueError) as err:
            console.print(f"[bold red]ERROR[/] {src.name}: {err}")
            failed += 1
    if failed:
        raise typer.Exit(1)


def compose(base: np.ndarray, layers: list[ink.Layer]) -> np.ndarray:
    """The video, each generation's page over it."""
    pic = base.astype(np.float32)
    for layer in layers:
        pic = layer.over(pic)
    return np.clip(pic, 0, 255).astype(np.uint8)


def _centre(src: Path, info, duration: float, eye: Mirage) -> tuple[float, float]:
    """Where the crop sits (source px): the middle of the people it reads over the clip, once."""
    at = []
    for frame in read_frames(src, width=info.width, height=info.height, fps=GLANCES / duration, duration=duration):
        people = [t.box for t in eye(frame).things if t.name in PEOPLE and t.score >= 0.4]
        if people:
            b = np.array(people, np.float32)
            at.append(((b[:, 0] + b[:, 2]).mean() / 2, (b[:, 1] + b[:, 3]).mean() / 2))
    return tuple(np.median(at, axis=0)) if at else (info.width / 2, info.height / 2)


def _render(src: Path, seed: int, out_dir: Path, size: tuple[int, int], eye: Mirage, seconds: float | None,
            generations: int, rate: float, burn: float, trail: float, glitch_intensity: float, glitch_overlay: float,
            second_ink: str | None, black_and_white: bool | None, font: str | None) -> None:
    t0 = time.perf_counter()
    info = probe(src)
    duration = min(info.duration, seconds or info.duration)
    lk = looks.draw(np.random.default_rng(seed))
    lk = replace(lk, **{k: v for k, v in {"bw": black_and_white, "font_file": font,
                                          "second": looks.SECONDS.get(second_ink, second_ink) if second_ink else None
                                          }.items() if v is not None})
    gens, every = int(generations), max(1, round(FPS / rate))
    console.print(f"{src.name}  seed [bold]{seed}[/]  {gens} generation{'s' * (gens > 1)}, {FPS / every:.1f} looks/s")
    console.print(f"[dim]look[/] {lk.describe()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"pali_{src.stem}_s{seed}.mp4"
    said, ownread, slips, burnt = Counter(), 0, 0, []
    quoted: list[str] = []
    with tempfile.TemporaryDirectory(prefix="pali_") as tmp:
        work = Path(tmp)
        audio = extract_audio(src, work / "audio.wav", duration=duration) if info.has_audio else None
        frame_r = Reframer((info.width, info.height), size, ReframeMode.crop, smoothing=0.0)
        focus = _centre(src, info, duration, eye)
        light = Burn(size, burn, trail)
        misreg = Misregister(size, FPS, glitch_intensity, bgr(lk.second), np.random.default_rng([seed, 1]))
        signals, before, layers, prev, items = Signals(), None, [], None, 0
        raw = work / "page.mp4" if glitch_overlay > 0 else out
        frames = read_frames(src, width=info.width, height=info.height, fps=FPS, duration=duration)
        with VideoWriter(raw, width=size[0], height=size[1], fps=FPS, audio=None if glitch_overlay > 0 else audio,
                         **({"crf": 10} if glitch_overlay > 0 else {})) as w:
            for i, frame in enumerate(track(frames, total=int(duration * FPS), description="reading", console=console, transient=True)):
                full = frame_r(frame, focus=focus)
                base = video(full, lk.bw)
                slipped = 0
                if i % every == 0:  # a look: read, set the page, read the page …
                    old = layers[0].type if layers else None  # what it said of the video, not of its own pages
                    readings, layers, written, own = [], [], [], []
                    pic = base
                    for k in range(gens):
                        r: Reading = eye(pic)
                        layer = ink.page(r, lk, written)
                        if k:
                            mine = [wd for wd in r.text if ink.own(wd.string, written)]
                            own += [wd.box for wd in mine]
                            quoted += [wd.string for wd in mine]
                        written += layer.written
                        readings.append(r)
                        layers.append(layer)
                        pic = compose(pic, [layer])
                    said.update(t.name for t in readings[0].things)
                    ownread += len(own)
                    burnt.append(light.step(readings, before, own, every / FPS))
                    boxes, scene = changes(before, readings[0])
                    slipped = misreg.change(old, boxes, scene)
                    slips += slipped
                    before = readings[0]
                    items = sum(layer.items for layer in layers)
                pic = misreg(light(compose(base, layers)))
                w.write(pic)
                moved = float(np.abs(full.astype(np.int16) - prev).mean()) if prev is not None else 0.0
                prev = full.astype(np.int16)
                signals.add(flow=moved, info=items, new_tracks=slipped)
        if glitch_overlay > 0:
            (work / "page.mp4").rename(work / "grid.mp4")
            _global_glitch(work / "grid.mp4", out, work, size, audio, signals, seed, glitch_overlay)
    if said:
        console.print(f"said: {', '.join(f'{n} ×{c}' for n, c in said.most_common(12))}{' …' if len(said) > 12 else ''}")
    if quoted:
        top = Counter(quoted).most_common(5)
        console.print(f"its own words read back {ownread}×, as: {', '.join(f'“{q}”' for q, _ in top)}")
    console.print(f"said again: {np.mean(burnt):.0%} of the picture on average  ·  {slips} misregistrations")
    console.print(f"[green]done[/] {out}  [dim]({time.perf_counter() - t0:.1f}s)[/]")
