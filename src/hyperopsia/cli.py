from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

from hyperopsia import pipeline
from hyperopsia.config import MAX_DURATION, list_presets, load_config
from hyperopsia.ffmpeg import HyperopsiaError, ffmpeg_version, has_encoder, probe, require_ffmpeg
from hyperopsia.reframe import Format, ReframeMode

INPUT_DIR, OUTPUT_DIR = Path("input"), Path("output")
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}

app = typer.Typer(add_completion=False, help="Computer vision maxxing.")
console = Console()


def _fail(err: Exception) -> None:
    console.print(f"[bold red]ERROR[/] {err}")
    raise typer.Exit(1)


def _csv(v: str | None) -> list[str] | None:
    return [x.strip() for x in v.split(",") if x.strip()] if v else None


def _resolve_inputs(name: str | None) -> tuple[list[Path], Path]:
    """No name → every video in input/, → output/. A video (a path, or in input/) → it, → output/. A folder (a path,
    or in input/) → its videos, → output/<folder>/."""
    if name is None:
        files = sorted(p for p in INPUT_DIR.glob("*") if p.suffix.lower() in VIDEO_EXTS)
        if not files:
            raise HyperopsiaError(f"no videos in {INPUT_DIR}/")
        return files, OUTPUT_DIR
    for candidate in (Path(name), INPUT_DIR / name):
        if candidate.is_file():
            return [candidate], OUTPUT_DIR
        if candidate.is_dir():
            files = sorted(p for p in candidate.iterdir() if p.suffix.lower() in VIDEO_EXTS)
            if not files:
                raise HyperopsiaError(f"no videos in {candidate}/")
            return files, OUTPUT_DIR / candidate.name
    raise HyperopsiaError(f"not found: {name} (nor {INPUT_DIR / name})")


@app.command()
def run(
    name: Annotated[Optional[str], typer.Argument(help="Video or folder in input/ (or a path). Omit for all of input/.")] = None,
    doctor_: Annotated[bool, typer.Option("--doctor", help="Check the local environment, then stop.")] = False,
    models_: Annotated[bool, typer.Option("--download-models", help="Download all model weights into models/ (then offline), then stop.")] = False,
    probe_: Annotated[bool, typer.Option("--probe", help="Show the inputs' info and whether they fit 60 s, then stop.")] = False,
    preset: Annotated[str, typer.Option("--preset", help="Preset name or YAML path.")] = "default",
    format: Annotated[Optional[Format], typer.Option("--format", help="reel (9:16, default) or post (4:5).")] = None,
    ratio: Annotated[Optional[str], typer.Option("--ratio", help="Any W:H, e.g. 1:1, 16:9 (overrides --format).")] = None,
    reframe: Annotated[Optional[ReframeMode], typer.Option("--reframe", help="crop or blurfill.")] = None,
    fps: Annotated[Optional[float], typer.Option("--fps", help="Output fps (max 30).")] = None,
    trim: Annotated[Optional[bool], typer.Option("--trim", help="Cut inputs longer than 60s.")] = None,
    draft: Annotated[Optional[bool], typer.Option("--draft", help="Half res, 12fps.")] = None,
    seed: Annotated[Optional[int], typer.Option("--seed")] = None,
    keep: Annotated[Optional[bool], typer.Option("--keep", help="Keep intermediates in runs/.")] = None,
    use_cache: Annotated[Optional[bool], typer.Option("--cache/--no-cache", help="Reuse cached analysis.")] = None,
    density: Annotated[Optional[float], typer.Option("--density", help="How much gets drawn (0-3).")] = None,
    hallucination: Annotated[Optional[float], typer.Option("--hallucination", help="0 sane, 1 detect everything.")] = None,
    palette: Annotated[Optional[str], typer.Option("--palette", help="debug, terminal, corporate, error (default: the layout picks).")] = None,
    overlay: Annotated[Optional[str], typer.Option("--overlay", hidden=True,
                                                   help="Another tool's HUD layer (colour | alpha video), drawn over ours.")] = None,
    reserve: Annotated[Optional[str], typer.Option("--reserve", hidden=True,
                                                   help="x,y,w,h (shares): another tool's HUD box (xenolalia's).")] = None,
    layout: Annotated[Optional[str], typer.Option("--layout", help="seed (a new HUD layout per run) or fixed.")] = None,
    only: Annotated[Optional[str], typer.Option("--only", help="Comma list of modules to run.")] = None,
    off: Annotated[Optional[str], typer.Option("--off", help="Comma list of modules to disable.")] = None,
    glitch_step: Annotated[Optional[str], typer.Option("--glitch-step", help="Comma list of glitch steps, or 'none'.")] = None,
    glitch_intensity: Annotated[Optional[float], typer.Option("--glitch-intensity", help="Glitch strength (0-1).")] = None,
    glitch_overlay: Annotated[Optional[float], typer.Option("--glitch-overlay", help="Light glitch over image+HUD, relative to --glitch-intensity (0-1, 0 = clean HUD).")] = None,
    glitch_audio: Annotated[Optional[float], typer.Option("--glitch-audio", help="Audio glitch, relative to --glitch-intensity (0-1, 0 = clean).")] = None,
    glitch_chaos: Annotated[Optional[bool], typer.Option("--glitch-chaos", help="Visual glitch jumps between 0 and --glitch-intensity.")] = None,
    feedback: Annotated[Optional[float], typer.Option("--feedback", help="Previous frame fed back into the image (0-0.95).")] = None,
    feedback_mode: Annotated[Optional[str], typer.Option("--feedback-mode", help="zoom, rotate, flow, none.")] = None,
    echo: Annotated[Optional[float], typer.Option("--echo", help="Previous frame mixed into what detectors see (0-0.9).")] = None,
    generations: Annotated[Optional[int], typer.Option("--generations", help="Re-process the glitched output N times (1-8).")] = None,
    anchor: Annotated[Optional[float], typer.Option("--anchor", help="Source share always mixed back in (0.05-1).")] = None,
) -> None:
    """Process video(s) from input/ into output/."""
    if doctor_:
        return doctor()
    if models_:
        return models()
    if probe_:
        return probe_cmd(name)
    try:
        cfg = load_config(
            preset, format=format, ratio=ratio, reframe=reframe, fps=fps, trim=trim, draft=draft, seed=seed,
            keep_intermediates=keep, cache=use_cache, density=density, hallucination=hallucination, palette=palette, layout=layout, overlay=overlay, reserve=None if reserve is None else tuple(float(v) for v in reserve.split(",")),
            only=_csv(only), off=_csv(off), glitch_intensity=glitch_intensity, glitch_overlay=glitch_overlay, glitch_audio=glitch_audio, glitch_chaos=glitch_chaos,
            feedback=feedback, feedback_mode=feedback_mode, echo=echo, generations=generations, anchor=anchor,
            glitch_step=None if glitch_step is None else ([] if glitch_step == "none" else _csv(glitch_step)),
        )
        inputs, out_dir = _resolve_inputs(name)
    except (HyperopsiaError, ValueError) as err:
        _fail(err)
    failed = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in inputs:
        output = out_dir / f"{src.stem}_{time.strftime('%Y%m%d-%H%M%S')}.mp4"
        console.print(f"[bold]{src.name}[/]")
        t0 = time.perf_counter()
        try:
            pipeline.run(src, output, cfg, console)
            console.print(f"[green]done[/] {output}  [dim]({time.perf_counter() - t0:.1f}s)[/]")
        except (HyperopsiaError, ValueError) as err:
            console.print(f"[bold red]ERROR[/] {err}")
            failed += 1
    if failed:
        raise typer.Exit(1)


def probe_cmd(name: str | None) -> None:
    """Show input info and whether it fits the 60s limit."""
    try:
        require_ffmpeg()
        infos = [probe(p) for p in _resolve_inputs(name)[0]]
    except HyperopsiaError as err:
        _fail(err)
    for info in infos:
        ok = info.duration <= MAX_DURATION + 0.05
        console.print(
            f"{info.path.name}  {info.width}x{info.height}  {info.fps:.2f}fps  {info.duration:.2f}s  "
            f"audio={'yes' if info.has_audio else 'no'}  "
            + ("[green]ok[/]" if ok else f"[red]too long (> {MAX_DURATION:.0f}s, use --trim)[/]")
        )


def doctor() -> None:
    """Check the local environment."""
    console.print(f"python   {platform.python_version()} ({platform.machine()})")
    try:
        require_ffmpeg()
        console.print(f"ffmpeg   {ffmpeg_version()}")
        console.print(f"libx264  {'[green]yes[/]' if has_encoder('libx264') else '[red]missing[/]'}")
    except HyperopsiaError as err:
        console.print(f"ffmpeg   [red]{err}[/]")
    console.print(f"presets  {', '.join(list_presets())}")
    try:
        from hyperopsia.device import best_device

        console.print(f"device   {best_device()}")
    except ImportError:
        console.print("device   [red]torch missing[/]")


def models() -> None:
    """Download all model weights into models/ (then everything runs offline)."""
    from hyperopsia import analyze
    from hyperopsia.device import best_device

    with console.status("downloading / loading models"):
        built = analyze.build({})
    console.print(f"device   {best_device()}")
    console.print(f"modules  {' '.join(a.name for a in built)}")
