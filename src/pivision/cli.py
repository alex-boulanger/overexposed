from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

from pivision import pipeline
from pivision.config import MAX_DURATION, list_presets, load_config
from pivision.ffmpeg import PivisionError, ffmpeg_version, has_encoder, probe, require_ffmpeg
from pivision.reframe import Format, ReframeMode

INPUT_DIR, OUTPUT_DIR = Path("input"), Path("output")
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Computer vision maxxing.")
console = Console()


def _fail(err: Exception) -> None:
    console.print(f"[bold red]ERROR[/] {err}")
    raise typer.Exit(1)


def _csv(v: str | None) -> list[str] | None:
    return [x.strip() for x in v.split(",") if x.strip()] if v else None


def _resolve_inputs(name: str | None) -> list[Path]:
    """No name → every video in input/. Otherwise a path, or a file name inside input/."""
    if name is None:
        files = sorted(p for p in INPUT_DIR.glob("*") if p.suffix.lower() in VIDEO_EXTS)
        if not files:
            raise PivisionError(f"no videos in {INPUT_DIR}/")
        return files
    for candidate in (Path(name), INPUT_DIR / name):
        if candidate.is_file():
            return [candidate]
    raise PivisionError(f"not found: {name} (nor {INPUT_DIR / name})")


@app.command()
def run(
    name: Annotated[Optional[str], typer.Argument(help="Video in input/ (or a path). Omit to process all of input/.")] = None,
    preset: Annotated[str, typer.Option("-p", "--preset", help="Preset name or YAML path.")] = "default",
    format: Annotated[Optional[Format], typer.Option("--format", help="reel (9:16) or post (4:5).")] = None,
    ratio: Annotated[Optional[str], typer.Option("-r", "--ratio", help="Any W:H, e.g. 1:1, 16:9 (overrides --format).")] = None,
    reframe: Annotated[Optional[ReframeMode], typer.Option("--reframe", help="crop or blurfill.")] = None,
    fps: Annotated[Optional[float], typer.Option("--fps", help="Output fps (max 30).")] = None,
    trim: Annotated[Optional[bool], typer.Option("--trim", help="Cut inputs longer than 60s.")] = None,
    draft: Annotated[Optional[bool], typer.Option("--draft", help="Half res, 12fps.")] = None,
    seed: Annotated[Optional[int], typer.Option("--seed")] = None,
    keep: Annotated[Optional[bool], typer.Option("--keep", help="Keep intermediates in runs/.")] = None,
    use_cache: Annotated[Optional[bool], typer.Option("--cache/--no-cache", help="Reuse cached analysis.")] = None,
    density: Annotated[Optional[float], typer.Option("-d", "--density", help="How much gets drawn (0-3).")] = None,
    hallucination: Annotated[Optional[float], typer.Option("-H", "--hallucination", help="0 sane, 1 detect everything.")] = None,
    palette: Annotated[Optional[str], typer.Option("--palette", help="debug, terminal, corporate, error (default: the layout picks).")] = None,
    layout: Annotated[Optional[str], typer.Option("-L", "--layout", help="seed (a new HUD layout per run) or fixed.")] = None,
    only: Annotated[Optional[str], typer.Option("--only", help="Comma list of modules to run.")] = None,
    off: Annotated[Optional[str], typer.Option("--off", help="Comma list of modules to disable.")] = None,
    glitch: Annotated[Optional[str], typer.Option("--glitch", help="Comma list of glitch steps, or 'none'.")] = None,
    intensity: Annotated[Optional[float], typer.Option("-i", "--intensity", help="Glitch strength (0-1).")] = None,
    top_glitch: Annotated[Optional[float], typer.Option("-t", "--top-glitch", help="Light glitch over image+HUD, relative (0-1).")] = None,
    audio_glitch: Annotated[Optional[float], typer.Option("-A", "--audio-glitch", help="Audio glitch, relative (0-1, 0 = clean).")] = None,
    chaos_visual: Annotated[Optional[bool], typer.Option("--chaos-visual", help="Visual glitch jumps between 0 and -i.")] = None,
    feedback: Annotated[Optional[float], typer.Option("-f", "--feedback", help="Previous frame fed back into the image (0-0.95).")] = None,
    feedback_mode: Annotated[Optional[str], typer.Option("--feedback-mode", help="zoom, rotate, flow, none.")] = None,
    echo: Annotated[Optional[float], typer.Option("-e", "--echo", help="Previous frame mixed into what detectors see (0-0.9).")] = None,
    generations: Annotated[Optional[int], typer.Option("-g", "--generations", help="Re-process the glitched output N times (1-8).")] = None,
    anchor: Annotated[Optional[float], typer.Option("-a", "--anchor", help="Source share always mixed back in (0.05-1).")] = None,
) -> None:
    """Process video(s) from input/ into output/."""
    try:
        cfg = load_config(
            preset, format=format, ratio=ratio, reframe=reframe, fps=fps, trim=trim, draft=draft, seed=seed,
            keep_intermediates=keep, cache=use_cache, density=density, hallucination=hallucination, palette=palette, layout=layout,
            only=_csv(only), off=_csv(off), intensity=intensity, top_glitch=top_glitch, audio_glitch=audio_glitch, chaos_visual=chaos_visual,
            feedback=feedback, feedback_mode=feedback_mode, echo=echo, generations=generations, anchor=anchor,
            glitch=None if glitch is None else ([] if glitch == "none" else _csv(glitch)),
        )
        inputs = _resolve_inputs(name)
    except (PivisionError, ValueError) as err:
        _fail(err)
    failed = 0
    for src in inputs:
        output = OUTPUT_DIR / f"{src.stem}_{time.strftime('%Y%m%d-%H%M%S')}.mp4"
        console.print(f"[bold]{src.name}[/]")
        t0 = time.perf_counter()
        try:
            pipeline.run(src, output, cfg, console)
            console.print(f"[green]done[/] {output}  [dim]({time.perf_counter() - t0:.1f}s)[/]")
        except (PivisionError, ValueError) as err:
            console.print(f"[bold red]ERROR[/] {err}")
            failed += 1
    if failed:
        raise typer.Exit(1)


@app.command("probe")
def probe_cmd(
    name: Annotated[Optional[str], typer.Argument(help="Video in input/ (or a path). Omit for all.")] = None,
) -> None:
    """Show input info and whether it fits the 60s limit."""
    try:
        require_ffmpeg()
        infos = [probe(p) for p in _resolve_inputs(name)]
    except PivisionError as err:
        _fail(err)
    for info in infos:
        ok = info.duration <= MAX_DURATION + 0.05
        console.print(
            f"{info.path.name}  {info.width}x{info.height}  {info.fps:.2f}fps  {info.duration:.2f}s  "
            f"audio={'yes' if info.has_audio else 'no'}  "
            + ("[green]ok[/]" if ok else f"[red]too long (> {MAX_DURATION:.0f}s, use --trim)[/]")
        )


@app.command()
def doctor() -> None:
    """Check the local environment."""
    console.print(f"python   {platform.python_version()} ({platform.machine()})")
    try:
        require_ffmpeg()
        console.print(f"ffmpeg   {ffmpeg_version()}")
        console.print(f"libx264  {'[green]yes[/]' if has_encoder('libx264') else '[red]missing[/]'}")
    except PivisionError as err:
        console.print(f"ffmpeg   [red]{err}[/]")
    console.print(f"presets  {', '.join(list_presets())}")
    try:
        from pivision.device import best_device

        console.print(f"device   {best_device()}")
    except ImportError:
        console.print("device   [red]torch missing[/]")


@app.command()
def models() -> None:
    """Download all model weights into models/ (then everything runs offline)."""
    from pivision import analyze
    from pivision.device import best_device

    with console.status("downloading / loading models"):
        built = analyze.build({})
    console.print(f"device   {best_device()}")
    console.print(f"modules  {' '.join(a.name for a in built)}")
