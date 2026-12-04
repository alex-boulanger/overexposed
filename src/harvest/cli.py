"""harvest CLI: long videos in raw/ → up to 5 extracts of 30-60 s in input/."""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path
from typing import Annotated, Optional

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from harvest import analyze, select
from shared.media import MediaError, ffmpeg, probe, require_ffmpeg

RAW_DIR, DONE_DIR, INPUT_DIR = Path("raw"), Path("raw/done"), Path("input")
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}

app = typer.Typer(add_completion=False, help="Cut long videos into the extracts worth keeping.")
console = Console()


def _inputs(name: str | None) -> list[Path]:
    if name is None:
        files = sorted(p for p in RAW_DIR.glob("*") if p.suffix.lower() in VIDEO_EXTS)
        if not files:
            raise MediaError(f"no videos in {RAW_DIR}/")
        return files
    for p in (Path(name), RAW_DIR / name):
        if p.is_file():
            return [p]
    raise MediaError(f"not found: {name} (nor {RAW_DIR / name})")


def cut(src: Path, a: float, b: float, out: Path) -> None:
    """Frame-accurate (re-encoded) extract."""
    ffmpeg("-ss", f"{a:.3f}", "-i", str(src), "-t", f"{b - a:.3f}", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out))


def _clock(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


@app.command()
def run(
    name: Annotated[Optional[str], typer.Argument(help="Video in raw/ (or a path). Omit for all of raw/.")] = None,
    n: Annotated[int, typer.Option("--count", help="Max extracts per video.", min=1, max=20)] = 5,
    lo: Annotated[float, typer.Option("--min-length", help="Shortest extract (s).", min=1)] = 30.0,
    hi: Annotated[float, typer.Option("--max-length", help="Longest extract (s).", min=1)] = 60.0,
    by: Annotated[str, typer.Option("--cut-at", help="Where cuts snap: auto, scene, speech (pauses), music (onsets).")] = "auto",
    seed: Annotated[Optional[int], typer.Option("--seed", help="Picks among near-equal candidates.")] = None,
) -> None:
    """Cut each long video into its best extracts → input/<name>/<name>_01.mp4 …; the original moves to raw/done/."""
    try:
        require_ffmpeg()
        if by not in select.BY:
            raise MediaError(f"--cut-at must be one of {', '.join(select.BY)}")
        if lo > hi:
            raise MediaError("--min-length is longer than --max-length")
        inputs = _inputs(name)
    except MediaError as err:
        console.print(f"[bold red]ERROR[/] {err}")
        raise typer.Exit(1)
    seed = seed if seed is not None else int(np.random.default_rng().integers(1_000_000))
    failed = 0
    for src in inputs:
        try:
            harvest(src, n, lo, hi, by, seed)
        except MediaError as err:
            console.print(f"[bold red]ERROR[/] {err}")
            failed += 1
    if failed:
        raise typer.Exit(1)


def harvest(src: Path, n: int = 5, lo: float = 30.0, hi: float = 60.0, by: str = "auto", seed: int = 0,
            folder: str | None = None) -> int:
    """One long video → its best extracts in input/<folder or its name>/; the original moves to raw/done/ if it was
    in raw/. → count."""
    t0 = time.perf_counter()
    dest = INPUT_DIR / (folder or src.stem)
    dest.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="harvest_"))
    try:
        info = probe(src)
        console.print(f"[bold]{src.name}[/]  {_clock(info.duration)}  seed {seed}")
        with console.status("watching and listening"):
            tl = analyze.analyze(src, work)
        extracts, kind = select.choose(tl, n, lo, hi, by, np.random.default_rng(seed))
        table = Table(box=None, pad_edge=False)
        for col in ("file", "from", "to", "length", "why"):
            table.add_column(col, style="dim" if col == "why" else None)
        with console.status("cutting"):
            for k, e in enumerate(extracts, 1):
                out = dest / f"{src.stem}_{k:02d}.mp4"
                cut(src, e.start.t, e.end.t, out)
                table.add_row(out.name, _clock(e.start.t), _clock(e.end.t), f"{e.length:.1f}s", ", ".join(e.reasons))
        console.print(f"audio: {kind}")
        console.print(table)
        if src.resolve().parent == RAW_DIR.resolve():
            DONE_DIR.mkdir(parents=True, exist_ok=True)
            src.replace(DONE_DIR / src.name)
        console.print(f"[green]done[/] {len(extracts)} extract(s) → {dest}/  [dim]({time.perf_counter() - t0:.1f}s)[/]")
        return len(extracts)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    app()
