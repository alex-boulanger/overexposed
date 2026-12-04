"""ingest CLI: YouTube links → raw/<title>.mp4 (or raw/<title>_1.mp4 …), then harvest into input/<title>/ if asked."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Annotated, Optional

import numpy as np
import typer
from rich.console import Console

from harvest import select
from harvest.cli import DONE_DIR, RAW_DIR, _clock, harvest
from shared.media import MediaError, ffmpeg, probe, require_ffmpeg

app = typer.Typer(add_completion=False, help="YouTube links → mp4 in raw/, split in equal parts, harvested if asked.")
console = Console()


def slug(title: str, most: int = 60) -> str:
    """A title → a plain file name: ascii, lower case, words joined by _."""
    s = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s[:most].rstrip("_") or "video"


def bounds(duration: float, parts: int) -> list[tuple[float, float]]:
    """Equal parts: [(start, end)] s."""
    step = duration / parts
    return [(k * step, duration if k == parts - 1 else (k + 1) * step) for k in range(parts)]


def download(url: str, height: int, name: str | None = None) -> Path:
    """The video at its best up to `height` px, as mp4 (h264/aac when there is one) → raw/<name or title>.mp4."""
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    out = RAW_DIR / f"{name or slug(info.get('title') or info.get('id') or 'video')}.mp4"
    if out.exists():
        console.print(f"[dim]already there: {out}[/]")
        return out
    RAW_DIR.mkdir(exist_ok=True)
    fmt = (f"bv*[height<={height}][vcodec^=avc1]+ba[ext=m4a]/bv*[height<={height}]+ba/b[height<={height}]/b")
    opts = {"format": fmt, "merge_output_format": "mp4", "outtmpl": str(out.with_suffix(".%(ext)s")),
            "noplaylist": True, "quiet": True, "noprogress": True}
    with console.status(f"downloading {info.get('title', url)}"):
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    if not out.exists():
        raise MediaError(f"download gave no mp4 for {url}")
    return out


def copy(src: Path, a: float, b: float, out: Path) -> None:
    """Extract without re-encoding: instant, the cut lands on the nearest keyframe (harvest cuts exactly later)."""
    ffmpeg("-ss", f"{a:.3f}", "-i", str(src), "-t", f"{b - a:.3f}", "-c", "copy", "-map", "0",
           "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(out))


def split(src: Path, parts: int) -> list[Path]:
    """src → parts of equal length next to it (<name>_1.mp4 …); the whole moves to raw/done/."""
    duration = probe(src).duration
    outs = []
    with console.status(f"splitting in {parts}"):
        for k, (a, b) in enumerate(bounds(duration, parts), 1):
            out = src.with_name(f"{src.stem}_{k}.mp4")
            copy(src, a, b, out)
            outs.append(out)
            console.print(f"{out.name}  {_clock(a)} → {_clock(b)}")
    DONE_DIR.mkdir(parents=True, exist_ok=True)
    src.replace(DONE_DIR / src.name)
    return outs


@app.command()
def run(
    urls: Annotated[list[str], typer.Argument(help="One or more YouTube links.")],
    parts: Annotated[int, typer.Option("--parts", min=1, max=100, help="Split each video in N parts of equal length (1 = whole).")] = 1,
    name: Annotated[Optional[str], typer.Option("--name", help="Output name instead of the title (several links: <name>_1, <name>_2 …).")] = None,
    max_height: Annotated[int, typer.Option("--max-height", min=144, help="Best quality up to this height (px).")] = 1080,
    do_harvest: Annotated[bool, typer.Option("--harvest/--no-harvest", help="Then harvest each video (or part) into input/.")] = False,
    count: Annotated[int, typer.Option("--count", min=1, max=20, help="With --harvest: max extracts per video (or part).")] = 5,
    lo: Annotated[float, typer.Option("--min-length", min=1, help="With --harvest: shortest extract (s).")] = 30.0,
    hi: Annotated[float, typer.Option("--max-length", min=1, help="With --harvest: longest extract (s).")] = 60.0,
    by: Annotated[str, typer.Option("--cut-at", help="With --harvest: where cuts snap: auto, scene, speech, music.")] = "auto",
    seed: Annotated[Optional[int], typer.Option("--seed", help="With --harvest: picks among near-equal candidates.")] = None,
) -> None:
    """Each link → raw/<title>.mp4; with --parts, raw/<title>_1.mp4 … (the whole goes to raw/done/);
    with --harvest, all of them → input/<title>/<title>_1_01.mp4 …"""
    try:
        require_ffmpeg()
        if by not in select.BY:
            raise MediaError(f"--cut-at must be one of {', '.join(select.BY)}")
        if lo > hi:
            raise MediaError("--min-length is longer than --max-length")
    except MediaError as err:
        console.print(f"[bold red]ERROR[/] {err}")
        raise typer.Exit(1)
    seed = seed if seed is not None else int(np.random.default_rng().integers(1_000_000))
    failed = 0
    if name:
        name = Path(name).stem if name.endswith(".mp4") else name
        if "/" in name:
            console.print("[bold red]ERROR[/] --name is a file name, not a path")
            raise typer.Exit(1)
    for k, url in enumerate(urls, 1):
        try:
            src = download(url, max_height, name if not name or len(urls) == 1 else f"{name}_{k}")
            info = probe(src)
            console.print(f"[green]fetched[/] {src}  {_clock(info.duration)}  {info.width}×{info.height}")
            videos = split(src, parts) if parts > 1 else [src]
            if do_harvest:
                for v in videos:
                    harvest(v, count, lo, hi, by, seed, folder=src.stem)
        except Exception as err:  # yt-dlp raises its own errors
            console.print(f"[bold red]ERROR[/] {url}: {err}")
            failed += 1
    if failed:
        raise typer.Exit(1)


def main() -> None:
    app()
