"""Footage in: a YouTube link or a file → sources/, then cut into clips/<name>/.

Sources are copied in once (the original is never touched) so everything lives under ~/Documents/overexposed.
How a source is cut: `whole` (as it is), `parts` (N equal parts), or a splitter a pack registers (e.g. harvest).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

from core import paths
from core.lib.media import ffmpeg, probe, require_ffmpeg

Splitter = Callable[..., list[Path]]  # (src, dest folder, *, count, length, seed) → clips
SPLITTERS: dict[str, Splitter] = {}


def splitter(name: str) -> Callable[[Splitter], Splitter]:
    def register(fn: Splitter) -> Splitter:
        SPLITTERS[name] = fn
        return fn

    return register


def is_url(s: str) -> bool:
    return s.startswith(("http://", "https://"))


def fetch(source: str, max_height: int = 1080, report: Callable[[str], None] = lambda _m: None) -> Path:
    """A link → downloaded into sources/; a file → copied into sources/ (once). → its path in sources/."""
    require_ffmpeg()
    paths.ensure()
    if is_url(source):
        return _download(source, max_height, report)
    src = Path(source).expanduser()
    if not src.is_file():
        raise ValueError(f"not found: {source}")
    if src.resolve().parent == paths.SOURCES.resolve():
        return src
    dest = paths.SOURCES / f"{paths.slug(src.stem)}{src.suffix.lower()}"
    if dest.exists() and dest.stat().st_size == src.stat().st_size:
        return dest
    dest = paths.fresh(dest)
    report(f"copying {src.name}")
    shutil.copy2(src, dest)
    return dest


def cut(src: Path, how: str = "whole", *, parts: int = 4, count: int = 5, length: float = 15.0, seed: int = 0,
        report: Callable[[str], None] = lambda _m: None) -> list[Path]:
    """A source → clips in clips/<its name>/. Existing clips are kept: new ones get new names."""
    require_ffmpeg()
    from core.packs import load

    load()
    dest = paths.CLIPS / src.stem
    dest.mkdir(parents=True, exist_ok=True)
    info = probe(src)
    if how == "whole":
        out = paths.fresh(dest / f"{src.stem}.mp4")
        report("whole")
        _cut(src, 0.0, info.duration, out)
        clips = [out]
    elif how == "parts":
        step = info.duration / parts
        clips = []
        for k in range(parts):
            report(f"part {k + 1}/{parts}")
            out = paths.fresh(dest / f"{src.stem}_{k + 1:02d}.mp4")
            _cut(src, k * step, min(info.duration, (k + 1) * step), out)
            clips.append(out)
    elif how in SPLITTERS:
        report(how)
        clips = SPLITTERS[how](src, dest, count=count, length=length, seed=seed)
    else:
        raise ValueError(f"cut must be whole, parts or one of: {', '.join(SPLITTERS) or 'none'}")
    (dest / "source.json").write_text(json.dumps({"source": str(src), "how": how}, indent=2))
    return clips


def _cut(src: Path, a: float, b: float, out: Path) -> None:
    """Frame-accurate extract (re-encoded), with its sound (sound is read as a signal by some looks, never exported)."""
    part = out.with_name(f".{out.name}.part.mp4")
    ffmpeg("-ss", f"{a:.3f}", "-i", str(src), "-t", f"{b - a:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(part))
    part.rename(out)


def _download(url: str, height: int, report: Callable[[str], None]) -> Path:
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    title = info.get("title") or info.get("id") or "video"
    out = paths.SOURCES / f"{paths.slug(title)}.mp4"
    if out.exists():
        return out
    report(f"downloading {title}")
    fmt = f"bv*[height<={height}][vcodec^=avc1]+ba[ext=m4a]/bv*[height<={height}]+ba/b[height<={height}]/b"
    opts = {"format": fmt, "merge_output_format": "mp4", "outtmpl": str(out.with_suffix(".%(ext)s")),
            "noplaylist": True, "quiet": True, "noprogress": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    if not out.exists():
        raise ValueError(f"the download gave no mp4 for {url}")
    return out


def sources() -> list[dict]:
    """Every source with its clips, newest first."""
    paths.ensure()
    out = []
    for src in sorted(paths.videos(paths.SOURCES), key=lambda p: p.stat().st_mtime, reverse=True):
        clips = paths.videos(paths.CLIPS / src.stem) if (paths.CLIPS / src.stem).is_dir() else []
        out.append({"name": src.stem, "path": str(src), "clips": [str(c) for c in clips]})
    return out
