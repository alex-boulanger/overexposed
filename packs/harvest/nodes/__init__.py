"""harvest: cut a long video into the extracts worth keeping (scene cuts, motion, faces, pauses in speech, onsets)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from core.lib.media import ffmpeg
from core.sources import splitter

from . import analyze, select


@splitter("harvest")
def harvest(src: Path, dest: Path, *, count: int = 5, length: float = 15.0, seed: int = 0) -> list[Path]:
    """Up to `count` extracts of about 0.6×length to length seconds, the most interesting ones, in time order."""
    lo, hi = max(1.0, round(length * 0.6, 1)), length
    work = Path(tempfile.mkdtemp(prefix="harvest_"))
    try:
        tl = analyze.analyze(src, work)
        extracts, _ = select.choose(tl, count, lo, hi, "auto", np.random.default_rng(seed))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out = []
    for k, e in enumerate(extracts, 1):
        clip = dest / f"{src.stem}_{k:02d}.mp4"
        k2 = 2
        while clip.exists():
            clip = dest / f"{src.stem}_{k:02d}_{k2}.mp4"
            k2 += 1
        part = clip.with_name(f".{clip.name}.part.mp4")
        ffmpeg("-ss", f"{e.start.t:.3f}", "-i", str(src), "-t", f"{e.length:.3f}", "-c:v", "libx264", "-preset",
               "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags",
               "+faststart", str(part))
        part.rename(clip)
        out.append(clip)
    return out
