"""Where things live. Everything I make goes under ~/Documents/overexposed (OVEREXPOSED_HOME overrides it)."""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the repo
PACKS = ROOT / "packs"
FONTS = ROOT / "core" / "lib" / "fonts"

HOME = Path(os.environ.get("OVEREXPOSED_HOME", "~/Documents/overexposed")).expanduser()
SOURCES = HOME / "sources"  # whole videos, downloaded or copied in
CLIPS = HOME / "clips"  # short pieces cut from a source: clips/<source>/<source>_01.mp4
TAKES = HOME / "takes"  # draft proposals and their recipes (the contact sheet)
RENDERS = HOME / "renders"  # full-quality exports: never overwritten
CACHE = HOME / "cache"  # disposable
MODELS = HOME / "models"  # model weights, downloaded once

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


def ensure() -> None:
    for d in (SOURCES, CLIPS, TAKES, RENDERS, CACHE, MODELS):
        d.mkdir(parents=True, exist_ok=True)


def slug(text: str, most: int = 60) -> str:
    """Any title → a plain file name: ascii, lower case, words joined by _."""
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s[:most].rstrip("_") or "video"


def fresh(path: Path) -> Path:
    """`path`, or `name_2.ext`, `name_3.ext`… : never an existing file."""
    if not path.exists():
        return path
    k = 2
    while (p := path.with_name(f"{path.stem}_{k}{path.suffix}")).exists():
        k += 1
    return p


def videos(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."))
