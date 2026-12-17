"""Colours by name and the fonts that ship with the repo."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

from core.paths import FONTS as FONT_DIR

FIRA = FONT_DIR / "fira" / "ttf"
FONTS = ((str(FIRA / "FiraCode-Medium.ttf"), 0), ("/System/Library/Fonts/Menlo.ttc", 1),
         ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0))

COLOURS = {"orange": "FF4F00", "blue": "0026FF", "red": "FF1020", "yellow": "FFE600", "green": "00F060", "magenta": "FF00B8"}


def bgr(name: str) -> tuple[int, int, int]:
    """A colour's name, or RRGGBB → BGR."""
    h = COLOURS.get(name, name).lstrip("#")
    try:
        if len(h) != 6:
            raise ValueError
        return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))
    except ValueError:
        raise ValueError(f"colour must be RRGGBB or one of {', '.join(COLOURS)}") from None


@lru_cache(maxsize=64)
def bold(size: int) -> ImageFont.FreeTypeFont:
    """Fira Code Bold at `size` px (else the first monospace font found)."""
    path = FIRA / "FiraCode-Bold.ttf"
    if path.exists():
        return ImageFont.truetype(str(path), size)
    p, i = next((p, i) for p, i in FONTS if Path(p).exists())
    return ImageFont.truetype(p, size, index=i)


def find(name: str) -> Path:
    """A font file: a path, or a name (with or without its extension) anywhere in the repo's fonts."""
    inside = [p for p in sorted(FONT_DIR.rglob("*")) if p.suffix.lower() in (".ttf", ".otf", ".ttc") and name in (p.name, p.stem)]
    for p in (Path(name), *inside):
        if p.is_file():
            try:
                ImageFont.truetype(str(p), 20)
            except OSError:
                raise ValueError(f"not a font: {p}") from None
            return p
    raise ValueError(f"font not found: {name} (nor in {FONT_DIR}/)")
