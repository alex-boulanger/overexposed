"""A seeded HUD layout: where each panel sits, which ones show, how boxes and labels are drawn, the type,
the colours, the data chrome. One per run (and per generation: each re-processing pass draws a new one).

`fixed` is the original arrangement (stats top-left, minimap / palette / recognition top-right, histogram
bottom-right, ticker bottom-left, brackets, plain type, the debug palette).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

ANCHORS = ("tl", "tr", "bl", "br")  # corners only: the middle of the frame is where the action is
PANELS = ("stats", "minimap", "palette", "recognition", "histogram", "ticker")
PRESENCE = {"stats": 0.85, "minimap": 0.5, "palette": 0.6, "recognition": 0.7, "histogram": 0.6, "ticker": 0.8}
BOXES = ("bracket", "rect", "cross", "dots", "callout")
LABEL_AT = ("above", "inside", "below")
LABELS = ("upper", "lower", "hash", "hex")
FONTS = {"plain": cv2.FONT_HERSHEY_PLAIN, "simplex": cv2.FONT_HERSHEY_SIMPLEX, "duplex": cv2.FONT_HERSHEY_DUPLEX,
         "small": cv2.FONT_HERSHEY_COMPLEX_SMALL, "triplex": cv2.FONT_HERSHEY_TRIPLEX}
CHROME = {"rulers": 0.35, "timecode": 0.4, "centroid": 0.45}  # every one shows measured values
SCHEME_WEIGHTS = {"debug": 0.4, "terminal": 0.2, "corporate": 0.2, "error": 0.2}


@dataclass
class Layout:
    slots: dict[str, str]  # panel → anchor (absent = hidden)
    boxes: str = "bracket"
    label_at: str = "above"
    label: str = "upper"
    font: str = "plain"
    italic: bool = False
    upper: bool = True  # panel keys / titles in capitals
    scale: float = 1.0  # text + panel size
    margin: float = 36.0  # px at 1080
    chrome: set[str] = field(default_factory=set)
    scheme: str = "debug"
    hue: float = 0.0  # rotation of the scheme's hues (0..1)
    motion_arrows: bool = True

    @property
    def cv_font(self) -> int:
        return FONTS[self.font] | (cv2.FONT_ITALIC if self.italic else 0)

    def describe(self) -> str:
        panels = " ".join(f"{p}@{a}" for p, a in self.slots.items()) or "none"
        return (f"{self.scheme}{f'+{self.hue:.2f}' if self.hue else ''}  boxes={self.boxes}/{self.label_at}/{self.label}  "
                f"font={self.font}{'-italic' if self.italic else ''}×{self.scale:.2f}  panels={panels}"
                + (f"  chrome={','.join(sorted(self.chrome))}" if self.chrome else ""))


def keep(layout: Layout, n: int, rng: np.random.Generator) -> Layout:
    """The same layout with at most `n` panels (another tool's HUD shares the frame: less clutter) and no
    timecode panel."""
    names = sorted(layout.slots)
    kept = set(rng.choice(names, size=min(n, len(names)), replace=False).tolist()) if names else set()
    return replace(layout, slots={p: a for p, a in layout.slots.items() if p in kept},
                   chrome=layout.chrome - {"timecode"})


def fixed(scheme: str | None = None) -> Layout:
    return Layout(slots={"stats": "tl", "minimap": "tr", "palette": "tr", "recognition": "tr", "histogram": "br",
                         "ticker": "bl"}, scheme=scheme or "debug")


def draw_layout(rng: np.random.Generator, scheme: str | None = None) -> Layout:
    """A random layout. Panels sharing an anchor stack; everything shown is still measured data."""
    shown = [p for p in PANELS if rng.random() < PRESENCE[p]]
    order = list(rng.permutation(ANCHORS))
    slots = {}
    for i, p in enumerate(rng.permutation(shown)):  # spread first, then stack
        slots[str(p)] = order[i] if i < len(order) and rng.random() < 0.75 else str(rng.choice(order[:3]))
    pick = lambda opts, w=None: str(rng.choice(opts, p=w))  # noqa: E731
    return Layout(
        slots={p: slots[p] for p in PANELS if p in slots},
        boxes=pick(BOXES, [0.3, 0.2, 0.15, 0.1, 0.25]),
        label_at=pick(LABEL_AT, [0.55, 0.25, 0.2]),
        label=pick(LABELS),
        font=pick(list(FONTS), [0.3, 0.2, 0.15, 0.2, 0.15]),
        italic=bool(rng.random() < 0.15),
        upper=bool(rng.random() < 0.65),
        scale=float(rng.uniform(0.8, 1.3)),
        margin=float(rng.uniform(20, 72)),
        chrome={c for c, p in CHROME.items() if rng.random() < p},
        scheme=scheme or pick(list(SCHEME_WEIGHTS), list(SCHEME_WEIGHTS.values())),
        hue=0.0 if rng.random() < 0.3 else float(rng.random()),
    )
