"""What a seed decides about a render, once, before it starts. Every choice is a way of showing measured data."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

GROUNDS = {  # how the brightness steps are coloured
    "grey": 0.04,  # ink → paper
    "duo": 0.24,  # ink → one hue → paper
    "tri": 0.16,  # ink → two hues → paper
    "flat": 0.28,  # the palette's five colours by brightness, nothing in between
    "tinted": 0.08,  # ink → a paper dyed with a hue
    "regions": 0.2,  # every named thing has a hue of its own, what has no name is grey
}
ACCENTS = {  # what decides which few cells are coloured
    "motion": 0.35,  # the fastest, cooling through the hues
    "direction": 0.25,  # the fastest, by where they go
    "doubt": 0.2,  # the things the machine is least sure of
    "contour": 0.2,  # bands inside the outline of what moves most
}
BURNS = {"pure": 0.9, "paper": 0.1}  # what stillness burns to: the palette's pure colour, or its paper
WINDOWS = {  # which cells are windows onto the video itself
    "people": 0.4, "motion": 0.2, "sure": 0.2, "unnamed": 0.2,
}
WEIGHTS = {  # font weights, doubtful → sure
    ("Bold",): 0.2,
    ("SemiBold", "Bold"): 0.2,
    ("Medium", "Bold"): 0.2,
    ("Regular", "Medium", "SemiBold", "Bold"): 0.25,
    ("Light", "Regular", "Medium", "SemiBold", "Bold"): 0.15,
}
TEMPERS = {  # axis → its two extremes: what each pushes (a [low, high] range is drawn from), everything else stays as drawn
    "share": {
        "video": {"open": (0.75, 0.92), "reach": True, "front": True, "words": (0.03, 0.12)},
        "text": {"open": 0.0, "detail": (0.0, 0.3), "words": (0.9, 1.0)},
    },
    "size": {
        "huge": {"cell": ((45, 75), (36, 60))},
        "fine": {"cell": ((9, 15),)},
    },
    "colour": {
        "flood": {"accent": "doubt", "pure": True, "rare": (0.45, 0.7)},
        "bare": {"ground": "grey", "steps": 2, "rare": (0.01, 0.03)},
    },
}
TEMPERAMENTS = tuple(n for sides in TEMPERS.values() for n in sides)


@dataclass(frozen=True)
class Look:
    ground: str = "grey"
    accent: str = "motion"
    burn: str = "paper"
    weights: tuple[str, ...] = ("Medium",)
    order: tuple[int, int, int] = (0, 1, 2)  # which hue plays which part
    rare: float = 0.12  # share of the cells the accent may take
    pure: bool = False  # accents as flat colour, not shaded by the brightness
    steps: int = 6
    cool: float = 0.6  # s
    window: str = "none"
    open: float = 0.0  # share of the cells that may be windows
    reach: bool = False  # `open` was asked for: other cells join until it is reached
    front: bool = False  # the most burnt cells stay in front of the windows, in the share these leave
    words: float = 1.0  # share of the possible words that are written (a named thing keeps at least one)
    detail: float = 0.0  # 0..1: how much the video's fine light shades the other cells
    dark: float = 1.0  # curve of the brightness: 1 = as measured, more = most cells on the dark end

    def describe(self) -> str:
        w = self.weights[0] if len(self.weights) == 1 else f"{self.weights[0]}–{self.weights[-1]}"
        return (f"{self.ground} ground, {self.accent} accent{' flat' if self.pure else ''} ≤{self.rare:.0%}, burns to {self.burn}, "
                f"{self.steps} steps, dark {self.dark:.1f}, {w}, windows on {self.window} {'' if self.reach else '≤'}{self.open:.0%}, words {self.words:.0%}, detail {self.detail:.1f}")


def draw(rng: np.random.Generator) -> Look:
    def pick(d: dict):
        keys = list(d)
        return keys[int(rng.choice(len(keys), p=np.array(list(d.values())) / sum(d.values())))]

    return Look(
        ground=pick(GROUNDS), accent=pick(ACCENTS), burn=pick(BURNS), weights=pick(WEIGHTS),
        order=tuple(int(i) for i in rng.permutation(3)), rare=float(rng.uniform(0.06, 0.28)), pure=bool(rng.random() < 0.75),
        steps=int(rng.integers(3, 8)), cool=float(rng.uniform(0.3, 1.4)), window=pick(WINDOWS),
        open=float(rng.uniform(0.25, 0.5)), detail=float(rng.uniform(0.6, 1.0)), dark=float(rng.uniform(2.4, 3.6)),
    )


def temperament(asked: str | None, rng: np.random.Generator) -> list[str]:
    """"huge,text" → those; "random" → one or two, never two ends of one axis; None → none."""
    if asked is None:
        return []
    if asked == "random":
        axes = rng.permutation(list(TEMPERS))[: int(rng.integers(1, 3))]
        return [str(rng.choice(list(TEMPERS[a]))) for a in axes]
    names = [n.strip() for n in asked.split(",")]
    bad = [n for n in names if n not in TEMPERAMENTS]
    if bad:
        raise ValueError(f"unknown temperament {', '.join(bad)} (random, {', '.join(TEMPERAMENTS)})")
    for axis, sides in TEMPERS.items():
        if len({n for n in names if n in sides}) > 1:
            raise ValueError(f"temperaments {' and '.join(sides)} are opposites: pick one")
    return names


def push(look: Look, names: list[str], rng: np.random.Generator) -> tuple[Look, tuple[int, int] | None]:
    """The look taken to its extremes, and the cell size if one of them sets it."""
    cell = None
    for n in names:
        for key, v in next(s[n] for s in TEMPERS.values() if n in s).items():
            if key == "cell":
                cell = v[int(rng.integers(len(v)))]
            else:
                look = replace(look, **{key: float(rng.uniform(*v)) if isinstance(v, tuple) else v})
    return look, cell
