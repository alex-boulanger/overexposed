"""The lab: the machine proposes takes, I keep some, it varies around what I keep.

A take is a recipe plus its draft video, in takes/<id>.json and takes/<id>.mp4. A final render goes to renders/,
named with the date, the clip and the seed, never overwritten, with its recipe beside it.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core import paths
from core.chain import Cancelled, Recipe, Step, run
from core.node import REGISTRY, Node, find
from core.packs import load
from core.presets import presets
from core.version import build

FAMILIES = {  # what "Propose" may draw from
    "all": None,
    "glitch": {"glitch"},
    "vision": {"hud"},
    "looks": "looks",
}


@dataclass
class Take:
    id: str
    recipe: Recipe
    why: str = "proposal"  # proposal, preset:<name>, more:<id>, vary:<id>, edit:<id>
    parent: str | None = None
    status: str = "queued"  # queued, running, done, failed, cancelled
    kept: bool = False
    created: float = field(default_factory=time.time)
    seconds: float | None = None
    error: str | None = None
    progress: dict[str, Any] = field(default_factory=dict)
    final: str | None = None  # path of the full-quality render, once made
    final_status: str | None = None  # queued, running, done, failed

    @property
    def video(self) -> Path:
        return paths.TAKES / f"{self.id}.mp4"

    def to_json(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "recipe"}
        return {**d, "recipe": self.recipe.to_json(), "chain": self.recipe.text(),
                "video": str(self.video) if self.video.exists() else None,
                "peek": str(paths.TAKES / f"{self.id}.peek.jpg") if self.progress.get("peek") else None}

    @classmethod
    def from_json(cls, d: dict) -> Take:
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**{**d, "recipe": Recipe.from_json(d["recipe"])})

    def save(self) -> None:
        paths.TAKES.mkdir(parents=True, exist_ok=True)
        f = paths.TAKES / f"{self.id}.json"
        tmp = f.with_name(f".{f.name}.part")
        tmp.write_text(json.dumps(self.to_json(), indent=2))
        os.replace(tmp, f)


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + f"-{int.from_bytes(os.urandom(2), 'big'):04x}"


def takes() -> list[Take]:
    paths.ensure()
    out = []
    for f in paths.TAKES.glob("*.json"):
        try:
            out.append(Take.from_json(json.loads(f.read_text())))
        except (ValueError, KeyError, TypeError):
            continue
    return sorted(out, key=lambda t: t.created, reverse=True)


def get(take_id: str) -> Take:
    f = paths.TAKES / f"{take_id}.json"
    if not f.exists():
        raise ValueError(f"no take {take_id}")
    return Take.from_json(json.loads(f.read_text()))


# ── proposing ─────────────────────────────────────────────────────────────────────────────────────────────


def propose(clips: list[str], count: int = 6, family: str = "all", seed: int | None = None,
            ratio: str = "9:16") -> list[Take]:
    """`count` new takes on `clips`: random chains, sometimes a preset. Saved as queued."""
    load()
    if not clips:
        raise ValueError("choose at least one clip")
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {', '.join(FAMILIES)}")
    seed = seed if seed is not None else int.from_bytes(os.urandom(4), "big")
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(clips))
    pool = [p for p in presets() if _in_family(p.chain, family)]
    out = []
    for i in range(count):
        clip = str(order[i % len(order)])
        if pool and rng.random() < 0.3:
            p = pool[int(rng.integers(len(pool)))]
            steps, why = p.steps(rng), f"preset:{p.key}"
        else:
            steps, why = _random_chain(rng, family), "proposal"
        t = Take(new_id() + f"-{i}", Recipe(clip, steps, int(rng.integers(1_000_000)), ratio), why)
        t.save()
        out.append(t)
    return out


def more(take_id: str, count: int = 4) -> list[Take]:
    """The same chain and settings, new seeds."""
    base = get(take_id)
    rng = np.random.default_rng()
    out = []
    for i in range(count):
        steps = [Step(s.node, dict(s.params), int(rng.integers(1_000_000)), s.on) for s in base.recipe.steps]
        r = Recipe(base.recipe.clip, steps, int(rng.integers(1_000_000)), base.recipe.ratio, base.recipe.start,
                   base.recipe.length)
        t = Take(new_id() + f"-{i}", r, f"more:{take_id}", take_id)
        t.save()
        out.append(t)
    return out


def vary(take_id: str, step: int | None = None, count: int = 4) -> list[Take]:
    """The same chain and seeds, settings of one step (or of a random one) drawn again."""
    load()
    base = get(take_id)
    rng = np.random.default_rng()
    out = []
    for i in range(count):
        steps = [Step(s.node, dict(s.params), s.seed, s.on) for s in base.recipe.steps]
        k = step if step is not None else int(rng.integers(len(steps)))
        n = find(steps[k].node)
        old = n.settings(steps[k].params)
        for _ in range(8):  # a draw that changes something
            params = n.draw(rng)
            if n.settings(params) != old:
                break
        steps[k].params = params
        r = Recipe(base.recipe.clip, steps, base.recipe.seed, base.recipe.ratio, base.recipe.start, base.recipe.length)
        t = Take(new_id() + f"-{i}", r, f"vary:{take_id}", take_id)
        t.save()
        out.append(t)
    return out


def edit(take_id: str, recipe: dict) -> Take:
    """A new take from an edited recipe (settings, order, steps on or off, added or removed)."""
    load()
    r = Recipe.from_json(recipe)
    r.check()
    t = Take(new_id(), r, f"edit:{take_id}", take_id)
    t.save()
    return t


def keep(take_id: str, kept: bool = True) -> Take:
    t = get(take_id)
    t.kept = kept
    t.save()
    return t


def forget(take_id: str) -> None:
    """Delete a draft take that isn't kept (its final render, if any, stays in renders/)."""
    t = get(take_id)
    if t.kept:
        raise ValueError("a kept take isn't deleted: unkeep it first")
    t.video.unlink(missing_ok=True)
    (paths.TAKES / f"{take_id}.json").unlink(missing_ok=True)


# ── rendering ─────────────────────────────────────────────────────────────────────────────────────────────


class _Peek:
    """Keeps <take>.peek.jpg showing the frame being made, at most twice a second."""

    def __init__(self, t: Take) -> None:
        self.t, self.n, self.last, self.wrote = t, 0, 0.0, False
        self.path = paths.TAKES / f"{t.id}.peek.jpg"

    def __call__(self, frame, read: bool = False) -> None:
        if read and self.wrote:  # once output exists, show only output
            return
        now = time.monotonic()
        if now - self.last < 0.5 and not (not read and not self.wrote):
            return
        self.wrote = self.wrote or not read
        self.last = now
        import cv2

        h, w = frame.shape[:2]
        k = min(1.0, 480 / max(h, w))
        small = cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else frame
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        part = self.path.with_name(f".{self.path.name}.part")
        part.write_bytes(buf.tobytes())
        os.replace(part, self.path)
        self.n += 1
        self.t.progress = {**self.t.progress, "peek": self.n, "peek_src": read}
        self.t.save()

    def __enter__(self) -> _Peek:
        from core.lib import media

        media.PEEK = self
        return self

    def __exit__(self, *exc) -> None:
        from core.lib import media

        media.PEEK = None
        self.path.unlink(missing_ok=True)


def render_draft(take_id: str, cancelled: Callable[[], bool] = lambda: False) -> Take:
    t = get(take_id)
    t.status, t.error, t.progress = "running", None, {}
    t.save()
    t0 = time.perf_counter()

    def report(step: int, fraction: float, label: str) -> None:
        t.progress = {**t.progress, "step": step, "of": len([s for s in t.recipe.steps if s.on]),
                      "fraction": round(fraction, 3), "label": label}
        t.save()

    try:
        with _Peek(t):
            run(t.recipe, t.video, final=False, report=report, cancelled=cancelled)
        t.status = "done"
    except Cancelled:
        t.status = "cancelled"
    except Exception as err:
        t.status, t.error = "failed", f"{type(err).__name__}: {err}"
    t.seconds, t.progress = round(time.perf_counter() - t0, 1), {}
    t.save()
    return t


def render_final(take_id: str, cancelled: Callable[[], bool] = lambda: False) -> Take:
    t = get(take_id)
    clip = Path(t.recipe.clip)
    dest = paths.fresh(paths.RENDERS / f"{time.strftime('%Y%m%d')}_{clip.stem}_{t.recipe.seed}.mp4")
    t.final_status, t.progress = "running", {}
    t.save()

    def report(step: int, fraction: float, label: str) -> None:
        t.progress = {**t.progress, "step": step, "of": len([s for s in t.recipe.steps if s.on]),
                      "fraction": round(fraction, 3), "label": label, "final": True}
        t.save()

    try:
        with _Peek(t):
            log = run(t.recipe, dest, final=True, report=report, cancelled=cancelled)
        dest.with_suffix(".json").write_text(json.dumps({"take": t.id, "version": build(), "chain": t.recipe.text(),
                                                         "recipe": t.recipe.to_json(), "run": log}, indent=2))
        t.final, t.final_status, t.kept = str(dest), "done", True
    except Cancelled:
        t.final_status = "cancelled"
    except Exception as err:
        t.final_status, t.error = "failed", f"{type(err).__name__}: {err}"
    t.progress = {}
    t.save()
    return t


# ── small things ──────────────────────────────────────────────────────────────────────────────────────────


def _in_family(chain: tuple[dict, ...] | list, family: str) -> bool:
    if FAMILIES[family] is None:
        return True
    nodes = [find(s["node"]) for s in chain]
    if FAMILIES[family] == "looks":
        return any(n.look for n in nodes)
    return all(n.pack in FAMILIES[family] for n in nodes)


def _pick(rng: np.random.Generator, nodes: list[Node]) -> Node:
    w = np.array([n.weight for n in nodes], float)
    return nodes[int(rng.choice(len(nodes), p=w / w.sum()))]


def _random_chain(rng: np.random.Generator, family: str) -> list[Step]:
    """One whole look (sometimes followed by an atom), or one to three atoms."""
    every = list(REGISTRY.values())
    looks = [n for n in every if n.look]
    atoms = [n for n in every if not n.look]
    if family in ("glitch", "vision"):
        atoms = [n for n in atoms if n.pack in FAMILIES[family]]
        looks = []
    use_look = looks and (family == "looks" or rng.random() < 0.45)
    chosen: list[Node] = []
    if use_look:
        chosen.append(_pick(rng, looks))
        if rng.random() < 0.5:
            chosen.append(_pick(rng, [n for n in atoms if n.pack == "glitch"] or atoms))
    else:
        for _ in range(int(rng.integers(1, 4))):
            left = [n for n in atoms if n not in chosen]
            if left:
                chosen.append(_pick(rng, left))
        hud = [n for n in chosen if n.pack == "hud"]
        if hud:  # the HUD reads last, over what was broken
            chosen = [n for n in chosen if n.pack != "hud"] + hud
    return [Step(n.key, n.draw(rng), int(rng.integers(1_000_000))) for n in chosen]
