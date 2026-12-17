"""The node contract and the registry. A pack declares nodes with @node; the core finds them at startup.

Two kinds, for now both video → video:

- frame: `fn(ctx, **params)` returns a function frame → frame (it may keep state between frames). Neighbouring
  frame nodes run together in one pass, in memory.
- clip:  `fn(ctx, src, out, **params)` reads the whole video at `src`, writes `out` (any format ffmpeg reads) and
  returns the path it wrote (it may return `src` unchanged when it has nothing to do).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

Kind = Literal["frame", "clip"]


@dataclass(frozen=True)
class Param:
    """A setting. `random` is the range (or the list of choices) proposals draw from; omit it to keep the default."""

    default: Any
    min: float | None = None
    max: float | None = None
    choices: tuple[Any, ...] | None = None
    random: tuple[float, float] | tuple[Any, ...] | None = None
    help: str = ""

    @property
    def type(self) -> str:
        if self.choices is not None:
            return "choice"
        if isinstance(self.default, bool):
            return "boolean"
        if isinstance(self.default, int):
            return "integer"
        if isinstance(self.default, float):
            return "number"
        return "text"

    def check(self, name: str, value: Any) -> Any:
        kind = self.type
        if kind == "choice":
            if value not in self.choices:
                raise ValueError(f"{name} must be one of {', '.join(map(str, self.choices))}, got {value!r}")
            return value
        if kind == "boolean":
            if isinstance(value, str) and value.lower() in ("true", "false", "on", "off", "1", "0"):
                return value.lower() in ("true", "on", "1")
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false, got {value!r}")
            return value
        if kind in ("integer", "number"):
            try:
                v = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{name} must be a number, got {value!r}") from None
            if self.min is not None and v < self.min or self.max is not None and v > self.max:
                raise ValueError(f"{name} must be within {self.min}–{self.max}, got {value}")
            return int(round(v)) if kind == "integer" else v
        return str(value)

    def draw(self, rng: np.random.Generator) -> Any:
        r = self.random
        if r is None:
            return self.default
        if self.type in ("integer", "number") and len(r) == 2 and not isinstance(r[0], str):
            v = float(rng.uniform(*r))
            return int(round(v)) if self.type == "integer" else round(v, 2)
        return r[int(rng.integers(len(r)))]

    def to_json(self) -> dict:
        d = {"type": self.type, "default": self.default, "help": self.help}
        for k in ("min", "max"):
            if getattr(self, k) is not None:
                d[k] = getattr(self, k)
        if self.choices is not None:
            d["choices"] = list(self.choices)
        return d


@dataclass(frozen=True)
class Node:
    pack: str
    id: str
    kind: Kind
    version: int
    fn: Callable
    params: dict[str, Param] = field(default_factory=dict)
    doc: str = ""
    look: bool = False  # a whole look (a pack's full treatment), rather than one atomic decision
    weight: float = 1.0  # how often proposals pick it

    @property
    def key(self) -> str:
        return f"{self.pack}/{self.id}"

    def settings(self, given: dict[str, Any]) -> dict[str, Any]:
        """Defaults, overridden by `given`, each checked."""
        unknown = set(given) - set(self.params)
        if unknown:
            raise ValueError(f"{self.key} has no setting {', '.join(sorted(unknown))} (has: {', '.join(self.params) or 'none'})")
        return {k: p.check(k, given[k]) if k in given else p.default for k, p in self.params.items()}

    def draw(self, rng: np.random.Generator) -> dict[str, Any]:
        """Random settings for a proposal: only those that differ from the default are kept."""
        out = {}
        for k, p in self.params.items():
            v = p.draw(rng)
            if v != p.default:
                out[k] = v
        return out

    def to_json(self) -> dict:
        return {"key": self.key, "pack": self.pack, "id": self.id, "kind": self.kind, "version": self.version,
                "look": self.look, "doc": self.doc, "params": {k: p.to_json() for k, p in self.params.items()}}


REGISTRY: dict[str, Node] = {}


def node(pack: str, id: str, *, kind: Kind, version: int, params: dict[str, Param] | None = None, look: bool = False,
         weight: float = 1.0) -> Callable[[Callable], Callable]:
    """Declare a node. Bump `version` whenever its output changes for the same inputs: that invalidates the cache."""

    def register(fn: Callable) -> Callable:
        n = Node(pack, id, kind, version, fn, params or {}, inspect.getdoc(fn) or "", look, weight)
        if n.key in REGISTRY:
            raise ValueError(f"node {n.key} is declared twice")
        REGISTRY[n.key] = n
        return fn

    return register


def find(name: str) -> Node:
    """`pack/id`, or a bare `id` when only one pack has it."""
    if name in REGISTRY:
        return REGISTRY[name]
    hits = [n for n in REGISTRY.values() if n.id == name]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"{name} is ambiguous: {', '.join(n.key for n in hits)}")
    raise ValueError(f"unknown node {name!r} (known: {', '.join(sorted(REGISTRY))})")


@dataclass
class Ctx:
    """What a node gets besides its settings."""

    width: int
    height: int
    fps: float
    frames: int
    seed: int
    rng: np.random.Generator
    work: Path  # a scratch folder of its own
    source: Path  # the original clip, e.g. to read its sound level as a signal
    start: float  # where the window starts in the source (s)
    draft: bool
    progress: Callable[[float], None] = lambda _f: None  # 0..1 within this node
    cancelled: Callable[[], bool] = lambda: False

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def duration(self) -> float:
        return self.frames / self.fps
