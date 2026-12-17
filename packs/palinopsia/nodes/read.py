"""What Mirage (Cactus Compute, 51M parameters, on this machine) says a picture is: one reading, in picture pixels."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from core.lib.memo import memo

os.environ.setdefault("CACTUS_TELEMETRY", "0")  # no usage counts sent home

from core.paths import MODELS as _MODELS  # noqa: E402

MODELS = _MODELS / "mirage"
SIDE = 640  # long side Mirage is given (it looks at 512)
SCALE = 1000  # Mirage's boxes and polygons: 0–1000 of the picture


@dataclass(frozen=True)
class Thing:
    id: int
    name: str
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in px
    score: float
    polys: tuple[np.ndarray, ...] = ()  # (n, 2) int32 px

    @property
    def area(self) -> int:
        return max(0, self.box[2] - self.box[0]) * max(0, self.box[3] - self.box[1])


@dataclass(frozen=True)
class Words:
    string: str
    box: tuple[int, int, int, int]
    score: float


@dataclass
class Reading:
    size: tuple[int, int]  # w, h of the picture read
    scene: dict[str, str] = field(default_factory=dict)
    things: list[Thing] = field(default_factory=list)
    text: list[Words] = field(default_factory=list)
    relations: list[tuple[int, str, int]] = field(default_factory=list)  # subject id, predicate, object id
    events: list[tuple[int, str]] = field(default_factory=list)  # actor id, action
    reasoning: list[str] = field(default_factory=list)  # the trace, clause by clause
    names: dict[int, str] = field(default_factory=dict)  # every id it named (things and regions)

    def surest(self, least: float = 0.03, most: float = 0.6) -> Thing | None:
        """The thing it is surest of, among those neither tiny nor the whole picture."""
        full = self.size[0] * self.size[1]
        ok = [t for t in self.things if least * full <= t.area <= most * full]
        return max(ok, key=lambda t: t.score) if ok else None

    def boxes(self, i: int) -> list[tuple[int, int, int, int]]:
        return [t.box for t in self.things if t.id == i]


def _px(v, size: tuple[int, int]) -> np.ndarray:
    a = np.asarray(v, np.float32).reshape(-1, 2) / SCALE * np.array(size, np.float32)
    return np.round(a).astype(np.int32)


def parse(raw: dict, size: tuple[int, int]) -> Reading:
    """Mirage's JSON → a Reading at `size` (w, h)."""
    r = Reading(size)
    r.scene = {str(k): str(v) for k, v in (raw.get("scene") or {}).items() if v not in (None, "")}
    for o in raw.get("objects") or []:
        if "bbox" not in o:
            continue
        x0, y0, x1, y1 = _px(o["bbox"], size).reshape(-1).tolist()
        polys = tuple(_px(p, size) for p in (o.get("mask") or []) if isinstance(p, list) and len(p) >= 6)
        r.things.append(Thing(int(o.get("id", 0)), str(o.get("name", "")), (x0, y0, x1, y1), float(o.get("score", 0)), polys))
        r.names[int(o.get("id", 0))] = str(o.get("name", ""))
    for g in raw.get("regions") or []:
        r.names.setdefault(int(g.get("id", 0)), str(g.get("name", "")))
    for t in raw.get("text") or []:
        if t.get("string") and "bbox" in t:
            r.text.append(Words(str(t["string"]), tuple(_px(t["bbox"], size).reshape(-1).tolist()), float(t.get("score", 0))))
    r.relations = [(int(x["subject"]), str(x["predicate"]), int(x["object"])) for x in raw.get("relations") or []
                   if {"subject", "predicate", "object"} <= set(x)]
    r.events = [(int(x["actor"]), str(x["action"])) for x in raw.get("events") or [] if {"actor", "action"} <= set(x)]
    trace = str(raw.get("reasoning") or "")
    r.reasoning = [c.strip() for c in trace.split("|") if c.strip() and not c.strip().startswith("lang:")]
    return r


class Mirage:
    """The model, loaded once. Weights in models/mirage/ (downloaded on first use, then offline)."""

    def __init__(self) -> None:
        import cactus
        from cactus.agent import fetch

        MODELS.mkdir(parents=True, exist_ok=True)
        local = MODELS / fetch.base_weights(fetch.MIRAGE)
        weights = local if local.exists() else fetch.fetch_weights(fetch.MIRAGE, dest_dir=str(MODELS))
        self.model = cactus.Mirage(weights=weights)

    def __call__(self, picture: np.ndarray) -> Reading:
        """BGR picture → its reading, in that picture's pixels."""
        h, w = picture.shape[:2]
        k = min(1.0, SIDE / max(w, h))
        small = cv2.resize(picture, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else picture
        rgb = np.ascontiguousarray(small[..., ::-1])
        raw = memo("mirage", rgb, lambda: self.model.describe(rgb, fields=["bbox", "score", "mask"],
                                                              mask_format="polygons"))
        return parse(raw, (w, h))
