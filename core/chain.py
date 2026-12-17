"""A recipe: one clip, a chain of nodes, a seed. Running it gives a video, cached step by step.

A chain is the simplest DAG, a straight line. Each step's cache key is made of the previous key, the node, its
version, its settings and its seed, so changing step 3 reruns step 3 onwards and nothing before it.

Text form, for the CLI: "glitch/genloss passes=2 | hud/hud density=1.4 | glitch/datamosh seed=42"
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core import paths
from core.lib.media import VideoWriter, ffmpeg, probe, read_frames, require_ffmpeg
from core.node import Ctx, Node, find

LOSSLESS = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]
MAX_LENGTH = 60.0
DRAFT = (540, 12.0)  # short side px, fps at most
FINAL = (1080, 30.0)

Report = Callable[[int, float, str], None]  # step index (-1: source, len: encode), fraction 0..1, label


class Cancelled(Exception):
    pass


@dataclass
class Step:
    node: str
    params: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    on: bool = True

    def text(self) -> str:
        bits = [self.node, *(f"{k}={_fmt(v)}" for k, v in self.params.items()), f"seed={self.seed}"]
        return ("" if self.on else "#") + " ".join(bits)


@dataclass
class Recipe:
    clip: str  # a path
    steps: list[Step]
    seed: int = 0
    ratio: str = "9:16"
    start: float = 0.0
    length: float | None = None  # None: the whole clip, up to MAX_LENGTH

    def text(self) -> str:
        return " | ".join(s.text() for s in self.steps)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> Recipe:
        return cls(**{**d, "steps": [Step(**s) for s in d["steps"]]})

    def check(self) -> None:
        if not Path(self.clip).is_file():
            raise ValueError(f"clip not found: {self.clip}")
        _size(self.ratio, 2)
        for s in self.steps:
            find(s.node).settings(s.params)


def parse(text: str, seed: int = 0) -> list[Step]:
    """'genloss passes=2 | datamosh intensity=0.7 seed=5' → steps. A step without seed= gets one from `seed`."""
    rng = np.random.default_rng(seed)
    steps = []
    for part in (p.strip() for p in text.split("|")):
        if not part:
            continue
        on = not part.startswith("#")
        words = shlex.split(part.lstrip("#"))
        n = find(words[0])
        params, s = {}, int(rng.integers(1_000_000))
        for w in words[1:]:
            k, eq, v = w.partition("=")
            if not eq:
                raise ValueError(f"{w!r}: settings look like name=value")
            if k == "seed":
                s = int(v)
            else:
                params[k] = _value(v)
        n.settings(params)  # fails early on a typo or a value out of range
        steps.append(Step(n.key, params, s, on))
    return steps


# ── running ───────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Window:
    width: int
    height: int
    fps: float
    start: float
    frames: int

    @property
    def duration(self) -> float:
        return self.frames / self.fps


def window(recipe: Recipe, final: bool) -> Window:
    info = probe(Path(recipe.clip))
    short, most_fps = FINAL if final else DRAFT
    w, h = _size(recipe.ratio, short)
    fps = round(min(info.fps or most_fps, most_fps), 3)
    start = min(max(0.0, recipe.start), max(0.0, info.duration - 0.5))
    length = min(recipe.length or info.duration, info.duration - start, MAX_LENGTH)
    return Window(w, h, fps, start, max(1, round(length * fps)))


def run(recipe: Recipe, dest: Path, *, final: bool = False, report: Report = lambda *_: None,
        cancelled: Callable[[], bool] = lambda: False) -> dict:
    """Render `recipe` to `dest` (an mp4, silent). → what happened: per step, cached or seconds taken."""
    require_ffmpeg()
    from core.packs import load

    load()
    recipe.check()
    paths.ensure()
    win = window(recipe, final)
    clip = Path(recipe.clip)
    log: dict[str, Any] = {"window": asdict(win), "steps": []}

    report(-1, 0.0, "source")
    key = _key("source", _file_hash(clip), win)
    cur = _cached(key)
    if cur is None:
        cur = _store(key, lambda out: _normalize(clip, out, win), ".mkv")
    log["source"] = "cached" if cur else "made"

    steps = [s for s in recipe.steps if s.on]
    for group in _fuse(steps):
        nodes = [find(s.node) for s in group]
        for s, n in zip(group, nodes):
            key = _key(key, n.key, n.version, n.settings(s.params), s.seed)
        first = steps.index(group[0])
        hit = _cached(key)
        if hit is not None:
            cur = hit
            for i, s in enumerate(group):
                report(first + i, 1.0, s.node)
                log["steps"].append({"node": s.node, "cached": True})
            continue
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="step_", dir=paths.CACHE) as tmp:
            work = Path(tmp)

            def ctx(i: int, s: Step) -> Ctx:
                return Ctx(win.width, win.height, win.fps, win.frames, s.seed, np.random.default_rng(s.seed),
                           work / str(i), clip, win.start, not final,
                           lambda f, i=i, s=s: report(first + i, f, s.node), cancelled)

            for i in range(len(group)):
                (work / str(i)).mkdir()
            if nodes[0].kind == "clip":
                s, n = group[0], nodes[0]
                c = ctx(0, s)
                out = Path(n.fn(c, cur, work / "0" / "out.mkv", **n.settings(s.params)))
                cur = cur if out == cur else _store(key, lambda dst: shutil.move(out, dst), out.suffix)
            else:
                fns = [n.fn(ctx(i, s), **n.settings(s.params)) for i, (s, n) in enumerate(zip(group, nodes))]
                src = cur

                def apply(dst: Path) -> None:
                    with closing(_frames(src, win)) as frames, VideoWriter(dst, width=win.width, height=win.height,
                                                                           fps=win.fps, codec_args=LOSSLESS) as w:
                        for k, frame in enumerate(frames):
                            if k % 8 == 0:
                                if cancelled():
                                    raise Cancelled()
                                for i, s in enumerate(group):
                                    report(first + i, k / win.frames, s.node)
                            for fn in fns:
                                frame = fn(frame)
                            w.write(frame)

                cur = _store(key, apply, ".mkv")
        seconds = time.perf_counter() - t0
        for s in group:
            log["steps"].append({"node": s.node, "cached": False, "seconds": round(seconds / len(group), 2)})
        if cancelled():
            raise Cancelled()

    report(len(steps), 0.0, "encode")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.part.mp4")
    ffmpeg("-i", str(cur), "-an", "-vf", f"fps={win.fps},scale={win.width}:{win.height}", "-frames:v", str(win.frames),
           "-c:v", "libx264", "-preset", "veryfast" if not final else "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(part))
    os.replace(part, dest)
    report(len(steps), 1.0, "encode")
    return log


def _fuse(steps: list[Step]) -> Iterator[list[Step]]:
    """Neighbouring frame nodes run together in one pass. A clip node runs alone."""
    group: list[Step] = []
    for s in steps:
        if find(s.node).kind == "clip":
            if group:
                yield group
                group = []
            yield [s]
        else:
            group.append(s)
    if group:
        yield group


def _frames(src: Path, win: Window) -> Iterator[np.ndarray]:
    """Exactly win.frames frames at the window's size and rate: a short file holds its last frame."""
    last = None
    with closing(read_frames(src, width=win.width, height=win.height, fps=win.fps, duration=win.duration + 1,
                             tolerant=True)) as frames:
        for _ in range(win.frames):
            last = next(frames, last)
            if last is None:
                raise ValueError(f"no frames in {src.name}")
            yield last


def _normalize(src: Path, out: Path, win: Window) -> None:
    """The clip's window, cropped to the canvas, at the window's rate: the input of the first step."""
    vf = (f"scale={win.width}:{win.height}:force_original_aspect_ratio=increase:force_divisible_by=2,"
          f"crop={win.width}:{win.height},setsar=1,fps={win.fps},tpad=stop_mode=clone:stop=-1")
    ffmpeg("-ss", f"{win.start:.3f}", "-i", str(src), "-map", "0:v:0", "-an", "-vf", vf, "-frames:v", str(win.frames),
           *LOSSLESS, str(out))


# ── cache ─────────────────────────────────────────────────────────────────────────────────────────────────


def _key(*parts: Any) -> str:
    blob = json.dumps(parts, sort_keys=True, default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o))
    return hashlib.blake2b(blob.encode(), digest_size=12).hexdigest()


_HASHES: dict[tuple[str, float, int], str] = {}


def _file_hash(path: Path) -> str:
    st = path.stat()
    k = (str(path.resolve()), st.st_mtime, st.st_size)
    if k not in _HASHES:
        h = hashlib.blake2b(digest_size=12)
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        _HASHES[k] = h.hexdigest()
    return _HASHES[k]


def _cached(key: str) -> Path | None:
    hits = [p for p in paths.CACHE.glob(f"{key}.*") if not p.name.endswith(".part")]
    return hits[0] if hits else None


def _store(key: str, make: Callable[[Path], Any], suffix: str) -> Path:
    """Write through a temporary name, then rename: a cancelled run never leaves a half-written entry.
    The temporary name is this process's own, so renders running side by side can make the same entry."""
    paths.CACHE.mkdir(parents=True, exist_ok=True)
    dst = paths.CACHE / f"{key}{suffix}"
    part = paths.CACHE / f".{key}.{os.getpid()}.part{suffix}"
    try:
        make(part)
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)
    return dst


def cache_size() -> int:
    return sum(p.stat().st_size for p in paths.CACHE.rglob("*") if p.is_file()) if paths.CACHE.exists() else 0


def clear_cache() -> None:
    for p in paths.CACHE.glob("*"):
        if p.is_file():
            p.unlink()
        else:
            shutil.rmtree(p, ignore_errors=True)


# ── small things ──────────────────────────────────────────────────────────────────────────────────────────


def _size(ratio: str, short: int) -> tuple[int, int]:
    w, _, h = ratio.partition(":")
    if not (w.isdigit() and h.isdigit() and int(w) > 0 and int(h) > 0):
        raise ValueError(f"ratio must look like 9:16, got {ratio!r}")
    w, h = int(w), int(h)
    k = short / min(w, h)
    return round(w * k / 2) * 2, round(h * k / 2) * 2


def _value(v: str) -> Any:
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:g}"
    return shlex.quote(str(v))
