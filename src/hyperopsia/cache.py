"""Analysis cache: per-frame analyzer results, replayed so look-only changes re-render in seconds.

Key = input bytes + everything that changes what the analyzers see or how they run + the analyzer source code.
Not used when the analyzers see feedback (echo, temporal feedback, generations > 1).
"""

from __future__ import annotations

import hashlib
import json
import pickle
import zlib
from pathlib import Path
from typing import Any, Iterator

CACHE_DIR = Path("cache")
MAX_BYTES = 4 * 1024**3  # oldest entries are evicted beyond this

Record = tuple[dict[str, list], dict[str, float], dict[str, str]]  # results, timings (ms), errors


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted((Path(__file__).parent / "analyze").glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()


def key(input_path: Path, settings: dict[str, Any]) -> str:
    blob = json.dumps({"input": _file_hash(input_path), "code": _code_hash(), **settings}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def path(k: str) -> Path:
    return CACHE_DIR / f"{k}.analysis"


def read(k: str) -> Iterator[Record]:
    with path(k).open("rb") as f:
        while header := f.read(8):
            yield pickle.loads(zlib.decompress(f.read(int.from_bytes(header, "little"))))


class Writer:
    """Appends records to a .part file; only a complete run is published under its key."""

    def __init__(self, k: str) -> None:
        CACHE_DIR.mkdir(exist_ok=True)
        self.final = path(k)
        self.part = self.final.with_suffix(".part")
        self.f = self.part.open("wb")

    def write(self, rec: Record) -> None:
        data = zlib.compress(pickle.dumps(rec, protocol=pickle.HIGHEST_PROTOCOL), 1)
        self.f.write(len(data).to_bytes(8, "little") + data)

    def commit(self) -> None:
        self.f.close()
        self.part.rename(self.final)
        _evict()

    def abort(self) -> None:
        self.f.close()
        self.part.unlink(missing_ok=True)


def _evict() -> None:
    files = sorted(CACHE_DIR.glob("*.analysis"), key=lambda p: p.stat().st_mtime, reverse=True)
    total = 0
    for f in files:
        total += f.stat().st_size
        if total > MAX_BYTES:
            f.unlink(missing_ok=True)
