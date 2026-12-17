"""Remember what a model said about a picture, on disk, keyed by the picture's bytes.

In the lab, many takes run on the same clip: the same source frames go through the same detector again and again.
`seen = memo("eye", img, lambda: eye(img), "yoloe-pf", 640)` asks the model only the first time this exact picture
(and these settings) comes by; afterwards it reads the answer back (a few ms instead of 40–200).

Keyed by content, so it needs nothing from the caller: a frame of a cached source decodes to the same bytes every
time; a frame some effect has changed is new and is computed. Entries live in cache/memo/ and go with "clear cache".
Results are pickled and zlib-compressed (masks shrink ~20 times). A failed read is a miss, never an error.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import zlib
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np

from core import paths

T = TypeVar("T")

VERSION = 1  # bump to forget every entry


def key(space: str, img: np.ndarray, *settings: Any) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(repr((VERSION, space, img.shape, str(img.dtype), settings)).encode())
    h.update(np.ascontiguousarray(img).data)
    return h.hexdigest()


def memo(space: str, img: np.ndarray, make: Callable[[], T], *settings: Any) -> T:
    """`make()`'s answer for this picture and these settings, computed once."""
    k = key(space, img, *settings)
    folder = paths.CACHE / "memo" / space / k[:2]
    f = folder / f"{k}.pz"
    try:
        return pickle.loads(zlib.decompress(f.read_bytes()))
    except FileNotFoundError:
        pass
    except Exception:  # a damaged entry: make it again
        f.unlink(missing_ok=True)
    out = make()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / f".{k}.{os.getpid()}.part"
        part.write_bytes(zlib.compress(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL), 1))
        os.replace(part, f)
    except OSError:  # a full disk doesn't stop a render
        pass
    return out
