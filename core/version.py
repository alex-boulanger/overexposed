"""The app's version. VERSION is the single source of truth (pyproject, package.json, tauri.conf.json and
Cargo.toml copy it: `make version V=x.y.z` changes them all, a test checks they agree).

The exact tagged commit (vX.Y.Z, clean tree) is just "X.Y.Z"; anything else carries the commit,
e.g. "0.1.0+5c19d1f-dirty", so a render's recipe says which code made it."""

from __future__ import annotations

import subprocess
from functools import lru_cache

from core import paths


def base() -> str:
    return (paths.ROOT / "VERSION").read_text().strip()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


@lru_cache(maxsize=1)
def build() -> str:
    v = base()
    rev = _git("rev-parse", "--short", "HEAD")
    if not rev:
        return v
    dirty = "-dirty" if _git("status", "--porcelain") else ""
    tagged = f"v{v}" in _git("tag", "--points-at", "HEAD").split()
    return v if tagged and not dirty else f"{v}+{rev}{dirty}"
