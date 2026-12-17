"""Find the packs at startup. A pack that is missing or broken never stops the app: it is listed with its error."""

from __future__ import annotations

import importlib
import traceback

from core import paths
from core.node import REGISTRY

LOADED: dict[str, str | None] = {}  # pack → None if fine, else what went wrong


def load() -> dict[str, str | None]:
    """Import packs/<name>/nodes for every pack folder (folders starting with _ are not packs)."""
    if LOADED:
        return LOADED
    for d in sorted(paths.PACKS.iterdir()):
        if d.name.startswith((".", "_")) or not (d / "nodes" / "__init__.py").exists():
            continue
        try:
            importlib.import_module(f"packs.{d.name}.nodes")
            LOADED[d.name] = None
        except Exception as err:  # a broken pack is reported, the rest still load
            LOADED[d.name] = f"{type(err).__name__}: {err}\n{traceback.format_exc(limit=3)}"
    return LOADED


def nodes() -> list:
    load()
    return sorted(REGISTRY.values(), key=lambda n: (n.pack, n.id))
