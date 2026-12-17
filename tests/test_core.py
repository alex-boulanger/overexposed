"""The rules that keep the lab legible, and the engine on a tiny synthetic clip."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKS = sorted(p.name for p in (ROOT / "packs").iterdir() if (p / "nodes" / "__init__.py").exists())
IMPORT = re.compile(r"^\s*(?:from|import)\s+([\w.]+)", re.M)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Every test writes into its own overexposed folder."""
    from core import paths

    for name in ("HOME", "SOURCES", "CLIPS", "TAKES", "RENDERS", "CACHE"):
        monkeypatch.setattr(paths, name, tmp_path / name.lower())
    paths.ensure()
    return tmp_path


def test_core_never_imports_a_pack():
    for f in (ROOT / "core").rglob("*.py"):
        for mod in IMPORT.findall(f.read_text()):
            assert not mod.startswith("packs"), f"{f.relative_to(ROOT)} imports {mod}"


@pytest.mark.parametrize("pack", PACKS)
def test_packs_never_import_each_other(pack):
    for f in (ROOT / "packs" / pack).rglob("*.py"):
        for mod in IMPORT.findall(f.read_text()):
            assert not (mod.startswith("packs.") and not mod.startswith(f"packs.{pack}")), f"{f} imports {mod}"
            assert mod.split(".")[0] not in {*PACKS, "shared", "hyperopsia"} - {pack}, f"{f} imports {mod}"


def test_every_pack_loads_and_has_a_pack_md():
    from core.packs import load

    assert {k: v for k, v in load().items() if v} == {}
    for pack in PACKS:
        assert (ROOT / "packs" / pack / "PACK.md").exists(), pack


def test_presets_are_valid_chains():
    from core.packs import load
    from core.presets import presets

    load()
    rng = np.random.default_rng(0)
    for p in presets():
        assert p.steps(rng), p.key


def test_chain_text_round_trip():
    from core.chain import parse
    from core.packs import load

    load()
    steps = parse("genloss passes=3 | chroma mode=offset x=0.1 seed=5 | #feedback", seed=1)
    assert [s.node for s in steps] == ["glitch/genloss", "glitch/chroma", "glitch/feedback"]
    assert steps[1].params == {"mode": "offset", "x": 0.1} and steps[1].seed == 5 and not steps[2].on
    again = parse(" | ".join(s.text() for s in steps))
    assert [(s.node, s.params, s.seed, s.on) for s in again] == [(s.node, s.params, s.seed, s.on) for s in steps]
    with pytest.raises(ValueError):
        parse("genloss passes=99")


def test_run_caches_each_step(home):
    from core.chain import Recipe, parse, run
    from core.lib.media import probe
    from core.packs import load

    load()
    clip = home / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=2",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    recipe = Recipe(str(clip), parse("chroma | feedback amount=0.5 | genloss passes=1", seed=3), 3, "1:1")
    first = run(recipe, home / "a.mp4")
    assert not any(s["cached"] for s in first["steps"])
    info = probe(home / "a.mp4")
    assert (info.width, info.height, info.has_audio) == (540, 540, False)
    second = run(recipe, home / "b.mp4")
    assert all(s["cached"] for s in second["steps"])
    recipe.steps[2].params = {"passes": 2}  # only the last step reruns
    third = run(recipe, home / "c.mp4")
    assert [s["cached"] for s in third["steps"]] == [True, True, False]


def test_memo_asks_once_per_picture_and_settings():
    from core.lib.memo import memo

    img = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    calls = []

    def ask(tag):
        calls.append(tag)
        return {"tag": tag, "mask": np.ones((4, 4), bool)}

    first = memo("test", img, lambda: ask("a"), 640)
    again = memo("test", img, lambda: ask("b"), 640)  # same picture, same settings: read back
    other = memo("test", img, lambda: ask("c"), 320)  # other settings: asked
    changed = memo("test", img + 1, lambda: ask("d"), 640)  # other picture: asked
    assert calls == ["a", "c", "d"]
    assert again["tag"] == "a" and np.array_equal(again["mask"], first["mask"])
    assert other["tag"] == "c" and changed["tag"] == "d"


def test_every_version_is_the_one_in_VERSION():
    import json
    import tomllib

    v = (ROOT / "VERSION").read_text().strip()
    assert re.fullmatch(r"\d+\.\d+\.\d+", v)
    assert tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"] == v
    assert tomllib.loads((ROOT / "app/src-tauri/Cargo.toml").read_text())["package"]["version"] == v
    assert json.loads((ROOT / "app/package.json").read_text())["version"] == v
    assert json.loads((ROOT / "app/src-tauri/tauri.conf.json").read_text())["version"] == v
    assert re.search(rf"^## \[{re.escape(v)}\]", (ROOT / "CHANGELOG.md").read_text(), re.M), "CHANGELOG has no section"
