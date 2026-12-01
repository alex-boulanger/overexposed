import json

import numpy as np
import pytest

from pivision import analyze, pipeline
from pivision.analyze import FrameCtx, Obs
from pivision.config import load_config
from pivision.ffmpeg import PivisionError, probe
from pivision.render.hud import Minimap, Renderer
from tests.test_m0 import make_video

CLASSIC = ["flow", "edges", "corners", "orb", "lines", "palette", "stats"]


def ctx(idx=0, density=1.0, hallucination=0.0, size=(540, 960), scale=1.5):
    return FrameCtx(idx=idx, t=idx / 30, fps=30, n_frames=10, out_size=size, scale=scale,
                    density=density, hallucination=hallucination, rng=np.random.default_rng(0))


def test_classic_analyzers_emit_and_render():
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 255, (640, 360, 3), np.uint8) for _ in range(2)]
    mods = analyze.build({n: {} for n in CLASSIC} | {"yolo": {"enabled": False}, "pose": {"enabled": False}})
    assert [m.name for m in mods] == CLASSIC
    results = {}
    for i, f in enumerate(frames):
        results = {m.name: m(f, ctx(i)) for m in mods}
    assert all(results[n] for n in CLASSIC), {n: len(v) for n, v in results.items()}
    for v in results.values():
        json.dumps([o.to_json() for o in v])
    fake = [Obs("box", label="person", conf=0.9, box=(10, 10, 200, 400), track_id=3,
                points=np.array([[10, 10], [200, 10], [200, 400]], np.float32))]
    r = Renderer((540, 960))
    mm = Minimap(np.zeros((90, 160, 3), np.uint8), (1280, 720), (100, 0, 405, 720))
    for density in (0.3, 1.0, 2.5):
        out = r(np.zeros((960, 540, 3), np.uint8), results | {"yolo": fake}, ctx(1, density, 1.0),
                {"x": 1.0}, {"boom": "ValueError: nope"}, mm)
        assert out.shape == (960, 540, 3) and out.any()


def test_module_selection():
    assert {m for m, o in load_config(only=["flow"]).modules.items() if o["enabled"]} == {"flow"}
    assert load_config(off=["pose"]).modules["pose"]["enabled"] is False
    with pytest.raises(PivisionError, match="unknown modules"):
        load_config(only=["nope"])


def test_broken_module_does_not_crash(tmp_path, monkeypatch):
    class Boom(analyze.Analyzer):
        name = "boom"

        def __call__(self, img, ctx):
            raise RuntimeError("kaboom")

    monkeypatch.setitem(analyze.REGISTRY, "boom", Boom)
    src = make_video(tmp_path / "in.mp4", seconds=1, size="320x180", audio=False)
    cfg = load_config("draft", only=["boom", "stats"])
    assert probe(pipeline.run(src, tmp_path / "out.mp4", cfg)).width == 540


def test_full_stack_with_yolo(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=1, size="640x360")
    info = probe(pipeline.run(src, tmp_path / "out.mp4", load_config("maximal", draft=True)))
    assert (info.width, info.height) == (540, 960)
