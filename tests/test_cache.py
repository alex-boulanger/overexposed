import json

import pytest

from hyperopsia import analyze, cache, pipeline
from hyperopsia.config import load_config
from tests.test_m0 import make_video


def _obs(tmp_path):
    runs = sorted((tmp_path / "runs").iterdir())
    return (runs[-1] / "observations.jsonl").read_text()


def test_replay_skips_models_and_matches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_video(tmp_path / "in.mp4", seconds=1, size="320x180", audio=False)
    cfg = load_config("draft", only=["flow", "edges", "palette", "stats"], keep_intermediates=True)
    pipeline.run(src, tmp_path / "a.mp4", cfg)
    first = _obs(tmp_path)
    assert len(list(cache.CACHE_DIR.glob("*.analysis"))) == 1

    def no_models(*a, **k):
        raise AssertionError("models loaded on a cache hit")

    monkeypatch.setattr(analyze, "build", no_models)
    import time; time.sleep(1.1)  # distinct runs/<time> dir
    pipeline.run(src, tmp_path / "b.mp4", cfg.model_copy(update={"palette": "terminal", "intensity": 0.9}))
    assert _obs(tmp_path) == first


@pytest.mark.parametrize("change", [{"density": 2.0}, {"hallucination": 0.5}, {"echo": 0.3}, {"cache": False}])
def test_cache_miss_or_bypass(tmp_path, monkeypatch, change):
    monkeypatch.chdir(tmp_path)
    src = make_video(tmp_path / "in.mp4", seconds=1, size="320x180", audio=False)
    cfg = load_config("draft", only=["stats"])
    pipeline.run(src, tmp_path / "a.mp4", cfg)
    calls = []
    real = analyze.build
    monkeypatch.setattr(analyze, "build", lambda m: calls.append(1) or real(m))
    pipeline.run(src, tmp_path / "b.mp4", cfg.model_copy(update=change))
    assert calls == [1]


def test_failed_run_is_not_published(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_video(tmp_path / "in.mp4", seconds=1, size="320x180", audio=False)
    from hyperopsia import glitch

    monkeypatch.setattr(glitch, "apply", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(RuntimeError):
        pipeline.run(src, tmp_path / "a.mp4", load_config("draft", only=["stats"]))
    # analysis itself completed → committed; nothing half-written lingers
    assert not list(cache.CACHE_DIR.glob("*.part"))


def test_random_seed_still_hits_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_video(tmp_path / "in.mp4", seconds=1, size="320x180", audio=False)
    cfg = load_config("draft", only=["stats", "palette"])
    assert cfg.seed is None
    pipeline.run(src, tmp_path / "a.mp4", cfg)
    monkeypatch.setattr(analyze, "build", lambda m: (_ for _ in ()).throw(AssertionError("cache miss")))
    pipeline.run(src, tmp_path / "b.mp4", cfg.model_copy(update={"seed": 123}))
