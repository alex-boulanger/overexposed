import numpy as np
import pytest

from xenolalia import presets


def test_clean_voice_draws_in_range():
    seen_steps, seen_off = set(), set()
    for s in range(60):
        x, p = presets.resolve("clean-voice", s)
        assert x["hud"] is True and 0 <= x["sing"] <= 1
        assert p["glitch_audio"] == 0 and 0 <= p["glitch_intensity"] <= 0.5
        assert p["glitch_step"] and set(p["glitch_step"]) <= set(presets.GLITCH_STEPS)
        assert len(presets.MODULES) - len(p["off"]) >= presets.KEEP_ON
        seen_steps.add(tuple(p["glitch_step"]))
        seen_off.add(tuple(p["off"]))
    assert len(seen_steps) > 10 and len(seen_off) > 20  # it varies
    assert presets.resolve("clean-voice", 5) == presets.resolve("clean-voice", 5)  # the seed replays it


def test_hyperopsia_args():
    args = presets.hyperopsia_args({"glitch_audio": 0, "glitch_step": ["datamosh", "chroma"], "off": [], "glitch_chaos": True,
                                  "layout": "fixed"})
    assert args == ["--glitch-audio", "0", "--glitch-step", "datamosh,chroma", "--glitch-chaos", "--layout", "fixed"]
    assert presets.hyperopsia_args({"glitch_step": []}) == ["--glitch-step", "none"]


def test_yaml_quirks_and_errors(tmp_path):
    f = tmp_path / "mine.yaml"
    f.write_text("xenolalia:\n  voice: {choice: [male, child]}\nhyperopsia:\n  off: [orb, lines]\n  density: [1, 2]\n")
    x, p = presets.resolve(str(f), 3)
    assert x["voice"] in ("male", "child") and p["off"] == ["orb", "lines"] and 1 <= p["density"] <= 2
    f.write_text("hyperopsia:\n  anchor: random\n")
    with pytest.raises(ValueError, match="random"):
        presets.resolve(str(f), 1)
    with pytest.raises(ValueError, match="clean-voice"):
        presets.load("nope")


def test_module_names_match_hyperopsia():
    from hyperopsia.analyze import REGISTRY
    from hyperopsia.glitch import STEPS

    assert presets.MODULES == tuple(REGISTRY) and presets.GLITCH_STEPS == STEPS
