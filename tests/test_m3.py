import json

import numpy as np
import pytest
from pydantic import ValidationError

from pivision import pipeline
from pivision.analyze import Obs
from pivision.config import load_config
from pivision.feedback import MODES, mix, transform
from pivision.ffmpeg import probe
from tests.test_m0 import make_video


@pytest.mark.parametrize("mode", MODES)
def test_transform_keeps_shape(mode):
    img = np.random.default_rng(0).integers(0, 255, (96, 54, 3), np.uint8)
    flow = [Obs("flow", data={"field": np.ones((24, 14, 2), np.float32), "factor": 4.0})]
    out = transform(img, mode, flow)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_flow_transform_follows_motion():
    img = np.zeros((40, 40, 3), np.uint8)
    img[:, 10] = 255
    flow = [Obs("flow", data={"field": np.full((20, 20, 2), [2.5, 0], np.float32), "factor": 2.0})]
    assert transform(img, "flow", flow)[:, 15].min() == 255  # moved 5px right


def test_mix_and_limits():
    a, b = np.zeros((2, 2, 3), np.uint8), np.full((2, 2, 3), 200, np.uint8)
    assert mix(a, b, 0) is a and mix(a, b, 0.5)[0, 0, 0] == 100
    with pytest.raises(ValidationError):
        load_config(anchor=0.0)  # the source can never be fully removed
    with pytest.raises(ValidationError):
        load_config(feedback_mode="spiral")


def test_generations_with_feedback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_video(tmp_path / "in.mp4", seconds=1, size="320x180", audio=True)
    cfg = load_config("draft", only=["flow", "stats"], feedback=0.9, feedback_mode="flow", echo=0.5,
                      generations=2, anchor=0.2, keep_intermediates=True)
    out = pipeline.run(src, tmp_path / "out.mp4", cfg)
    info = probe(out)
    assert (info.width, info.height) == (540, 674) and info.has_audio
    gens = list((tmp_path / "runs").glob("*-generations"))
    assert gens and (gens[0] / "gen1.mp4").exists() and (gens[0] / "anchor.mkv").exists()
    metas = [json.loads(m.read_text()) for m in (tmp_path / "runs").glob("*/metadata.json")]
    assert len(metas) == 2
