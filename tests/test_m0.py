import subprocess
from pathlib import Path

import numpy as np
import pytest

from hyperopsia.config import load_config
from hyperopsia.ffmpeg import HyperopsiaError, probe
from hyperopsia.pipeline import run
from hyperopsia.reframe import Format, Reframer, ReframeMode, output_size


def make_video(path: Path, *, seconds: float, size: str = "640x360", fps: int = 25, audio: bool = True) -> Path:
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.mark.parametrize("src", [(1920, 1080), (720, 1280), (500, 500)])
@pytest.mark.parametrize("mode", list(ReframeMode))
def test_reframer_output_shape(src, mode):
    out = output_size(Format.reel)
    r = Reframer(src, out, mode=mode)
    frame = np.random.randint(0, 255, (src[1], src[0], 3), np.uint8)
    for _ in range(3):
        assert r(frame, focus=(0, 0)).shape == (out[1], out[0], 3)


def test_crop_follows_focus():
    r = Reframer((1920, 1080), (1080, 1920), smoothing=0.0)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    r(frame, focus=(1920, 540))
    x, _, w, _ = r.last_crop
    assert x + w == 1920


def test_run_horizontal_to_reel(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=2)
    out = run(src, tmp_path / "out.mp4", load_config(fps=10))
    info = probe(out)
    assert (info.width, info.height) == (1080, 1920)
    assert info.has_audio
    assert abs(info.duration - 2) < 0.3


def test_draft_post(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=1, audio=False)
    info = probe(run(src, tmp_path / "out.mp4", load_config("draft", format="post", only=["stats"])))
    assert (info.width, info.height) == (540, 674)
    assert not info.has_audio


def test_rejects_too_long(tmp_path):
    src = make_video(tmp_path / "long.mp4", seconds=61, size="160x90", fps=5, audio=False)
    with pytest.raises(HyperopsiaError, match="max is 60s"):
        run(src, tmp_path / "out.mp4", load_config(only=["stats"]))


def test_trim(tmp_path):
    src = make_video(tmp_path / "long.mp4", seconds=61, size="160x90", fps=5, audio=False)
    info = probe(run(src, tmp_path / "out.mp4", load_config("draft", trim=True, fps=5, only=["stats"])))
    assert 59 <= info.duration <= 60.3


def test_cli_input_output_folders(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from hyperopsia.cli import app

    monkeypatch.chdir(tmp_path)
    (tmp_path / "input").mkdir()
    runner = CliRunner()
    assert "no videos in input/" in runner.invoke(app, []).output
    make_video(tmp_path / "input" / "a.mp4", seconds=1, size="160x90", audio=False)
    make_video(tmp_path / "input" / "b.mov", seconds=1, size="160x90", audio=False)
    assert runner.invoke(app, ["--draft", "--only", "stats"]).exit_code == 0
    assert len(list((tmp_path / "output").glob("*.mp4"))) == 2
    assert runner.invoke(app, ["a.mp4", "--draft", "--only", "stats"]).exit_code == 0
    assert runner.invoke(app, ["missing.mp4"]).exit_code == 1
    (tmp_path / "input" / "takes").mkdir()
    make_video(tmp_path / "input" / "takes" / "c.mp4", seconds=1, size="160x90", audio=False)
    assert runner.invoke(app, ["takes", "--draft", "--only", "stats"]).exit_code == 0
    assert len(list((tmp_path / "output" / "takes").glob("c_*.mp4"))) == 1  # a folder → output/<folder>/
    res = runner.invoke(app, ["--probe"])
    assert res.exit_code == 0 and "a.mp4" in res.output and "ok" in res.output
    assert "presets" in runner.invoke(app, ["--doctor"]).output


@pytest.mark.parametrize("ratio,size", [("9:16", (1080, 1920)), ("4:5", (1080, 1350)), ("1:1", (1080, 1080)),
                                        ("16:9", (1920, 1080)), ("3x4", (1080, 1440))])
def test_ratio_sizes(ratio, size):
    assert output_size(Format.post, ratio=ratio) == size
    assert output_size(Format.post, 0.5, ratio) == (size[0] // 2 // 2 * 2, size[1] // 2 // 2 * 2)


@pytest.mark.parametrize("bad", ["16", "a:b", "0:1", "1:9"])
def test_ratio_rejected(bad):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        load_config(ratio=bad)


def test_preset_ranges_are_drawn_per_seed(tmp_path):
    from hyperopsia.config import resolve

    p = tmp_path / "mine.yaml"
    p.write_text("glitch_intensity: [0, 0.2]\nglitch_overlay: [0, 0.2]\nglitch_chaos: true\nfeedback: [0, 0.3]\n"
                 "feedback_mode: {choice: [zoom, flow]}\n")
    cfg = load_config(str(p))
    assert cfg.glitch_chaos and set(cfg.drawn) == {"glitch_intensity", "glitch_overlay", "feedback", "feedback_mode"}
    got = [resolve(cfg.model_copy(update={"seed": s}))[0] for s in range(30)]
    assert all(0 <= c.glitch_intensity <= 0.2 and 0 <= c.feedback <= 0.3 and not c.drawn for c in got)
    assert len({c.glitch_intensity for c in got}) > 10 and {c.feedback_mode for c in got} == {"zoom", "flow"}
    a, b = (resolve(cfg.model_copy(update={"seed": 4}))[0] for _ in range(2))
    assert a == b  # the same seed, the same values
    assert resolve(load_config(str(p), glitch_intensity=0.9).model_copy(update={"seed": 4}))[0].glitch_intensity == 0.9  # yours wins
    p.write_text("nope: [0, 1]\n")
    with pytest.raises(HyperopsiaError, match="nope"):
        load_config(str(p))
    assert load_config("soft").drawn  # the preset in the repo
