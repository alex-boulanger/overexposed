import subprocess
from pathlib import Path

import numpy as np
import pytest

from harvest import analyze, select
from shared.media import probe

SCENES = (35, 40, 30, 45)  # s; hard cuts between them


def long_video(path: Path, scenes=SCENES) -> Path:
    """Scenes with hard cuts; a tone that pauses 2 s every 7 s."""
    srcs = ["testsrc2", "smptebars", "rgbtestsrc", "mandelbrot"]
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for s, d in zip(srcs, scenes):
        cmd += ["-f", "lavfi", "-i", f"{s}=s=160x90:r=10" + ("" if s == "mandelbrot" else f":d={d}")]
    total = sum(scenes)
    cmd += ["-f", "lavfi", "-i", f"aevalsrc=0.3*sin(330*2*PI*t)*lt(mod(t\\,7)\\,5):s=16000:d={total}"]
    trims = "".join(f"[{i}]trim=duration={d},setpts=PTS-STARTPTS,format=yuv420p[v{i}];" for i, d in enumerate(scenes))
    cmd += ["-filter_complex", trims + "".join(f"[v{i}]" for i in range(len(scenes))) + f"concat=n={len(scenes)}:v=1:a=0[v]",
            "-map", "[v]", "-map", f"{len(scenes)}:a", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-t",
            str(total), str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture(scope="module")
def timeline(tmp_path_factory):
    d = tmp_path_factory.mktemp("harvest")
    return analyze.analyze(long_video(d / "long.mp4"), d)


def test_timeline_sees_cuts_and_pauses(timeline):
    cuts = timeline.t[np.flatnonzero(timeline.change > 0.25)]
    for c in np.cumsum(SCENES)[:-1]:
        assert np.min(np.abs(cuts - c)) < 0.5
    pauses = analyze.silences(timeline)
    assert len(pauses) >= 15 and all(1.5 < b - a < 2.5 for a, b in pauses[1:-1])


def test_extracts(timeline):
    ex, _ = select.choose(timeline, 5, 30, 60, "auto", np.random.default_rng(1))
    assert 1 <= len(ex) <= 5
    for e in ex:
        assert 30 <= e.length <= 60 and e.reasons
        assert e.start.why != "anywhere" and e.end.why != "anywhere"  # cuts land on something
    for a, b in zip(ex, ex[1:]):
        assert a.end.t <= b.start.t  # in order, no overlap
    again, _ = select.choose(timeline, 5, 30, 60, "auto", np.random.default_rng(1))
    assert [(e.start.t, e.end.t) for e in again] == [(e.start.t, e.end.t) for e in ex]
    assert len(select.choose(timeline, 2, 30, 60, "scene")[0]) == 2


def test_short_video_is_one_extract(timeline):
    from dataclasses import replace

    short = replace(timeline, duration=50.0)
    ex, _ = select.choose(short, 5, 30, 60)
    assert len(ex) == 1 and ex[0].start.t == 0 and ex[0].end.t == 50


def test_cli_raw_to_input(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from harvest.cli import app

    monkeypatch.chdir(tmp_path)
    (tmp_path / "raw").mkdir()
    long_video(tmp_path / "raw" / "talk.mp4", scenes=(40, 45, 40))
    res = CliRunner().invoke(app, ["--count", "2", "--seed", "3"])
    assert res.exit_code == 0, res.output
    out = sorted((tmp_path / "input" / "talk").glob("talk_*.mp4"))
    assert 1 <= len(out) <= 2
    assert all(29 <= probe(p).duration <= 61 and probe(p).has_audio for p in out)
    assert (tmp_path / "raw" / "done" / "talk.mp4").exists() and not (tmp_path / "raw" / "talk.mp4").exists()
    assert "no videos in raw/" in CliRunner().invoke(app, []).output
