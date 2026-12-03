import numpy as np
import pytest

from hyperopsia import pipeline
from hyperopsia.config import load_config
from hyperopsia.glitch import video
from hyperopsia.glitch.audio import glitch_audio, read_wav, write_wav
from hyperopsia.glitch.plan import Signals, plan
from hyperopsia.ffmpeg import HyperopsiaError, probe
from tests.test_m0 import make_video


def signals(n=90):
    s = Signals()
    rng = np.random.default_rng(0)
    for i in range(n):
        s.add(flow=20.0 if i in (30, 31) else float(rng.random()), info=int(rng.integers(10, 500)),
              new_tracks=int(i == 50))
    return s


def test_plan_is_data_driven_and_deterministic():
    a = plan(signals(), 30, 0.7, np.random.default_rng(1))
    b = plan(signals(), 30, 0.7, np.random.default_rng(1))
    assert a.to_json() == b.to_json()
    assert {30, 31, 50} <= set(a.keyframes) and 0 not in a.keyframes
    assert "flow" in a.reasons[30] and "track" in a.reasons[50]
    assert set(a.drops) <= set(a.keyframes)
    assert all(not (k <= kf <= k + n) for k, n in a.blooms for kf in a.keyframes)
    assert plan(signals(), 30, 0.0, np.random.default_rng(1)).blooms == []


def test_m4v_keyframes_and_datamosh(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=3, size="160x90", fps=30, audio=False)
    m4v = video.encode_m4v(src, tmp_path / "a.m4v", fps=30, keyframes=[10, 45, 77])
    header, vops = video.split_vops(m4v.read_bytes())
    assert len(vops) == 90
    assert [i for i, v in enumerate(vops) if video.vop_type(v) == video.I_VOP] == [0, 10, 45, 77]

    ev = plan(signals(90), 30, 1.0, np.random.default_rng(0))
    ev.drops, ev.blooms = [10, 45, 60], [(20, 5)]  # 60 is a P-frame: must be skipped
    out, rep = video.datamosh(vops, ev)
    assert rep["dropped"] == [10, 45] and rep["bloomed"] == [(20, 5)]
    assert out[10] == out[9] and all(out[j] == out[20] for j in range(21, 26))
    assert len(out) == len(vops)

    bad, n = video.corrupt_bytes(out, np.ones(90), 1.0, np.random.default_rng(0))
    assert n > 0 and bad[0] == out[0]
    assert all(b[:8] == o[:8] for b, o in zip(bad, out))


def test_chroma_abuse_shape():
    f = np.random.default_rng(0).integers(0, 255, (96, 64, 3), np.uint8)
    assert video.chroma_abuse(f, 0) is f
    for amt in (0.3, 0.9):
        g = video.chroma_abuse(f, amt)
        assert g.shape == f.shape and not np.array_equal(g, f)


def test_audio_glitch_keeps_length(tmp_path):
    sr = 44100
    t = np.arange(sr * 2) / sr
    x = (np.sin(2 * np.pi * 440 * t) * 20000).astype(np.int16)
    src = write_wav(tmp_path / "a.wav", np.stack([x, x], 1), sr)
    ev = plan(signals(60), 30, 1.0, np.random.default_rng(0))
    ev.drops, ev.blooms = [10], [(20, 10)]
    out, info = glitch_audio(src, tmp_path, ev, fps=30, intensity=1.0, rng=np.random.default_rng(0))
    y, sr2 = read_wav(out)
    assert sr2 == sr and abs(len(y) - len(x)) < sr * 0.1
    assert info["stutters"] == 1 and info["crush_bursts"] == 1


@pytest.mark.parametrize("steps", [[], ["genloss", "datamosh", "bytes", "chroma", "audio"]])
def test_pipeline_glitch_frame_count(tmp_path, steps):
    src = make_video(tmp_path / "in.mp4", seconds=2, size="320x180")
    cfg = load_config("draft", only=["flow", "stats"], glitch_step=steps, glitch_intensity=1.0)
    info = probe(pipeline.run(src, tmp_path / "out.mp4", cfg))
    assert info.has_audio and abs(info.duration - 2) < 0.3


def test_unknown_glitch_step():
    with pytest.raises(ValueError, match="unknown glitch"):
        load_config(glitch_step=["nope"])


def test_hud_matte_roundtrip():
    from hyperopsia.analyze import FrameCtx, Obs
    from hyperopsia.render.hud import Renderer, composite

    r = Renderer((540, 960))
    ctx = FrameCtx(idx=0, t=0, fps=30, n_frames=1, out_size=(540, 960), scale=1.5, density=1.0,
                   hallucination=0, rng=np.random.default_rng(0))
    res = {"yolo": [Obs("box", label="person", conf=0.9, box=(10, 100, 300, 700), track_id=1)]}
    color, alpha = r.hud(res, ctx, {"yolo": 3.0}, {})
    assert 0 < (alpha > 0).mean() < 0.5
    for bg in (0, 255):
        ref = np.full((960, 540, 3), bg, np.uint8)
        r._draw_hud(ref, res, ctx, {"yolo": 3.0}, None)
        assert np.abs(composite(np.full_like(ref, bg), color, alpha).astype(int) - ref).max() <= 6


@pytest.mark.parametrize("top", [0.0, 1.0])
def test_top_glitch_toggle(tmp_path, top):
    src = make_video(tmp_path / "in.mp4", seconds=2, size="320x180")
    cfg = load_config("draft", only=["flow", "stats"], glitch_intensity=1.0, glitch_overlay=top, keep_intermediates=False)
    info = probe(pipeline.run(src, tmp_path / "out.mp4", cfg))
    assert abs(info.duration - 2) < 0.3


def test_chaos_curve_jumps():
    from hyperopsia.glitch.plan import chaos

    lv = chaos(900, 30, 0.6, np.random.default_rng(3))
    assert lv.min() == 0 and lv.max() == pytest.approx(0.6) and (lv <= 0.6 + 1e-9).all()
    assert (lv == 0).mean() > 0.2 and (lv == 0.6).mean() > 0.2  # mostly at the extremes
    runs = np.diff(np.flatnonzero(np.diff(lv) != 0))
    assert runs.min() >= 1 and np.median(runs) >= 3  # held, not noise
    assert (chaos(900, 30, 0.6, np.random.default_rng(3)) == lv).all()


def test_chaos_plan_breaks_only_where_up():
    from hyperopsia.glitch.plan import chaos

    lv = chaos(90, 30, 0.9, np.random.default_rng(5))
    ev = plan(signals(), 30, 0.9, np.random.default_rng(1), level=lv)
    assert all(lv[d] > 0 for d in ev.drops) and all(lv[f] > 0 for f, _ in ev.blooms)
    ups = np.flatnonzero(np.diff(lv) > 0) + 1
    assert set(ups.tolist()) <= set(ev.keyframes) and all("chaos" in ev.reasons[int(u)] for u in ups)
    assert plan(signals(), 30, 0.9, np.random.default_rng(1)).to_json() == plan(signals(), 30, 0.9, np.random.default_rng(1)).to_json()
    assert "level" in ev.to_json() and "level" not in plan(signals(), 30, 0.9, np.random.default_rng(1)).to_json()


def test_pipeline_chaos_visual(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=2, size="320x180")
    cfg = load_config("draft", only=["flow", "stats"], glitch_intensity=1.0, glitch_chaos=True)
    assert probe(pipeline.run(src, tmp_path / "out.mp4", cfg)).duration == pytest.approx(2, abs=0.3)


def test_overlay_goes_on_top(tmp_path):
    """Another tool's HUD layer (colour | alpha) is drawn over hyperopsia's HUD, in its box."""
    import cv2

    from hyperopsia.ffmpeg import VideoWriter, read_frames

    src = make_video(tmp_path / "in.mp4", seconds=1, size="320x400")
    w, h = 320, 400
    layer = tmp_path / "layer.mkv"
    with VideoWriter(layer, width=2 * w, height=h, fps=10, codec_args=["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]) as wr:
        for _ in range(10):
            color, alpha = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
            color[20:120, 20:150] = (0, 0, 255)
            alpha[20:120, 20:150] = 255
            wr.write(np.concatenate([color, cv2.merge([alpha] * 3)], axis=1))
    cfg = load_config("draft", only=["stats"], glitch_step=[], fps=10, ratio="4:5", overlay=str(layer),
                      reserve=(20 / w, 20 / h, 130 / w, 100 / h))
    out = pipeline.run(src, tmp_path / "out.mp4", cfg)
    info = probe(out)
    f = next(read_frames(out, width=info.width, height=info.height, fps=10, duration=1))
    k = info.width / w
    patch = f[int(40 * k):int(100 * k), int(40 * k):int(130 * k)].reshape(-1, 3).mean(0)
    assert patch[2] > 180 and patch[0] < 60 and patch[1] < 60  # red: the layer, on top of everything
