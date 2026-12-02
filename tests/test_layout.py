import numpy as np
import pytest

from pivision.analyze.base import FrameCtx, Obs
from pivision.config import load_config
from pivision.render.hud import Minimap, Renderer
from pivision.render.layout import BOXES, LABEL_AT, LABELS, Layout, draw_layout, fixed


def _results():
    yolo = Obs("yolo", label="person", conf=0.91, box=(100, 120, 400, 700), track_id=12)
    face = Obs("faces", label="face", conf=0.88, box=(200, 150, 320, 290),
               points=np.array([[230, 200], [290, 200], [260, 230], [235, 260], [285, 260]], float))
    stats = Obs("stats", data={"luma": 0.5, "contrast": 0.2, "entropy": 7.1, "sharpness": 40.0, "colorfulness": 30.0,
                               "hist": np.random.default_rng(0).random((3, 32))})
    pal = Obs("palette", data={"colors": [(10, 20, 30), (200, 100, 50)], "share": [0.6, 0.4]})
    clip = Obs("clip", label="selfie", conf=0.3, data={"vocab": 4585, "top": [("selfie", 0.3, 0), ("room", 0.1, 1)]})
    return {"yolo": [yolo], "faces": [face], "stats": [stats], "palette": [pal], "clip": [clip]}


def _draw(r: Renderer) -> np.ndarray:
    ctx = FrameCtx(idx=3, t=0.1, fps=30, n_frames=30, out_size=(r.w, r.h), scale=1.0, density=1.2, hallucination=0.0,
                   rng=np.random.default_rng(0))
    mm = Minimap(np.zeros((90, 160, 3), np.uint8), (1920, 1080), (400, 0, 864, 1080))
    color, alpha = r.hud(_results(), ctx, {"yolo": 12.0}, {}, mm)
    return alpha


def test_layouts_are_seeded_and_vary():
    a, b = draw_layout(np.random.default_rng(5)), draw_layout(np.random.default_rng(5))
    assert a == b
    many = [draw_layout(np.random.default_rng(s)) for s in range(200)]
    assert len({l.describe() for l in many}) == 200
    assert {l.boxes for l in many} == set(BOXES) and {l.label for l in many} == set(LABELS)
    assert len({frozenset(l.slots.items()) for l in many}) > 150
    assert draw_layout(np.random.default_rng(1), "terminal").scheme == "terminal"  # an explicit palette wins


def test_fixed_is_the_classic_hud():
    f = fixed()
    assert f.slots["stats"] == "tl" and f.slots["ticker"] == "bl" and f.boxes == "bracket" and f.scheme == "debug"
    assert f.chrome == set() and f.hue == 0.0


@pytest.mark.parametrize("boxes", BOXES)
@pytest.mark.parametrize("label_at", LABEL_AT)
def test_every_style_draws(boxes, label_at):
    lay = Layout(slots={"stats": "bc", "ticker": "bc", "minimap": "tc", "palette": "tr", "recognition": "br",
                        "histogram": "bl"}, boxes=boxes, label_at=label_at, label="hex", font="triplex", italic=True,
                 upper=False, scale=1.3, chrome={"rulers", "timecode", "centroid"}, scheme="corporate", hue=0.4)
    alpha = _draw(Renderer((1080, 1350), layout=lay))
    assert alpha.any()


def test_stacked_panels_dont_overlap():
    r = Renderer((1080, 1920), layout=Layout(slots={"stats": "tl", "histogram": "tl", "palette": "tl"}))
    spots = []
    real = Renderer._place

    def spy(self, img, panels):
        wrapped = [(n, a, (p[0], p[1], lambda im, x, y, f=p[2], n=n, h=p[1]: (spots.append((n, y, y + h)), f(im, x, y))))
                   for n, a, p in panels if p is not None]
        real(self, img, wrapped)
    r._place = spy.__get__(r)
    _draw(r)
    first = spots[: len(spots) // 2]  # drawn twice (on black and on white): one pass
    assert [n for n, _, _ in first] == ["stats", "palette", "histogram"]
    assert all(a[2] <= b[1] for a, b in zip(first, first[1:]))


def test_config_layout():
    assert load_config().layout == "seed" and load_config().palette is None
    assert load_config(layout="fixed").layout == "fixed"
    with pytest.raises(ValueError):
        load_config(layout="random-ish")
