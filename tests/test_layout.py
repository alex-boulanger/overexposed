import numpy as np
import pytest

from hyperopsia.analyze.base import FrameCtx, Obs
from hyperopsia.config import load_config
from hyperopsia.render.hud import Minimap, Renderer
from hyperopsia.render.layout import BOXES, LABEL_AT, LABELS, Layout, draw_layout, fixed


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


def test_reserved_box_stays_free():
    lay = Layout(slots={"stats": "bl", "ticker": "br", "histogram": "tl"}, chrome={"rulers"})
    box = (0.035, 0.765, 0.38, 0.2)  # bottom-left, like xenolalia's HUD
    r = Renderer((1080, 1350), layout=lay, reserve=box)
    res = _results()
    res["yolo"].append(Obs("yolo", label="legend", conf=0.5, box=(100, 1100, 300, 1250), track_id=13))  # in the box
    res["corners"] = [Obs("corners", points=np.array([[500.0, 100.0], [100.0, 1150.0]]))]
    ctx = FrameCtx(idx=3, t=0.1, fps=30, n_frames=30, out_size=(1080, 1350), scale=1.0, density=1.2, hallucination=0.0,
                   rng=np.random.default_rng(0))
    _, alpha = r.hud(res, ctx, {"yolo": 1.0}, {})
    x0, y0, x1, y1 = r.box
    assert alpha.any() and not alpha[y0:y1, x0:x1].any()  # nothing of ours in their box
    kept = r.above(res)
    assert [o.label for o in kept["yolo"]] == ["person"] and len(kept["corners"][0].points) == 1

def test_panels_stay_out_of_the_middle():

    for s in range(40):
        lay = draw_layout(np.random.default_rng(s))
        assert set(lay.slots.values()) <= {"tl", "tr", "bl", "br"}
        r = Renderer((1080, 1350), layout=lay, reserve=(0.6, 0.035, 0.38, 0.2))  # a box top-right
        spots = []
        real = Renderer._place

        def spy(self, img, panels, spots=spots):
            wrapped = [(n, a, (p[0], p[1], lambda im, x, y, f=p[2], n=n, w=p[0], h=p[1]: (spots.append((n, x, y, w, h)), f(im, x, y))))
                       for n, a, p in panels if p is not None]
            real(self, img, wrapped)
        r._place = spy.__get__(r)
        _draw(r)
        first = spots[: len(spots) // 2]
        for n, x, y, w, h in first:
            assert x + w <= 0.4 * 1080 + 1 or x >= 0.6 * 1080 - 1, (s, n, x, w)  # hugs a side: the middle fifth stays clear
            bx0, by0, bx1, by1 = r.box
            assert x + w <= bx0 or x >= bx1 or y + h <= by0 or y >= by1, (s, n)  # not on their box
        for i, a in enumerate(first):  # no two panels overlap
            for b in first[i + 1:]:
                assert a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1] or a[2] + a[4] <= b[2] or b[2] + b[4] <= a[2], (s, a, b)


def test_keep_two():
    from hyperopsia.render.layout import keep

    lay = Layout(slots={"stats": "tl", "ticker": "bl", "palette": "tr", "histogram": "br"}, chrome={"timecode", "rulers"})
    two = keep(lay, 2, np.random.default_rng(0))
    assert len(two.slots) == 2 and set(two.slots) < set(lay.slots) and two.chrome == {"rulers"}
    assert keep(Layout(slots={"stats": "tl"}), 2, np.random.default_rng(0)).slots == {"stats": "tl"}
