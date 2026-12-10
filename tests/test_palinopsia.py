import numpy as np

from palinopsia import ink, look, light
from palinopsia.cli import compose
from palinopsia.read import Reading, Thing, parse

W, H = 200, 320
RAW = {
    "scene": {"setting": "kitchen", "lighting": "soft", "empty": ""},
    "objects": [
        {"id": 1, "name": "hand", "bbox": [100, 100, 500, 400], "score": 0.6,
         "mask": [[100, 100, 500, 100, 500, 400, 100, 400]]},
        {"id": 2, "name": "table", "bbox": [0, 300, 1000, 1000], "score": 0.8, "mask": []},
    ],
    "regions": [{"id": 3, "name": "crowd"}],
    "text": [{"string": "BEEF IN THE CENTRE,", "bbox": [100, 700, 900, 800], "score": 0.7}],
    "relations": [{"subject": 1, "predicate": "on", "object": 2}],
    "events": [{"actor": 3, "action": "walking"}],
    "reasoning": "lang: en | hands, table | text overlays are added graphics",
}


def reading(raw=RAW):
    return parse(raw, (W, H))


def test_parse_to_pixels():
    r = reading()
    assert r.scene == {"setting": "kitchen", "lighting": "soft"}
    assert r.things[0].box == (20, 32, 100, 128)
    assert r.things[0].polys[0].tolist() == [[20, 32], [100, 32], [100, 128], [20, 128]]
    assert r.names == {1: "hand", 2: "table", 3: "crowd"}
    assert r.text[0].string == "BEEF IN THE CENTRE,"
    assert r.relations == [(1, "on", 2)] and r.events == [(3, "walking")]
    assert r.reasoning == ["hands, table", "text overlays are added graphics"]  # no "lang:"


def test_surest_skips_the_whole_picture():
    r = reading()
    assert r.surest().name == "hand"  # the table is surer but 70 % of the picture


def test_own_words():
    assert ink.own("plate O.36", ["plate 0.36"])
    assert not ink.own("DID YOU KNOW", ["plate 0.36"])
    assert not ink.own("", ["plate"])


def test_page_sets_what_it_read_and_nothing_else():
    layer = ink.page(reading(), look.Look())
    assert layer.rgb.shape == (H, W, 3) and layer.alpha.shape == (H, W, 1) and layer.type.shape == (H, W)
    joined = " ".join(layer.written)
    for s in ("hand 0.60", "on table", "BEEF IN THE CENTRE", "setting: kitchen", "hands, table"):
        assert s in joined
    assert "table 0.80" not in joined  # the table is the background: it stays picture
    assert layer.alpha[60, 50] == 1  # the hand is paper
    assert layer.alpha[260, 100] < 1 or layer.type[260, 100] > 0  # the table: picture (or a quote set on it)
    assert 0 < layer.type.mean() < 0.5


def test_own_words_are_marked():
    layer = ink.page(reading(), look.Look(), earlier=["BEEF IN THE CENTRE"])
    assert any("its own words" in w for w in layer.written)


def test_capitals():
    assert any("HAND 0.60" in w for w in ink.page(reading(), look.Look(upper=True)).written)


def test_type_fits_its_place():
    font, rows, step = ink.fit("hand 0.60\nholding book", look.Look().font, (0, 0, 400, 300), 1.0)
    assert len(rows) * step <= 300 and max(font.getlength(r) for r in rows) <= 400 and font.size == ink.SIZES[1]
    font, rows, _ = ink.fit("a long thing to say in a tiny place", look.Look().font, (0, 0, 20, 10), 1.0)
    assert font.size == ink.SIZES[0]  # does not fit: the smallest type


def test_page_over_blends_only_paper_and_type():
    layer = ink.page(reading(), look.Look())
    pic = np.random.default_rng(0).integers(0, 255, (H, W, 3)).astype(np.float32)
    naive = pic * (1 - layer.alpha) + layer.rgb * layer.alpha
    assert np.allclose(layer.over(pic), naive, atol=1e-3)
    assert np.allclose(layer.over(pic.astype(np.uint8)), naive, atol=1)


def test_look_from_seed():
    assert look.draw(np.random.default_rng(5)) == look.draw(np.random.default_rng(5))
    assert len({look.draw(np.random.default_rng(s)) for s in range(20)}) > 10


def test_said_again_burns_and_fades():
    r = reading()
    b = light.Burn((W, H), burn=1.0, trail=2.0)
    assert b.step([r], None, [], 0.25) == 0  # first look: nothing said again
    b.step([r], r, [], 0.25)
    hand, table = b.stops[10:30, 6:24].mean(), b.stops[-10:, :].mean()
    assert hand > 0 and table > 0 and b.stops[:6, -10:].max() == 0
    lit = b(np.full((H, W, 3), 200, np.uint8))
    assert lit[60, 50].min() > 200 and lit[5, -5].max() == 200
    before = b.stops.max()
    b.step([parse({}, (W, H))], r, [], 0.25)  # said no more
    assert b.stops.max() < before


def test_own_words_and_own_picture_burn():
    r = reading()
    b = light.Burn((W, H), burn=1.0, trail=2.0)
    b.step([r, r], None, [(150, 0, 200, 20)], 0.25)  # found again in its own picture, and its words read back
    assert b.stops[:5, -10:].min() > 0 and b.stops[10:30, 6:24].mean() > 0


def test_changes_of_mind():
    a = reading()
    renamed = dict(RAW, objects=[dict(RAW["objects"][0], name="glove"), RAW["objects"][1]])
    boxes, scene = light.changes(a, parse(renamed, (W, H)))
    assert boxes == [(20, 32, 100, 128)] * 2 and not scene  # the hand gone, a glove come
    _, scene = light.changes(a, parse(dict(RAW, scene={"setting": "street"}), (W, H)))
    assert scene
    _, scene = light.changes(a, parse(dict(RAW, scene={"setting": "kitchen", "lighting": "hard"}), (W, H)))
    assert not scene  # only a new setting is a new scene
    assert light.changes(None, a) == ([], False)


def test_said_again_fades_to_white_type_included():
    b = light.Burn((W, H), burn=1.0, trail=2.0)
    b.stops[:] = 1
    out = b(np.zeros((H, W, 3), np.uint8))
    assert abs(int(out.mean()) - 127) <= 1  # one stop: half way to white
    b.stops[:] = 0
    assert (b(np.full((H, W, 3), 17, np.uint8)) == 17).all()


def test_video_is_over_and_maybe_grey():
    v = light.video(np.full((H, W, 3), (100, 50, 200), np.uint8), bw=True)
    assert (v[..., 0] == v[..., 1]).all() and v.mean() > 100


def test_misregistration_holds_then_lifts():
    m = light.Misregister((W, H), 24, 1.0, (0, 0, 255), np.random.default_rng(0))
    type_ = np.zeros((H, W), np.float32)
    type_[40:120, 30:90] = 1
    assert m.change(type_, [(20, 32, 100, 128), (150, 250, 190, 300)], False) == 1  # nothing was written at the 2nd
    out = m(np.full((H, W, 3), 255, np.uint8))
    assert out[80, 60, 2] == 255 and out[80, 60, 0] < 200  # the second ink
    for _ in range(40):
        out = m(np.full((H, W, 3), 255, np.uint8))
    assert (out == 255).all()
    assert m.change(type_, [], True) == 1  # a new setting: everywhere
    assert light.Misregister((W, H), 24, 0.0, (0, 0, 255), np.random.default_rng(0)).change(type_, [(0, 0, 9, 9)], True) == 0


def test_compose_stacks_generations():
    layers = [ink.page(reading(), look.Look()) for _ in range(2)]
    base = np.full((H, W, 3), 90, np.uint8)
    out = compose(base, layers)
    assert out.shape == (H, W, 3) and out.dtype == np.uint8 and not (out == 90).all()
