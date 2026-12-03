import cv2
import numpy as np
import pytest

from autophagia import look, mark
from autophagia import wake as autowake
from paraphasia import see

W, H = 270, 338
R = np.random.default_rng
LK = look.Look(colour=(0, 79, 255), band=(0, 255))


def ground(seed=0):
    return cv2.GaussianBlur(R(seed).integers(40, 200, (H, W, 3), np.uint8), (0, 0), 2)


BLOCK = cv2.resize(R(9).integers(30, 240, (10, 8, 3), np.uint8), (40, 60), interpolation=cv2.INTER_NEAREST)


def walk(w, n, dx=6, dy=0, x0=20, y0=140, bg=None, t0=0):
    """A textured block crossing a still ground; → the pictures."""
    bg = ground() if bg is None else bg
    out = []
    for i in range(n):
        f = bg.copy()
        x, y = x0 + dx * (t0 + i), y0 + dy * (t0 + i)
        f[y:y + 60, x:x + 40] = BLOCK
        out.append(w.step(f, look.seen(f.astype(np.float32), w.look)))
    return out


def wake(lk=LK, burn=99.0, life=5.0):
    return autowake.Wake((W, H), 24, lk, R(1), burn, life)


def test_nothing_moves_nothing_happens():
    w = wake()
    bg = ground()
    for _ in range(30):
        out = w.step(bg, look.seen(bg.astype(np.float32), LK))
    assert not w.shown.any() and (out == look.seen(bg.astype(np.float32), LK)).all()


def test_the_wake_is_the_path():
    w = wake()
    walk(w, 25)
    behind = w.shown[150:190, 40:150].mean()
    assert behind > 0.3  # where it went
    assert w.shown[:100].mean() < 0.01 and w.shown[260:].mean() < 0.01  # nowhere else
    assert not (w.shown & w.moving).any()  # never over the thing itself


def test_streaks_follow_the_motion():
    sortedness = {}
    for name, dx, dy in (("across", 6, 0), ("down", 0, 7)):
        w = wake(lk=look.Look(colour=(0, 79, 255), band=(0, 255), down=True))
        walk(w, 22, dx, dy, x0=20 if dx else 110, y0=140 if dx else 10)
        y = w.held.astype(np.float32) @ look.LUMA
        m = w.shown
        rows = np.diff(y, axis=1)[m[:, 1:] & m[:, :-1]]
        cols = np.diff(y, axis=0)[m[1:] & m[:-1]]
        sortedness[name] = (np.mean(rows >= -1), np.mean(cols >= -1))
    assert sortedness["across"][0] > sortedness["across"][1] + 0.1  # sorted along the rows …
    assert sortedness["down"][1] > sortedness["down"][0] + 0.1  # … or the columns, as it went


def test_sorting_is_only_a_new_order():
    w = wake()
    walk(w, 20)
    m = w.shown.copy()
    before = sorted(map(tuple, w.held[m].round(3)))
    w._sort(m)
    assert sorted(map(tuple, w.held[m].round(3))) == before
    again = w.held.copy()
    w._sort(m)
    assert np.allclose(w.held, again)  # sorted once, it stays (no flicker)


def test_the_motion_pushes_the_wake_on():
    w = wake()
    walk(w, 20)
    left = w.shown.copy()
    walk(w, 6, t0=20)  # it goes on moving right
    a, b = np.nonzero(left)[1].mean(), np.nonzero(w.shown)[1].mean()
    assert b > a + 3


def test_a_wake_burns_then_goes():
    w = wake(burn=0.3, life=2.0)
    walk(w, 20)
    hot = (np.abs(look.seen((w.held * 2 ** (np.minimum(w.age, 9) / 0.3)[..., None]), w.look).astype(int) - (0, 79, 255)).max(2) < 3)
    assert hot[w.shown].mean() > 0.3
    bg = ground()
    for _ in range(24 * 3):
        w.step(bg, look.seen(bg.astype(np.float32), LK))
    assert not w.shown.any()


def test_loud_lets_slower_things_write(monkeypatch):
    monkeypatch.setattr(autowake, "SPEED", 0.08)  # this block is just too slow to write when it is quiet
    bg = ground()
    a, b = bg.copy(), bg.copy()
    a[140:170, 20:40] = BLOCK[:30, :20]
    b[140:170, 21:41] = BLOCK[:30, :20]  # small, 1 px: slow
    seen = {}
    for loud in (0.0, 1.0):
        w = wake()
        w._motion(bg, loud)  # what is usually there
        w._motion(a, loud)
        seen[loud] = w._motion(b, loud)[2].sum()
    assert seen[1.0] > 0 == seen[0.0]


@pytest.mark.parametrize("kind", look.OVERFLOWS)
def test_one_colour_past_white(kind):
    lk = look.Look(overflow=kind, colour=(0, 79, 255), bw=True)
    y = np.linspace(0, 2000, 500, dtype=np.float32)
    pic = look.seen(np.repeat(y[None, :, None], 3, 2), lk)[0].astype(float)
    assert (np.ptp(pic[y <= 255], axis=1) == 0).all()  # grey
    over = pic[y > 256]
    assert np.abs(over - over[:, 2:] * np.array([0, 79 / 255, 1])).max() < 2 and over[0][2] > 240  # nothing but that colour


def test_colour_by_default():
    p = ground()
    assert np.abs(look.seen(p.astype(np.float32), look.Look()).astype(float) - look.GREY * p).max() < 1.5


def test_looks_vary():
    many = [look.draw(R(s)) for s in range(200)]
    assert {m.overflow for m in many} == set(look.OVERFLOWS) and {m.down for m in many} == {True, False}
    assert len({m.colour for m in many}) == len(mark.COLOURS) and look.draw(R(3)) == many[3]


def region(i, word, conf, x0, y0, x1, y1):
    m = np.zeros((160, 128), np.float32)
    m[y0:y1, x0:x1] = 1
    return see.Region(i, word, conf, m, np.zeros(3), 0, 0, np.zeros(2))


@pytest.mark.parametrize("style", mark.STYLES)
def test_marks_are_where_things_are(style):
    k = mark.Marker((1080, 1350), mark.bgr("orange"), style)
    k.see([region(1, "person", 0.9, 32, 40, 64, 120), region(2, "wall", 0.9, 0, 0, 128, 150)], 0.1)
    assert [m.word for m in k.marks.values()] == ["person"]  # a background isn't a thing
    assert k.marks[1].centre == pytest.approx([47.5 * 1080 / 128, 79.5 * 1350 / 160])
    pic = k.draw(np.full((1350, 1080, 3), 60, np.uint8))
    assert (pic == (0, 79, 255)).all(2).mean() > 0.005
    on = k.draw(np.full((1350, 1080, 3), (0, 79, 255), np.uint8))
    assert (on == 0).all(2).mean() > 0.005  # over the colour: black
    many = [region(i, "a", 0.1 * i, 4 * i, 4 * i, 4 * i + 30, 4 * i + 30) for i in range(1, 9)]
    n = [len(k.marks)]
    for _ in range(40):
        k.see(many, 0.1)
        n.append(len(k.marks))
    assert max(n) == mark.MOST and max(np.diff(n)) == 1  # one at a time
    k.draw(pic)





def test_marks_hold_still():
    k = mark.Marker((1080, 1350), mark.bgr("orange"), "axes")
    k.see([region(1, "person", 0.9, 32, 40, 64, 120)], 0.1)
    at = k.marks[1].centre.copy()
    for d in (0, 1, 0, 1):  # the edge jitters
        k.see([region(1, "person", 0.9, 32 + d, 40, 64 + d, 120)], 0.1)
    assert np.abs(k.marks[1].centre - at).max() < 1
    k.see([], 0.5)
    assert 1 in k.marks  # lost, but it stays a while …
    k.see([], 3)
    assert not k.marks  # … then it goes

def test_marks_follow_their_thing():
    k = mark.Marker((1080, 1350), mark.bgr("orange"), "box")
    for i in range(30):  # a person crossing, seen all along
        k.see([region(1, "person", 0.9, 10 + 3 * i, 40, 40 + 3 * i, 120)], 0.1)
    assert 1 in k.marks and k.marks[1].centre[0] == pytest.approx((25 + 3 * 29) * 1080 / 128, rel=0.08)


def test_colours():
    assert mark.bgr("orange") == mark.bgr("#FF4F00") == (0, 79, 255)
    for bad in ("nope", "12345", "GGGGGG"):
        with pytest.raises(ValueError):
            mark.bgr(bad)


def test_things_are_where_the_video_says_and_what_the_output_says():
    person = region(1, "person", 0.6, 32, 40, 64, 120)
    witch = region(7, "witch", 0.7, 30, 30, 66, 100)  # covers most of it
    far = region(8, "wall", 0.9, 90, 0, 128, 30)
    [r] = mark.rename([person], [far, witch])
    assert (r.word, r.conf, r.id) == ("witch", 0.7, 1) and (r.mask == person.mask).all()
    [r] = mark.rename([person], [far])
    assert r.word == "person"  # nothing seen there: its own name
    scene = region(9, "exhibition", 0.9, 0, 0, 128, 160)
    huge = region(10, "building", 0.9, 0, 0, 120, 125)
    assert mark.rename([person], [scene, huge])[0].word == "person"  # a scene doesn't name a thing
    k = mark.Marker((1080, 1350), mark.bgr("orange"), "box")
    k.see([person], 0.1)
    at = k.marks[1].centre.copy()
    assert mark.rename([person], [region(7, "witch", 0.55, 30, 30, 66, 100)])[0].word == "person"  # less sure than of the real one
    assert mark.rename([region(1, "person", 0.4, 32, 40, 64, 120)], [witch]) == []  # not sure of the real thing: unmarked
    k.see(mark.rename([person], [witch]), 0.1)
    assert k.marks[1].word == "witch" and np.abs(k.marks[1].centre - at).max() < 1  # renamed in place


def test_presets():
    from autophagia import cli

    none = dict.fromkeys(cli.DEFAULTS)
    get = lambda name, s, given=none: cli._values(cli._preset(name, cli.PRESET_DIR, cli.DEFAULTS), s, given, cli.DEFAULTS)  # noqa: E731
    for s in range(40):
        v = get("soft", s)
        assert 1.5 <= v["trail"] <= 3 and 3 <= v["burn"] <= 6 and v["marks"] is True
        assert v["glitch_overlay"] == 0 and v["colour"] is None
        assert 5 <= get("drip", s)["trail"] <= 9
    assert {get("drip", s)["marks"] for s in range(40)} == {True, False}
    assert get("soft", 4) == get("soft", 4) != get("soft", 5)
    assert get("drip", 4, {**none, "trail": 3.0})["trail"] == 3  # yours wins
    with pytest.raises(cli.MediaError, match="drip, soft"):
        cli._preset("nope", cli.PRESET_DIR, cli.DEFAULTS)


