import cv2
import numpy as np
import pytest

from teleopsia import blocks, cli, cloud, depth

W, H = 108, 192


def picture():
    img = cv2.resize(np.random.default_rng(0).integers(0, 255, (24, 14, 3), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    z = np.full((H, W), 2.5, np.float32)
    z[60:140, 30:80] = 1.0  # something near, in front of a wall
    return img, z


def test_seen_from_where_it_was_filmed_the_picture_is_whole_and_sharp():
    img, z = picture()
    c = cloud.Cloud((W, H), 2, back=0.0)
    one = np.ones((H, W), np.float32)
    as_is = one * (1 - cloud.DULL) / (cloud.VIVID - cloud.DULL)  # the nearness at which the colour is unchanged
    out = c.surface(img, z, one, as_is, 0, 0, 1.8)
    assert c.void.mean() < 0.01 and np.abs(out.astype(int) - img).mean() < 3  # the video's own pixels, not blurred


def test_turning_extrudes_the_video_and_opens_grey():
    img, z = picture()
    c = cloud.Cloud((W, H), 2)
    one = np.ones((H, W), np.float32)
    out = c.surface(img, z, one, one, 20, 0, 1.8)
    assert 0.02 < c.void.mean() < 0.7 and (out[c.void] == cloud.GREY).all()  # nothing measured there: grey
    flat = cloud.Cloud((W, H), 2)
    flat.surface(img, np.full_like(z, 2.5), one, one, 20, 0, 1.8)
    assert (~c.void).sum() > (~flat.void).sum()  # the jump in depth, stretched: the video extruded


def test_the_camera_turns_the_way_things_move_in_jolts():
    from teleopsia import camera

    cam = camera.Camera(10.0, 24, np.random.default_rng(1))
    still = [cam.step(np.zeros((48, 27), bool), np.zeros((48, 27, 2), np.float32)) for _ in range(24)]
    assert max(abs(y) for y, _ in still) <= camera.DRIFT * 10 + 1e-6  # nothing moves: a slow drift only
    m = np.zeros((48, 27), bool)
    m[10:30, 5:20] = True  # something moving right
    f = np.zeros((48, 27, 2), np.float32)
    f[..., 0] = 3
    moving = [cam.step(m, f) for _ in range(48)]
    assert moving[-1][0] > 5  # it turns that way
    assert len({y for y, _ in moving}) <= 2 * camera.JOLT + 2  # held between jolts
    m2, f2 = m.copy(), -f
    back = [cam.step(m2, f2) for _ in range(72)]
    assert back[-1][0] < -3  # and back the other way


def test_motion_without_the_camera():
    from teleopsia import camera

    a = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (120, 68), np.uint8), (0, 0), 2)
    b = np.roll(a, 3, axis=1)  # the whole picture shifts: the camera moved, not a thing
    m, _ = camera.motion(a, b, 24)
    assert m.mean() < 0.12
    c = a.copy()
    c[40:70, 20:40] = np.roll(a, 4, axis=1)[40:70, 20:40]  # a thing moves
    m, _ = camera.motion(a, c, 24)
    assert m[45:65, 22:38].mean() > m[:20].mean()

def test_depth_holds_steady(monkeypatch):
    rng = np.random.default_rng(0)
    base = rng.random((H, W)).astype(np.float32)
    monkeypatch.setattr(depth, "disparity", lambda img: base + 0.2 * rng.random((H, W)).astype(np.float32))
    d = depth.Depth()
    a = d(np.zeros((H, W, 3), np.uint8))
    b = d(np.zeros((H, W, 3), np.uint8))
    assert 1 <= a.min() and a.max() <= 1 / depth.NEAR + 1e-6
    fresh = depth.Depth()(np.zeros((H, W, 3), np.uint8))
    assert np.abs(b - a).mean() < np.abs(fresh - a).mean() + 1e-6  # held, it moves less than a new estimate


def test_still_things_pile_up_and_moving_ones_leave_a_trail():
    img, z = picture()
    c = cloud.Cloud((W, H), 2)
    still = c.points(img, z)
    for _ in range(10):
        c.age(1 / 24)
        c.remember(still, 2.0, 20)
    light = c.ghosts(0, 0, 1.8, 2.0, 0.2)
    assert light[100, 50].sum() > 0.5  # the same place, again and again
    c2 = cloud.Cloud((W, H), 2, back=0.0)
    flat = np.full((H, W), 2.0, np.float32)
    for i in range(10):  # a bright square crossing a black ground
        f = np.zeros_like(img)
        f[80:110, 5 + 6 * i:25 + 6 * i] = 255
        c2.age(1 / 24)
        c2.remember(c2.points(f, flat), 2.0, 20)
    trail = c2.ghosts(0, 0, 2.0, 2.0, 0.2).sum(2)
    assert (trail[95, 15:75] > 0).mean() > 0.9 and trail[95, 100] < 0.2 * trail[95, 70]  # where it went, not ahead
    assert trail[95, 8] < trail[95, 76]  # the oldest fades
    for _ in range(60):
        c2.age(1 / 24)
        c2.remember(c2.points(np.zeros_like(img), flat), 2.0, 20)
    assert c2.ghosts(0, 0, 2.0, 2.0, 0.2).max() == 0  # then it is gone


def test_past_white_it_stays_white_unless_a_colour_is_asked():
    light = np.array([[[100.0] * 3, [300.0] * 3, [500.0] * 3]], np.float32)
    out, share = cli._expose(light)
    assert tuple(out[0, 0]) == (100,) * 3 and tuple(out[0, 1]) == tuple(out[0, 2]) == (255,) * 3 and share == pytest.approx(2 / 3)
    out, share = cli._expose(light, (0, 79, 255))
    assert tuple(out[0, 0]) == (100,) * 3 and tuple(out[0, 1]) == (255,) * 3 and tuple(out[0, 2]) == (0, 79, 255)
    assert share == pytest.approx(1 / 3)


def test_the_camera_stands_back_the_frame_is_an_object_in_grey():
    img, z = picture()
    one = np.ones((H, W), np.float32)
    near, back = cloud.Cloud((W, H), 2, back=0.0), cloud.Cloud((W, H), 2, back=0.3)
    near.surface(img, z, one, one, 0, 0, 1.8)
    back.surface(img, z, one, one, 0, 0, 1.8)
    assert back.void.mean() > near.void.mean() + 0.1  # smaller in the frame: grey round it


def test_blocks_go_beside_the_trail_on_the_grey():
    look = blocks.Blocks("poster", ((0, 0, 255), (0, 255, 0), (255, 0, 0)), ("x", "dot", "none"), 8)
    monkey = blocks.TICK
    blocks.TICK = 1
    g = blocks.Ghosts((W, H), look, 1.0, 2.5)
    pic = np.full((H, W, 3), 128, np.uint8)
    data = np.zeros((H, W, 2), np.float32)
    data[80:112, 40:72] = (1.0 * 0.8, 0.8)  # a near trail
    now = np.full((H, W), np.inf, np.float32)  # nothing kept: grey
    now[0:40] = 2.0  # but something kept up there
    out = g.draw(pic, data, now)
    assert not g.shown[80:112, 40:72].any()  # never on the trail
    c = g.cell * blocks.SIDE
    assert g.shown[80 - c:80, 40:72].all() and g.shown[112:112 + c, 40:72].all() and g.shown[80:112, 40 - c:40].all()  # beside
    assert not g.shown[:40].any() and not g.shown[112 + c + g.cell:].any()  # not over what is kept, not far from the trail
    assert {tuple(x) for x in out[80 - c:80, 48:64].reshape(-1, 3)} <= {(0, 0, 255), (0, 0, 114)}  # the trail's distance: near
    data[:] = 0  # gone
    g.draw(pic, data, now)
    assert not g.shown.any()
    blocks.TICK = monkey


def test_blocks_vary_by_seed():
    many = [blocks.draw(np.random.default_rng(s)) for s in range(60)]
    assert {b.palette for b in many} == set(blocks.PALETTES) and len({b.signs for b in many}) > 20
    for s in blocks.SIGNS:
        t = blocks.tile(s, 12)
        assert t.shape == (12, 12) and (t.any() == (s != "none"))


def test_the_farthest_is_keyed_out_the_nearest_is_vivid():
    from teleopsia import splat

    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (60, 120, 200)  # one colour
    z = np.repeat(np.linspace(1.0, 2.5, H, dtype=np.float32)[:, None], W, 1)  # near at the top, far at the bottom
    c = cloud.Cloud((W, H), 2)
    pts = c.points(img, z)
    k = splat.Key(0.4)
    k.update(z)
    out = k(pts)
    assert out[:, 2].max() <= k.far * (1 + splat.KEY_SOFT) and len(out) < len(pts)  # the farthest 40 %: gone
    sat = lambda p: p[:, 3:6].max(1) - p[:, 3:6].min(1)  # noqa: E731
    first = sat(pts)[0]
    near, far = out[out[:, 2] < 1.2], out[(out[:, 2] > k.far * 0.9) & (out[:, 8] == 1)]
    assert sat(near).mean() > first * 1.3 and sat(far).mean() < first  # vivid near, dull toward the key
    none = splat.Key(0.0)
    none.update(z)
    assert len(none(pts)) == len(pts)  # 0: nothing keyed out


def test_the_outline_is_sharp_and_cut_where_the_data_says():
    img, z = picture()
    c = cloud.Cloud((W, H), 2, back=0.0)
    keep = np.zeros((H, W), np.float32)
    keep[60:140, 30:80] = 1  # one thing
    out = c.surface(img, z, keep, np.ones((H, W), np.float32), 0, 0, 1.8)
    assert c.void[62:138, 32:78].mean() < 0.01 and c.void[:55].all() and c.void[:, 85:].all()
    row = (out[100].astype(int) != cloud.GREY).any(1)
    assert row[32:78].all() and not row[:28].any() and not row[82:].any()  # in, out: no halo


def test_words_sit_at_their_place_in_the_cloud_and_turn_with_it():
    from teleopsia import words

    wd = object.__new__(words.Words)
    wd.w, wd.h, wd.k, wd.f = 540, 960, 0.5, 900.0
    wd.words = {1: words.Word("chair", 0.8, np.array([400.0, 700.0, 1.2]), 0.0)}
    pic = np.full((960, 540, 3), 128, np.uint8)
    a = wd.draw(pic, 0, 0, 1.8)
    b = wd.draw(pic, 12, 0, 1.8)
    where = lambda o: np.nonzero((o != 128).any(2))  # noqa: E731
    ya, xa = where(a)
    yb, xb = where(b)
    assert abs(xa.mean() - 400) < 80 and abs(ya.mean() - 700) < 40  # where the thing is
    assert abs(xb.mean() - xa.mean()) > 10  # the camera turned: so did the word


def test_presets():
    none = dict.fromkeys(cli.DEFAULTS)
    for s in range(20):
        c = cli._values(cli._preset("calm", cli.PRESET_DIR, cli.DEFAULTS), s, none, cli.DEFAULTS)
        d = cli._values(cli._preset("data", cli.PRESET_DIR, cli.DEFAULTS), s, none, cli.DEFAULTS)
        assert 4 <= c["angle"] <= 8 and c["data"] is False and 3 <= d["trail"] <= 5 and 4 <= d["lag"] <= 10
    assert cli._values(cli._preset("data", cli.PRESET_DIR, cli.DEFAULTS), 1, {**none, "lag": 0}, cli.DEFAULTS)["lag"] == 0


def test_splats_big_where_flat_small_where_detailed():
    from teleopsia import splat

    img = np.full((192, 128, 3), 120, np.uint8)
    img[96:, :] = cv2.resize(np.random.default_rng(0).integers(0, 255, (24, 16, 3), np.uint8), (128, 96), interpolation=cv2.INTER_NEAREST)
    z = np.full((192, 128), 2.0, np.float32)
    pts = splat.points(img, z, None, 200.0)
    solid = pts[pts[:, 8] == 1]
    top, bottom = solid[solid[:, 1] < 0], solid[solid[:, 1] > 0]
    assert top[:, 7].min() == splat.CELLS[0] and bottom[:, 7].mean() < splat.CELLS[1]  # one blob for the flat half
    assert len(top) < len(bottom) / 4 and not (pts[:, 8] < 1).any()  # no jump in depth: no floaters


def test_floaters_hide_from_the_front_and_streak_when_turned():
    from teleopsia import splat

    img, z = picture()
    c = cloud.Cloud((W, H), 2, back=0.0)
    pts = c.points(img, z)
    floats = pts[pts[:, 8] < 1]
    assert len(floats) and floats[:, 2].min() > 1.0 and floats[:, 2].max() < 2.5  # in the jump, between near and far
    uv = floats[:, :2] / floats[:, 2:3]
    assert len(np.unique(uv.round(5), axis=0)) == len(floats) // splat.BEADS  # strings along the line of sight
    turned = cloud.turn(14, 0)
    x = ((floats[:, :3] - (0, 0, 1.8)) @ turned.T + (0, 0, 1.8))
    spread = np.ptp(c.f * x[:, 0] / x[:, 2] - np.repeat(c.f * x[::splat.BEADS, 0] / x[::splat.BEADS, 2], splat.BEADS))
    assert spread > 3  # turned, a string spreads into a streak
    c.remember(pts, 2.0, 10)
    assert c.ghosts(14, 0, 1.8, 2.0, 0.1).max() > 0


def test_a_thing_the_model_outlines_is_never_keyed_out():
    from teleopsia import splat

    img = np.full((H, W, 3), (60, 120, 200), np.uint8)
    z = np.repeat(np.linspace(1.0, 2.5, H, dtype=np.float32)[:, None], W, 1)
    c = cloud.Cloud((W, H), 2)
    pts = c.points(img, z)
    k = splat.Key(0.8)
    k.update(z)
    far = pts[:, 2] > 2.3
    thing = far.astype(np.float32)  # something far, outlined
    out = k(pts, thing)
    assert (out[:, 2] > 2.3).sum() == far.sum() and (k(pts)[:, 2] > 2.3).sum() == 0
    sat = lambda p: p[:, 3:6].max(1) - p[:, 3:6].min(1)  # noqa: E731
    assert sat(out[out[:, 2] > 2.3]).mean() > sat(pts[:1]).mean() * 1.3  # and as vivid as the nearest


def test_each_seed_its_own_look_and_the_same_seed_the_same():
    from teleopsia import look

    tame = [look.draw(np.random.default_rng(s)) for s in range(300)]
    wild = [look.draw(np.random.default_rng(s), wild=True) for s in range(300)]
    for many in (tame, wild):
        assert {m.mask for m in many} == set(look.MASKS) and {m.colour for m in many} == set(look.COLOUR_MODES)
        assert {m.ghosts for m in many} == set(look.GHOSTS) and len({m.pixel for m in many}) >= 4
    assert max(m.back for m in wild) > max(m.back for m in tame) and min(m.grey for m in wild) < min(m.grey for m in tame)
    assert look.draw(np.random.default_rng(7)) == tame[7]


@pytest.mark.parametrize("mode", ["things+near", "things", "slice", "inverted"])
def test_what_is_kept(mode):
    from teleopsia import splat

    z = np.repeat(np.linspace(1.0, 2.5, H, dtype=np.float32)[:, None], W, 1)
    thing = np.zeros((H, W), np.float32)
    thing[150:180, 40:70] = 1  # something far, outlined
    k = splat.Key(0.6, mode, (0.3, 0.6))
    k.update(z)
    kept, near, dist = k.maps(z, thing)
    on = kept >= 0.5
    if mode == "things+near":
        assert on[:40].all() and on[150:180, 40:70].all() and not on[150:180, :30].any()
    elif mode == "things":
        assert on[150:180, 40:70].all() and on.sum() == thing.sum()
    elif mode == "slice":
        rows = on.any(1)
        assert not rows[:40].any() and rows[80:100].all() and not rows[140:].any()  # a band of depth
    else:
        assert not on[150:180, 40:70].any() and on[:150].all()  # the thing is a hole
    assert dist[0].max() < 0.05 and dist[-1].min() > 0.95


@pytest.mark.parametrize("colour", ["vivid", "chroma", "bands", "true"])
def test_colour_modes_pixels_and_outline(colour):
    img, z = picture()
    c = cloud.Cloud((W, H), 2, back=0.0, grey=100)
    c.style(pixel=8, colour=colour, hue=(0, 79, 255), bands=((255, 0, 0), (0, 0, 255)), outline=True)
    keep = np.zeros((H, W), np.float32)
    keep[60:140, 30:80] = 1
    dist = np.repeat(np.linspace(0, 1, H, dtype=np.float32)[:, None], W, 1)
    out = c.surface(img, z, keep, np.ones_like(keep), 0, 0, 1.8, dist).astype(int)
    assert (out[10, 10] == 100).all()  # the grey drawn
    assert (out[100, 30] == (0, 79, 255)).all()  # the cut's edge, in the hue
    inside = out[70:130, 40:70]
    if colour == "chroma":
        assert np.abs(inside[..., 1] / np.maximum(inside[..., 2], 1) - 79 / 255).max() < 0.05  # one hue
    elif colour == "bands":
        assert inside[:20, :, 0].mean() > inside[:20, :, 2].mean() and inside[-10:, :, 2].mean() > inside[-10:, :, 0].mean()
    elif colour == "true":
        assert np.abs(out[65:71, 33:39] - out[64, 32]).max() < 30  # big pixels: a block is one colour


def test_roulette_opens_everything():
    none = dict.fromkeys(cli.DEFAULTS)
    v = [cli._values(cli._preset("roulette", cli.PRESET_DIR, cli.DEFAULTS), s, none, cli.DEFAULTS) for s in range(30)]
    assert all(x["wild"] is True and 1 <= x["trail"] <= 6 and 0.4 <= x["key"] <= 0.9 for x in v)


def test_never_too_many_blocks():
    look = blocks.Blocks("poster", ((0, 0, 255), (0, 255, 0), (255, 0, 0)), ("x", "dot", "none"), 8)
    monkey = blocks.TICK
    blocks.TICK = 1
    g = blocks.Ghosts((W, H), look, 1.0, 2.5)
    data = np.zeros((H, W, 2), np.float32)
    data[::16, :] = (0.8, 0.8)  # trails everywhere
    g.draw(np.full((H, W, 3), 128, np.uint8), data, np.full((H, W), np.inf, np.float32))
    assert 0 < g.on.mean() <= blocks.MOST
    blocks.TICK = monkey
