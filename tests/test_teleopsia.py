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


def test_seen_from_where_it_was_filmed_the_picture_is_whole():
    img, z = picture()
    c = cloud.Cloud((W, H), 1)
    out = c.draw(c.points(img, z), 0, 0, 1.8)
    assert c.void.mean() < 0.02 and np.abs(out.astype(int) - img).mean() < 6


def test_turning_opens_what_the_lens_never_saw():
    img, z = picture()
    c = cloud.Cloud((W, H), 1)
    behind = np.full_like(img, 77)
    out = c.draw(c.points(img, z), 12, 0, 1.8, behind)
    assert 0.02 < c.void.mean() < 0.5
    assert (out[c.void] == 77).all()  # there the flat video shows through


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
    c = cloud.Cloud((W, H), 1)
    still = c.points(img, z)
    for _ in range(10):
        c.age(1 / 24)
        c.remember(still, 2.0, 20)
    light = c.ghosts(0, 0, 1.8, 2.0, 0.2)
    assert light[100, 50].sum() > 0.5  # the same place, again and again
    c2 = cloud.Cloud((W, H), 1)
    for i in range(10):  # a bright square crossing a black ground
        f = np.zeros_like(img)
        f[80:110, 5 + 8 * i:25 + 8 * i] = 255
        c2.age(1 / 24)
        c2.remember(c2.points(f, z), 2.0, 20)
    trail = c2.ghosts(0, 0, 1.8, 2.0, 0.2).sum(2)
    assert (trail[95, 10:85] > 0).mean() > 0.9 and trail[95, 100] == 0  # where it went, not ahead of it
    assert trail[95, 12] < trail[95, 80]  # the oldest fades
    for _ in range(60):
        c2.age(1 / 24)
        c2.remember(c2.points(np.zeros_like(img), z), 2.0, 20)
    assert c2.ghosts(0, 0, 1.8, 2.0, 0.2).max() == 0  # then it is gone


def test_past_white_it_stays_white_unless_a_colour_is_asked():
    light = np.array([[[100.0] * 3, [300.0] * 3, [500.0] * 3]], np.float32)
    out, share = cli._expose(light)
    assert tuple(out[0, 0]) == (100,) * 3 and tuple(out[0, 1]) == tuple(out[0, 2]) == (255,) * 3 and share == pytest.approx(2 / 3)
    out, share = cli._expose(light, (0, 79, 255))
    assert tuple(out[0, 0]) == (100,) * 3 and tuple(out[0, 1]) == (255,) * 3 and tuple(out[0, 2]) == (0, 79, 255)
    assert share == pytest.approx(1 / 3)


def test_the_cloud_has_no_border():
    img, z = picture()
    c = cloud.Cloud((W, H), 1, margin=0.2)
    behind = np.zeros_like(img)
    out = c.draw(c.points(img, z), 0, 0, 1.8, behind)
    edge, middle = np.abs(out[:, 0].astype(int) - img[:, 0]).mean(), np.abs(out[90:100, 50:60].astype(int) - img[90:100, 50:60]).mean()
    assert middle < 6 and out[:, 0].mean() < 0.3 * img[:, 0].mean() + 1  # at the edge, mostly the video behind


def test_ghosts_of_what_has_gone_are_blocks_by_distance():
    look = blocks.Blocks("poster", ((0, 0, 255), (0, 255, 0), (255, 0, 0)), ("x", "dot", "none"), 8)
    monkey = blocks.TICK
    blocks.TICK = 1
    g = blocks.Ghosts((W, H), look, 1.0, 2.5)
    pic = np.full((H, W, 3), 128, np.uint8)
    data = np.zeros((H, W, 2), np.float32)
    data[40:80, 16:48] = (1.0 * 0.8, 0.8)  # a near ghost, strong
    data[120:160, 56:96] = (2.4 * 0.8, 0.8)  # a far one
    data[10:30, 60:100] = (1.0 * 0.1, 0.1)  # an old one, almost gone
    now = np.full((H, W), 2.5, np.float32)
    now[120:160, 56:96] = 2.4  # where the far one was, something is still there: no ghost
    out = g.draw(pic, data, now)
    assert g.shown[48:72, 24:40].all() and not g.shown[128:152, 64:88].any() and not g.shown[10:30, 60:100].any()
    block = out[48:72, 24:40].reshape(-1, 3)
    assert {tuple(c) for c in block} <= {(0, 0, 255), (0, 0, 114)}  # near: the first colour, with its sign darker
    assert (out[~g.shown] == 128).all()
    data[40:80, 16:48] = (2.0 * 0.8, 0.8)  # the same ghost, now read farther: the block keeps its colour
    out = g.draw(pic, data, now)
    assert {tuple(c) for c in out[48:72, 24:40].reshape(-1, 3)} <= {(0, 0, 255), (0, 0, 114)}
    data[40:80, 16:48] = 0  # gone
    g.draw(pic, data, now)
    assert not g.shown.any()
    blocks.TICK = monkey


def test_blocks_vary_by_seed():
    many = [blocks.draw(np.random.default_rng(s)) for s in range(60)]
    assert {b.palette for b in many} == set(blocks.PALETTES) and len({b.signs for b in many}) > 20
    for s in blocks.SIGNS:
        t = blocks.tile(s, 12)
        assert t.shape == (12, 12) and (t.any() == (s != "none"))


def test_the_flat_video_behind_is_a_quieter_layer():
    img, _ = picture()
    back = cli._layer(img, 0.8)
    assert (cli._layer(img, 1.0) == img).all()
    assert back.astype(float).std() < img.astype(float).std() and back.mean() < img.mean()
    sat = lambda a: (a.max(2).astype(int) - a.min(2)).mean()  # noqa: E731
    assert sat(back) < sat(img)


def test_no_border_anywhere_along_the_edge():
    img, z = picture()
    c = cloud.Cloud((W, H), 1)
    out = c.draw(c.points(img, z), 0, 0, 1.8, np.zeros_like(img))
    for edge in (out[0], out[-1], out[:, 0], out[:, -1]):
        assert edge.mean() < 3  # all round, the cloud has faded out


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
