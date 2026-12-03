import numpy as np
import pytest

from paraphasia import grid, look, palette, see

H, W = 320, 256


def disc(cx, cy, rad):
    y, x = np.mgrid[:H, :W]
    return (x - cx) ** 2 + (y - cy) ** 2 < rad**2


IMG = np.random.default_rng(0).integers(90, 160, (H, W, 3), np.uint8)


def run(mem, seen, t0, n, need=0.1):  # n ≥ 12 frames: fully written
    for i in range(n):
        out = mem.step(IMG, seen, t0 + i / 30, 1 / 30, need)
    return out


def test_loud_lets_guesses_in():
    need = see.doubt(np.concatenate([np.full(100, -60.0), np.full(100, -10.0)]), 50)
    assert need[50] == pytest.approx(see.SURE, rel=0.01) and need[-1] == pytest.approx(see.DOUBT, rel=0.1)
    mem, seen = see.Memory(), [see.Seen("cat", 0.6, disc(60, 80, 40)), see.Seen("witch", 0.08, disc(180, 220, 40))]
    assert [r.word for r in run(mem, seen, 0, 20, see.SURE)] == ["cat"]
    assert {r.word for r in run(mem, seen, 1, 20, see.DOUBT)} == {"cat", "witch"}


def test_a_word_stays_a_moment_and_is_written_in():
    mem, seen = see.Memory(), [see.Seen("wall", 0.2, disc(120, 150, 60))]
    r = run(mem, seen, 0, 6)[0]
    assert 0 < r.ink < 1 and (see.owners([r], (H, W)) >= 0).sum() < 0.7 * r.mask.sum()  # only its top yet
    run(mem, seen, 0.2, 12)
    assert run(mem, seen, 0.6, 2, need=0.35)[0].ink == 1  # suddenly quiet: it stays …
    assert run(mem, seen, 0.7, 30, need=0.35) == []  # … then it is erased


def test_a_word_changes_only_after_holding():
    mem, m = see.Memory(), disc(120, 150, 60)
    assert run(mem, [see.Seen("wall", 0.5, m)], 0, 30)[0].word == "wall"
    assert run(mem, [see.Seen("laboratory", 0.5, m)], 1.0, 3)[0].word == "wall"  # a flicker changes nothing
    r = run(mem, [see.Seen("laboratory", 0.5, m)], 1.1, 60)
    assert len(r) == 1 and r[0].word == "laboratory" and r[0].old == "wall"


def test_two_words_for_one_thing_are_one_region():
    out = run(see.Memory(), [see.Seen("lipstick", 0.3, disc(120, 150, 50)), see.Seen("mouth", 0.5, disc(121, 150, 50))], 0, 20)
    assert [r.word for r in out] == ["mouth"]


def test_smaller_regions_on_top_and_no_word_no_pixel():
    out = run(see.Memory(), [see.Seen("face", 0.9, disc(128, 160, 30)), see.Seen("person", 0.9, disc(128, 160, 90))], 0, 20)
    own = see.owners(out, (H, W))
    assert out[own[160, 128]].word == "face" and out[own[160, 60]].word == "person" and own[5, 5] == -1


def pal(name="rose", invert=False):
    return palette.pick(np.random.default_rng(0), name, invert)


def play(g, seen, t0, n, loud=0.5, img=IMG, mem=None, fps=12):
    mem = mem or see.Memory()
    for i in range(n):
        t = t0 + i / fps
        out = mem.step(img, seen(i) if callable(seen) else seen, t, 1 / fps, 0.1)
        g.step(img, out, loud, t, 1 / fps, mem.cut)
        pic = g.draw(out, (W, H), t)
    return out, pic


def make(**k):
    return grid.Grid((512, 640), (40, 60), pal(), np.random.default_rng(1), **k)


def test_palettes():
    assert len(palette.PALETTES) == 16
    drawn = [palette.pick(np.random.default_rng(s)) for s in range(200)]
    assert len({p.name for p in drawn}) == 16 and {p.inverted for p in drawn} == {True, False}
    a, b = pal(), pal(invert=True)
    assert (255 - a.ink == b.ink).all() and np.ptp(b.paper) > 12  # a negative, and never a grey one
    s, n = pal("signal"), pal("signal", True)
    assert (255 - s.paper == n.paper).all() and n.hexa(n.paper) == "0019FF"  # yellow's negative is blue
    for p in drawn:
        assert p.hexa(p.burn) in palette.PURE
        assert min(float(np.abs(p.burn - c).sum()) for c in (p.paper, p.ink, *p.hues)) > 100  # it clashes
    for cw, ch in grid.CELLS:
        assert 1080 % cw == 0 and 1350 % ch < ch and cw / ch == 0.6


def test_words_are_whole():
    g = make(burn=99)
    out, _ = play(g, [see.Seen("glass wall", 0.4, disc(128, 160, 110)), see.Seen("mouth", 0.4, disc(128, 160, 12))], 0, 12)
    rows = ["".join(c or " " for c in row) for row in g.words(out, (g.nx / W, g.ny / H))[0]]
    said = " ".join(rows).split()
    assert {"glass", "wall", "mouth"} == set(said)  # nothing cut, nothing collided
    assert said.count("mouth") == 1  # too small: once, overhanging


def test_stillness_burns_and_motion_refreshes():
    g, mem = make(burn=0.8), see.Memory()
    seen = [see.Seen("wall", 0.9, disc(128, 160, 110))]
    out, _ = play(g, seen, 0, 5, 1.0, mem=mem)
    assert (g.words(out, (g.nx / W, g.ny / H))[0] != "").any()
    out, _ = play(g, seen, 5 / 12, 36, 1.0, mem=mem)
    m = g.own == out[0].id
    assert g.e[m].mean() > 0.9 and not (g.words(out, (g.nx / W, g.ny / H))[0] != "").any()  # the words are gone
    assert g.level[m].mean() > 5  # the cells are paper
    g2 = make(burn=0.8, look=look.Look(burn="pure"))
    _, pic = play(g2, seen, 0, 41, 1.0)
    assert (np.abs(pic.astype(int) - g2.pal.burn.astype(int)).max(2) < 3).mean() > 0.2  # or the pure colour
    g.heat[:] = 1
    g.step(IMG, out, 1.0, 4, 1 / 12)
    for _ in range(6):
        g.heat[:] = 1
        g.step(IMG, out, 1.0, 4, 1 / 12)
    assert g.e[m].mean() < 0.5


def test_quiet_burns_slower():
    a, b = make(burn=4), make(burn=4)
    seen = [see.Seen("wall", 0.9, disc(128, 160, 110))]
    play(a, seen, 0, 24, 1.0)
    play(b, seen, 0, 24, 0.0)
    assert a.e.max() > 2 * b.e.max()


def test_colour_is_motion():
    g, mem = make(), see.Memory()
    tex = np.random.default_rng(3).integers(0, 255, (60, 60, 3), np.uint8)
    import cv2
    tex = cv2.resize(cv2.resize(tex, (15, 15)), (60, 60))
    base = cv2.GaussianBlur(IMG, (0, 0), 3)
    for i in range(12):
        img = base.copy()
        img[130:190, 40 + 8 * i:100 + 8 * i] = tex
        g.step(img, mem.step(img, [], i / 12, 1 / 12, 0.1), 0.5, i / 12, 1 / 12)
    assert g.heat[int(160 / H * g.ny), int(150 / W * g.nx)] > grid.HOT[1]  # the moving patch
    assert (g.heat[: g.ny // 4] < grid.HOT[2]).mean() > 0.9  # the still part


def test_a_change_of_mind_freezes_cells_then_heals():
    for strength in (0.0, 1.0):
        g, mem = make(glitch=strength, burn=99), see.Memory()
        m = disc(128, 160, 100)
        play(g, [see.Seen("wall", 0.6, m)], 0, 12, mem=mem)
        play(g, lambda i: [see.Seen("cabinet", 0.6, m)], 1, 24, mem=mem)
        assert (g.events > 0) == (strength > 0)
        assert (g.until > 60).sum() == 0 and g.until.max() < 1 + 24 / 12 + 2  # it always ends


def test_still_image_still_cells():
    rng = np.random.default_rng(0)
    g, prev = make(glitch=0, burn=99), None
    mem = see.Memory()
    for i in range(30):  # the detector's edges jitter, nothing moves
        img = np.clip(IMG.astype(int), 0, 255).astype(np.uint8)
        out = mem.step(img, [see.Seen("house", 0.7, disc(128 + rng.normal(0, 0.7), 160, 80 + rng.normal(0, 0.7)))], i / 12, 1 / 12, 0.1)
        g.step(img, out, 0.5, i / 12, 1 / 12)
        pic = g.draw(out, (W, H), i / 12).astype(int)
        if prev is not None and i > 12:
            assert (np.abs(pic - prev).max(2) > 30).mean() < 0.06, i
        prev = pic


def test_folder_batch(tmp_path, monkeypatch):
    from pathlib import Path

    from typer.testing import CliRunner

    from paraphasia import cli

    monkeypatch.chdir(tmp_path)
    (tmp_path / "input" / "takes").mkdir(parents=True)
    for n in ("b.mov", "a.mp4", "notes.txt"):
        (tmp_path / "input" / "takes" / n).write_bytes(b"")
    calls = []

    def fake(src, seed, out_dir, *rest):
        calls.append((src.name, seed, out_dir))
        if src.name == "a.mp4":
            raise cli.MediaError("broken")
    monkeypatch.setattr(cli, "_render", fake)
    res = CliRunner().invoke(cli.app, ["takes", "--seed", "7"])
    assert calls == [("a.mp4", 7, Path("output/takes")), ("b.mov", 8, Path("output/takes"))]
    assert res.exit_code == 1 and "a.mp4: broken" in res.output  # one failure doesn't stop the batch
    (tmp_path / "input" / "empty").mkdir()
    assert "no videos" in CliRunner().invoke(cli.app, ["empty"]).output
    assert "not found" in CliRunner().invoke(cli.app, ["nope"]).output


def test_hesitation_writes_both_words_by_share():
    mem, m = see.Memory(), disc(128, 160, 120)
    g = grid.Grid((512, 640), (20, 30), pal(), np.random.default_rng(1), glitch=0, burn=99)
    out, _ = play(g, [see.Seen("face", 0.3, m), see.Seen("diamond", 0.2, m)], 0, 24, mem=mem)  # two words for one thing
    assert len(out) == 1 and out[0].mix["face"] == pytest.approx(0.6, abs=0.05)
    rows = [set("".join(c or " " for c in row).split()) for row in g.words(out, (g.nx / W, g.ny / H))[0]]
    face, diamond = sum("face" in r for r in rows), sum("diamond" in r for r in rows)
    assert face > diamond > 0 and not any(len(r) > 1 for r in rows)  # row by row
    assert diamond / (face + diamond) == pytest.approx(0.4, abs=0.15)
    assert see.shares({"a": 9.0, "b": 0.5}) == {"a": 1.0}  # a faint doubt is not written


def test_sure_regions_take_2x2_letters():
    g = grid.Grid((512, 640), (20, 30), pal(), np.random.default_rng(1), glitch=0, burn=99)
    for conf, big in ((0.9, True), (0.3, False)):
        out, _ = play(g, [see.Seen("person", conf, disc(128, 160, 120))], 0, 24, mem=see.Memory())
        ch, part, _ = g.words(out, (g.nx / W, g.ny / H))
        assert (part > 0).any() == big
        for y, x in zip(*np.where(part == 1)):  # each big letter is whole: four quarters of one character
            assert (part[y:y + 2, x:x + 2] == [[1, 2], [3, 4]]).all() and len(set(ch[y:y + 2, x:x + 2].ravel())) == 1


def test_colour_is_rare():
    g = make()
    rng = np.random.default_rng(0)
    for k in range(20):
        g.heat = rng.random((g.ny, g.nx)) * 3  # everything moves
        assert (g.colour() >= 0).mean() <= g.look.rare + 0.01
    g.heat[:] = 0
    g.heat[:2, :2] = 1
    for _ in range(20):
        hue = g.colour()
    assert hue[0, 0] == 0 and (hue >= 0).sum() <= 9  # little motion: just that


def test_own_font(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    from paraphasia import cli

    monkeypatch.chdir(tmp_path)
    src = next(Path(p) for p, _ in grid.FONTS if Path(p).exists())
    (tmp_path / "fonts").mkdir()
    shutil.copy(src, tmp_path / "fonts" / f"mine{src.suffix}")
    assert cli._font("mine") == cli._font(f"mine{src.suffix}") == Path("fonts") / f"mine{src.suffix}"
    assert make(font=cli._font("mine")).atlas.any()
    (tmp_path / "fonts" / "bad.ttf").write_text("no")
    for name in ("bad", "nope"):
        with pytest.raises(cli.MediaError):
            cli._font(name)


def test_letters_fill_their_cell_and_big_ones_have_one_colour():
    g = grid.Grid((1080, 1350), grid.CELLS[0], pal(), np.random.default_rng(1), glitch=0, burn=99)
    m = g.atlas[g.index["m", 0, 0]]
    assert (m.max(0) > 0.3).mean() > 0.8  # as wide as its cell
    for c in "dpl":  # tall letters aren't clipped
        t = g.atlas[g.index[c, 0, 0]]
        assert max(t[0].max(), t[-1].max()) < 0.3, c
    img = cv2_noise()
    out, _ = play(g, [see.Seen("person", 0.9, disc(128, 160, 120))], 0, 24, mem=see.Memory(), img=img)
    _, part, _ = g.words(out, (g.nx / W, g.ny / H))
    _, fg, _ = g.shown
    assert (part == 1).any()
    for y, x in zip(*np.where(part == 1)):
        assert np.ptp(fg[y:y + 2, x:x + 2].reshape(4, 3), axis=0).max() < 1e-3


def cv2_noise():
    import cv2

    return cv2.resize(np.random.default_rng(5).integers(0, 255, (40, 32, 3), np.uint8), (W, H))  # very uneven cells


def test_the_crop_never_moves(tmp_path, monkeypatch):
    from shared.media import VideoWriter, probe
    from shared.reframe import Reframer
    from paraphasia import cli

    src = tmp_path / "in.mp4"
    with VideoWriter(src, width=640, height=360, fps=12) as w:
        for i in range(24):
            w.write(np.random.default_rng(i).integers(0, 255, (360, 640, 3), np.uint8))

    class Jumpy:  # the person it finds is somewhere else on every frame
        n = 0

        def __call__(self, img):
            Jumpy.n += 1
            m = np.zeros(img.shape[:2], bool)
            x = (Jumpy.n * 97) % (img.shape[1] - 60)
            m[50:200, x:x + 60] = True
            return [see.Seen("person", 0.9, m)]
    crops = []
    real = Reframer.__call__

    def spy(self, frame, focus=None):
        out = real(self, frame, focus=focus)
        crops.append(self.last_crop)
        return out
    monkeypatch.setattr(Reframer, "__call__", spy)
    monkeypatch.setattr(see, "Eye", Jumpy)
    g = grid.Grid((216, 270), (60, 100), pal(), np.random.default_rng(1), glitch=0)
    out = cli._write(src, probe(src), tmp_path / "out.mp4", (216, 270), 2.0, None, np.full(1, 0.2), g)
    assert len(out[2]) == 2 * len(out[1])  # the global glitch gets a signal per written frame
    assert len(crops) >= 20 and len(set(crops)) == 1


def test_looks_vary_and_repeat():
    many = [look.draw(np.random.default_rng(s)) for s in range(200)]
    assert look.draw(np.random.default_rng(3)) == many[3]
    assert {m.ground for m in many} == set(look.GROUNDS) and {m.accent for m in many} == set(look.ACCENTS)
    assert {m.burn for m in many} == set(look.BURNS) and {m.weights for m in many} == set(look.WEIGHTS)
    assert len({m.describe() for m in many}) > 190
    for m in many:
        assert not m.reach and m.words == 1.0 and 0.6 <= m.detail <= 1 and 2.4 <= m.dark <= 3.6 and 0.25 <= m.open <= 0.5


@pytest.mark.parametrize("ground", look.GROUNDS)
@pytest.mark.parametrize("accent", look.ACCENTS)
def test_every_look_draws(ground, accent):
    for burn in look.BURNS:
        lk = look.Look(ground=ground, accent=accent, burn=burn, pure=True, rare=0.15, steps=5)
        g = grid.Grid((512, 640), (40, 60), pal("signal"), np.random.default_rng(1), glitch=0, burn=0.8, look=lk)
        seen = [see.Seen("wall", 0.9, disc(128, 160, 110)), see.Seen("mouth", 0.2, disc(128, 160, 25))]
        out, pic = play(g, seen, 0, 30, 1.0, mem=see.Memory())
        assert pic.std() > 5 and (g.colour(out) >= 0).mean() <= 0.16
        sat = pic.astype(int).max(2) - pic.astype(int).min(2)
        if ground not in ("grey",):
            assert (sat > 60).mean() > 0.05, (ground, accent, burn)  # not a grey picture


def test_the_surer_the_heavier():
    lk = look.Look(weights=("Light", "Regular", "Medium", "SemiBold", "Bold"))
    g = grid.Grid((1080, 1350), grid.CELLS[0], pal(), np.random.default_rng(1), glitch=0, burn=99, look=lk)
    if g.weights < 5:
        pytest.skip("Fira Code not in fonts/")
    w = {}
    for conf in (0.12, 0.9):
        out, _ = play(g, [see.Seen("person", conf, disc(128, 160, 120))], 0, 24, mem=see.Memory())
        ch, _, heavy = g.words(out, (g.nx / W, g.ny / H))
        w[conf] = heavy[ch != ""].mean()
    assert w[0.12] < 1 and w[0.9] == 4
    ink = [g.atlas[g.index["m", 0, k]].sum() for k in range(5)]
    assert ink == sorted(ink)


def test_dark_keeps_most_cells_on_the_dark_end():
    for invert in (False, True):
        light = {}
        for dark in (1.0, 2.5):
            g = grid.Grid((512, 640), (40, 60), pal("rose", invert), np.random.default_rng(1), glitch=0, burn=99, look=look.Look(dark=dark))
            _, pic = play(g, [], 0, 6, mem=see.Memory(), img=cv2_noise())
            light[dark] = (pic @ palette.LUMA).mean()
        assert light[2.5] < 0.85 * light[1.0], (invert, light)


@pytest.mark.parametrize("window", look.WINDOWS)
def test_windows_show_the_video(window):
    lk = look.Look(window=window, open=0.3, detail=0.8)
    g = grid.Grid((512, 640), (20, 30), pal(), np.random.default_rng(1), glitch=0, burn=99, look=lk)
    mem, video = see.Memory(), np.full((640, 512, 3), (40, 200, 90), np.uint8)
    for i in range(20):
        img = cv2_noise()
        out = mem.step(img, [see.Seen("person", 0.9, disc(128, 160, 60))], i / 12, 1 / 12, 0.1)
        g.step(img, out, 0.5, i / 12, 1 / 12)
        g.heat[:, : g.nx // 2] = np.linspace(0.1, 2, g.ny)[:, None]  # half of it moves, unevenly
        pic = g.draw(out, (W, H), i / 12, video)
    m = g.windows(out, g.colour(out) >= 0)
    assert 0.0 < m.mean() <= 0.35
    raw = (np.abs(pic - grid.DIM * video.astype(float)).max(2) < 3).mean()
    assert raw > 0.5 * m.mean()  # the cells show the video, dimmed


def test_preset():
    from paraphasia import cli

    spec, none = cli._preset("soft"), dict.fromkeys(cli.DEFAULTS)
    for s in range(50):
        v = cli._values(spec, s, none)
        assert 0 <= v["glitch_intensity"] <= 0.3 and 0.1 <= v["glitch_overlay"] <= 0.3 and 1 <= v["burn"] <= 3
        assert 0.15 <= v["words"] <= 0.9 and 0.1 <= v["video"] <= 0.9
    assert cli._values(spec, 4, none) == cli._values(spec, 4, none) != cli._values(spec, 5, none)
    assert cli._values(spec, 4, {**none, "burn": 9.0})["burn"] == 9.0  # yours wins
    assert cli._values({}, 4, none) == cli.DEFAULTS
    with pytest.raises(cli.MediaError, match="soft"):
        cli._preset("nope")


def test_fewer_words():
    count = {}
    for share in (1.0, 0.5, 0.05, 0.0):
        g = grid.Grid((1080, 1350), grid.CELLS[0], pal(), np.random.default_rng(1), glitch=0, burn=99, look=look.Look(words=share))
        out, _ = play(g, [see.Seen("wall", 0.4, disc(128, 160, 110))], 0, 12, mem=see.Memory())
        a = g.words(out, (g.nx / W, g.ny / H))[0]
        assert (a == g.words(out, (g.nx / W, g.ny / H))[0]).all()  # the same ones every frame
        count[share] = (a != "").sum() / 4
    assert count[0.5] == pytest.approx(count[1.0] / 2, rel=0.25) and 1 <= count[0.05] < 0.15 * count[1.0] and count[0.0] == 0


@pytest.mark.parametrize("share", [0.0, 0.3, 0.8, 1.0])
def test_video_share_is_reached(share):
    g = grid.Grid((512, 640), (20, 30), pal(), np.random.default_rng(1), glitch=0, burn=99,
                  look=look.Look(window="people", open=share, reach=True))
    out, _ = play(g, [see.Seen("person", 0.9, disc(128, 160, 50))], 0, 12, mem=see.Memory())
    assert g.windows(out).mean() == pytest.approx(share, abs=0.08)


@pytest.mark.parametrize("window", look.WINDOWS)
def test_accents_stay_in_front_of_windows(window):
    lk = look.Look(window=window, open=0.4, accent="motion", pure=True, rare=0.1)
    g = grid.Grid((512, 640), (20, 30), pal(), np.random.default_rng(1), glitch=0, burn=99, look=lk)
    out, _ = play(g, [], 0, 12)
    g.heat[:] = 0.07
    g.heat[:4, :6] = 2
    taken = g.colour(out) >= 0
    w = g.windows(out, taken)
    assert taken.any() and w.any() and not (w & taken).any() and w.mean() <= 0.45  # (thinned in 16ths)


def test_temperaments():
    rng = np.random.default_rng
    assert look.temperament(None, rng(0)) == [] and look.push(look.Look(), [], rng(0)) == (look.Look(), None)
    drawn = [look.temperament("random", rng(s)) for s in range(200)]
    assert {n for d in drawn for n in d} == set(look.TEMPERAMENTS) and {len(d) for d in drawn} == {1, 2}
    for d in drawn:
        for sides in look.TEMPERS.values():
            assert len(set(d) & set(sides)) <= 1
    assert look.temperament("huge, text", rng(0)) == ["huge", "text"]
    for bad in ("nope", "huge,fine"):
        with pytest.raises(ValueError):
            look.temperament(bad, rng(0))
    for (cw, ch) in (c for s in look.TEMPERS["size"].values() for c in s["cell"]):
        assert 1080 % cw == 0 and cw / ch == 0.6


@pytest.mark.parametrize("name", look.TEMPERAMENTS)
def test_every_temperament_draws_and_still_burns(name):
    base = look.replace(look.draw(np.random.default_rng(4)), burn="pure", accent="motion")
    lk, cell = look.push(base, [name], np.random.default_rng(1))
    assert lk != base or cell
    g = grid.Grid((540, 675), cell or grid.CELLS[0], pal(), np.random.default_rng(1), glitch=0, burn=0.8, look=lk)
    mem, video = see.Memory(), np.full((675, 540, 3), (40, 200, 90), np.uint8)
    for i in range(40):
        out = mem.step(IMG, [see.Seen("wall", 0.9, disc(128, 160, 110))], i / 12, 1 / 12, 0.1)
        g.step(IMG, out, 1.0, i / 12, 1 / 12)
        pic = g.draw(out, (W, H), i / 12, video)
    assert pic.std() > 5
    if name == "video":
        assert 0.02 < (np.abs(pic.astype(int) - g.pal.burn.astype(int)).max(2) < 3).mean() < 0.26  # some, never all


@pytest.mark.parametrize("invert", [False, True])
def test_two_steps_are_not_brighter(invert):
    light = {}
    for steps in (2, 6):
        g = grid.Grid((512, 640), (40, 60), pal("ultramarine", invert), np.random.default_rng(1), glitch=0, burn=99,
                      look=look.Look(dark=3.0, steps=steps, burn="pure"))
        _, pic = play(g, [], 0, 6, mem=see.Memory(), img=cv2_noise())
        light[steps] = (pic @ palette.LUMA).mean()
    assert light[2] < 1.1 * light[6], light


@pytest.mark.parametrize("share", [0.1, 0.5, 0.9])
def test_the_burnt_never_take_the_videos_share(share):
    lk = look.Look(window="sure", open=share, reach=True, front=True, burn="pure", rare=0.0)
    g = grid.Grid((512, 640), (20, 30), pal(), np.random.default_rng(1), glitch=0, burn=0.8, look=lk)
    mem, video = see.Memory(), np.full((640, 512, 3), (40, 200, 90), np.uint8)
    for i in range(40):
        out = mem.step(IMG, [see.Seen("wall", 0.9, disc(128, 160, 250))], i / 12, 1 / 12, 0.1)
        g.step(IMG, out, 1.0, i / 12, 1 / 12)
        pic = g.draw(out, (W, H), i / 12, video)
    assert g.e.mean() > 0.9  # everything is burnt
    raw = (np.abs(pic - grid.DIM * video.astype(float)).max(2) < 3).mean()
    assert raw == pytest.approx(share, abs=0.15)


def test_the_video_opens_in_whole_areas():
    g = grid.Grid((512, 640), (20, 30), pal(), np.random.default_rng(1), glitch=0, burn=99,
                  look=look.Look(window="people", open=0.6, reach=True))
    out, _ = play(g, [see.Seen("person", 0.9, disc(128, 160, 30))], 0, 12, mem=see.Memory())
    g.heat[:] = 0
    g.heat[2:8, 3:10] = 2  # something moves there
    for _ in range(30):
        w = g.windows(out)
    assert w.mean() == pytest.approx(0.6, abs=0.08)
    same = np.mean(np.r_[(w[1:] == w[:-1]).ravel(), (w[:, 1:] == w[:, :-1]).ravel()])
    assert same > 0.85  # chunks, not one cell in two
    assert w[2:8, 3:10].mean() > 0.9  # where it moves first
