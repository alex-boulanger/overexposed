import numpy as np
import pytest
import soundfile as sf

from exovox import mix, synth
from exovox.compose import MODES, VOICES, compose


def test_all_three_voices_sing():
    for seed in range(40):
        p = compose(seed, 30.0)
        assert all(p.parts[v].notes for v in VOICES), (seed, p.describe())


def test_registers():
    from exovox.compose import hz

    for seed in range(20):
        p = compose(seed)
        from exovox.compose import RANGE

        for role in ("songbird", "seal", "bass"):  # each cast creature stays where it really sings
            rg = RANGE[(role, p.cast[role])]
            if rg:
                assert all(rg[0] - 1e-9 <= n.pitch < rg[1] + 1e-9 for n in p.parts[role].notes), (seed, role, p.cast)
        if p.cast["bass"] == "alligator":
            assert max(hz(n.pitch) for n in p.parts["bass"].notes) <= 120  # its pitch stops there


def test_compose_is_deterministic_and_seeded():
    a, b, c = compose(1), compose(1), compose(2)
    assert a.describe() == b.describe() and a.turns == b.turns
    assert a.describe() != c.describe()
    assert a.singers != c.singers  # every seed has its own people


def test_scale_kinds():
    assert compose(1, 30, "major").mode == "ionian" and compose(1, 30, "minor").mode == "aeolian"
    d = compose(1, 30, "diatonic")
    assert d.mode in MODES and d.scale == MODES[d.mode] and d.edo == 12
    assert all(float(n.pitch).is_integer() for part in d.parts.values() for n in part.notes)  # 12-TET
    m = compose(1, 30, "microtonal")
    assert m.edo != 12 and 0 in m.scale and m.mode == f"{m.edo}-EDO"
    assert {compose(s).edo == 12 for s in range(20)} == {True, False}  # random picks both worlds
    with pytest.raises(ValueError):
        compose(1, 30, "dorian-ish")


def test_harmony_is_consonant_and_sung():
    p = compose(5, 30.0, "diatonic")
    for _, _, ch in p.chords:  # triads, never diminished
        pcs = sorted({round(x) % 12 for x in ch})
        assert len(pcs) == 3
        assert any(sorted(((q - r) % 12) for q in pcs) in ([0, 3, 7], [0, 4, 7]) for r in pcs)
    sung = [n.syl for v in ("human", "choir_low") for n in p.parts[v].notes]
    assert sung and all(any(c in "aeıioöuü" for c in s) for s in sung)  # every note carries a syllable
    assert len(set(sung)) > 5 and p.lexicon


@pytest.mark.parametrize("duration", [8.0, 30.0])
def test_compose_shape(duration):
    p = compose(3, duration)
    beat = 60 / p.bpm
    assert abs(duration / beat - round(duration / beat)) < 1e-9  # whole beats per loop
    assert 50 <= p.bpm <= 82
    assert {k for _, k, _ in [(t, v, k) for t, v, k in p.turns]} <= set(VOICES)
    kinds = [k for _, _, k in p.turns]
    assert "call" in kinds and "response" in kinds
    for part in p.parts.values():  # one voice sings one thing at a time
        for x, y in zip(part.notes, part.notes[1:]):
            assert x.t + x.dur <= y.t + 1e-9
        assert all(n.t < duration for n in part.notes)


def test_wrap_makes_a_loop():
    x = np.arange(10, dtype=float)
    assert mix.wrap(x, 4).tolist() == [0 + 4 + 8, 1 + 5 + 9, 2 + 6, 3 + 7]


def test_envelope_range_and_loop():
    fs, fps = 8000, 30
    t = np.arange(fs * 4) / fs
    x = np.sin(2 * np.pi * 220 * t) * ((t > 1) & (t < 2))  # loud only in the second second
    env = mix.envelope(x, fs, fps, 120)
    assert env.max() == pytest.approx(1.0)
    assert env[:25].max() < 0.05 and env[34:60].min() > 0.9  # quiet before, fast attack, held
    assert abs(env[0] - env[-1]) < 0.05  # continuous across the loop point


def test_mixdown_loudness_and_ceiling():
    rng = np.random.default_rng(0)
    fs = 48000
    t = np.arange(fs * 3) / fs
    stems = {v: (np.sin(2 * np.pi * (110 * (i + 1)) * t) * 0.2 * (t % 1 < 0.6)).astype(np.float32)
             for i, v in enumerate(VOICES)}
    ch = {v: mix.Channel(pan=0.0, gain=1.0, send=0.3, hp=80 if v != "bass" else None, duck=3.0 if v == "bass" else 0)
          for v in VOICES}
    y, rep = mix.mixdown(stems, ch, lead="human", n=fs * 2, fs=fs, rt60=0.5, rng=rng)
    assert y.shape == (fs * 2, 2)
    assert abs(rep["lufs_out"] - mix.TARGET_LUFS) < 0.5
    assert np.abs(y).max() <= mix.CEILING + 1e-6


def test_lufs_reference():
    # BS.1770: a full-scale 997 Hz sine reads -3.01 LUFS per channel; two channels sum to 0.0
    fs = 48000
    t = np.arange(fs * 5) / fs
    x = np.sin(2 * np.pi * 997 * t)
    assert abs(mix.lufs(np.stack([x, x], axis=1), fs)) < 0.2
    assert abs(mix.lufs(np.stack([x, 0 * x], axis=1), fs) + 3.01) < 0.2


def test_arc_loops():
    for seed in range(5):
        p = compose(seed, 30.0)
        v = p.arc(np.linspace(0, 30, 3001))
        assert v.min() == pytest.approx(0, abs=1e-3) and v.max() == pytest.approx(1, abs=1e-3)
        assert p.arc(0.0) == pytest.approx(p.arc(30.0))  # seamless
        assert np.abs(np.diff(v)).max() < 0.05  # smooth


def test_form_is_generative():
    forms = {tuple(x[2] for x in compose(s, 30.0).form) for s in range(20)}
    assert len(forms) >= 10  # the story differs from seed to seed
    for s in range(20):
        f = [x[2] for x in compose(s, 30.0).form]
        assert "tutti" in f and all(a != b for a, b in zip(f, f[1:]))


def test_choir_voice_leading():
    for seed in range(10):
        p = compose(seed)
        assert len({tuple(c[2]) for c in p.chords}) >= 3  # the harmony moves
        for (_, _, a), (_, _, b) in zip(p.chords, p.chords[1:]):
            assert max(abs(x - y) for x, y in zip(a, b)) <= 7.0  # no voice leaps more than a fifth


def test_chimera_renders_all_voices(tmp_path):
    synth.ensure_binaries()
    p = compose(5, 12.0)
    assert all(p.parts[v].notes or p.parts[v].calls for v in ("human", "songbird", "seal", "bass"))
    n = 12 * synth.FS
    x, artic = synth.human("human", p.parts["human"], p, tmp_path, n, p.singers["human"][0], artic_rate=30)
    assert artic["frames"].shape == (12 * 30, len(artic["keys"])) and "jaw" in artic["keys"]
    stems = [x]
    for v in ("songbird", "seal", "bass"):
        y, tele = synth.creature(v, p.cast[v], p.parts[v], tmp_path, n, {}, tele_rate=30, seed=1, jitter=0.35)
        assert tele["frames"].shape[0] == 12 * 30 and tele["keys"][-1] == "out_rms"
        stems.append(y)
    for y in stems:
        assert len(y) == n and np.isfinite(y).all() and np.abs(y).max() > 0.05


def test_long_piece_breathes_several_times():
    from exovox.compose import compose

    p = compose(3, 90.0)
    assert p.waves == 3
    assert len(p.form) >= 2
    last = max(n.t for part in p.parts.values() for n in part.notes)
    assert last > 75  # music all the way through


def test_lead_is_present():
    for s in range(30):
        assert len(compose(s, 30.0).parts["human"].notes) >= 10, s



def test_cast_and_theme():
    casts = {tuple(compose(s, 30.0).cast.items()) for s in range(30)}
    assert len(casts) >= 5 and any(dict(c).get("guest") == "elephant" for c in casts)
    for s in range(10):
        p = compose(s, 30.0)
        assert 3 <= len(p.theme) <= 6 and p.theme_uses >= 1


def test_elephant_guest_calls(tmp_path):
    from exovox.compose import Call, Part

    synth.ensure_binaries()
    part = Part(calls=[Call(0.1, "trumpet", 400.0), Call(1.6, "rumble", 14.0)])
    y, _ = synth.creature("guest", "elephant", part, tmp_path, synth.FS * 5, {})
    assert np.sqrt(np.mean(y[: synth.FS]**2)) > 1e-3 and np.sqrt(np.mean(y[2 * synth.FS:]**2)) > 1e-3


def test_automation_is_periodic():
    form = [(0.0, 4.0, "solo"), (4.0, 10.0, "tutti")]
    a = mix.automation(form, [0.5, 2.0], 10.0, 1000, 14000)
    assert a[:4000].tolist() == a[10000:14000].tolist()  # the tail repeats the start
    assert a[2000] == pytest.approx(0.5) and a[7000] == pytest.approx(2.0)
    assert np.abs(np.diff(a)).max() < 0.01  # crossfades, no jumps


def test_guest_appears():
    for s in range(30):
        p = compose(s, 30.0)
        if "guest" in p.cast:
            assert len(p.parts["guest"].calls) >= 2
