import numpy as np
import pytest
import soundfile as sf

from overexposed import chimera, ipa
from xenolalia import choir, transcribe as T

CHORDS = [(0.5, 2.0, (48, 55, 64)), (2.5, 4.5, (50, 57, 65))]


@pytest.fixture(scope="module")
def score(tmp_path_factory):
    t = np.arange(T.FS * 5) / T.FS
    y = np.zeros_like(t)
    for a, b, ms in CHORDS:
        env = np.clip((t - a) / 0.02, 0, 1) * np.clip((b - t) / 0.05, 0, 1)
        for m in ms:
            y += env * sum(0.12 / h * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * h * t) for h in range(1, 6))
    f = tmp_path_factory.mktemp("choir") / "chords.wav"
    sf.write(f, y.astype(np.float32), T.FS)
    return T.transcribe(f)


def test_transcribes_chords(score):
    assert sorted(round(n.midi) for n in score.notes) == sorted(m for _, _, ms in CHORDS for m in ms)
    for n in score.notes:
        a, b, _ = CHORDS[0] if n.t0 < 2.2 else CHORDS[1]
        assert abs(n.t0 - a) < 0.05 and abs(n.t1 - b) < 0.12
    assert score.polyphony() > 0.9


def test_one_voice_is_not_a_choir():
    s = T.Score([T.Note(i, i + 0.9, 60 + i, 0.8) for i in range(5)], np.zeros((10, 264)), 6.0)
    assert s.polyphony() == 0 < choir.POLYPHONIC


def test_lines_are_continuous_and_monophonic(score):
    ls = choir.lines(score)
    assert [[round(n.midi) for n in ln.notes] for ln in ls] == [[48, 50], [55, 57], [64, 65]]
    for ln in ls:
        for a, b in zip(ln.notes, ln.notes[1:]):
            assert a.t1 <= b.t0


def test_voices_entering_together_share_a_syllable(score):
    ls = choir.lines(score)
    syl = choir.syllables(ls, ipa.language(np.random.default_rng(1)), np.random.default_rng(1))
    assert len({syl[ln.notes[0].t0] for ln in ls}) == 1
    for ln in ls:
        for ph in choir.script(ln, syl):
            for a, b in zip(ph, ph[1:]):
                assert a.t0 + a.dur == pytest.approx(b.t0)  # back to back
        starts = [s.t0 for ph in choir.script(ln, syl) for s in ph if ipa.is_vowel(s.spoken)]
        assert np.allclose(starts, [n.t0 for n in ln.notes], atol=0.01)  # the vowel is on the note


def test_choir_sings_the_chords(score, tmp_path):
    from scipy.signal import resample_poly

    chimera.ensure_binaries()
    sung = choir.sing(score, np.full(500, 60.0), ipa.language(np.random.default_rng(2)), np.random.default_rng(2), 0.5,
                      tmp_path, artic=True)
    assert len(sung.stems) == 3 and sung.artic["frames"]
    y = choir.mix(sung, chimera.FS, np.random.default_rng(0))
    assert y.shape == (5 * chimera.FS, 2) and np.isfinite(y).all() and np.abs(y).max() <= 0.9
    sf.write(tmp_path / "o.wav", resample_poly(y.mean(1), 147, 320).astype(np.float32), T.FS)
    back = T.transcribe(tmp_path / "o.wav")
    for a, b, ms in CHORDS:  # every chord note is heard again, in the middle of its chord
        mid = (a + b) / 2
        heard = {round(n.midi) for n in back.notes if n.t0 < mid < n.t1}
        assert set(ms) <= heard, (ms, heard)


def test_holes_are_filled_where_the_recording_is_loud():
    n = int(6 * T.FPS)
    note = np.full((n, 88), 0.01)
    fr = lambda t: int(t * T.FPS)  # noqa: E731
    note[fr(0):fr(2), 60 - 21] = 0.6  # a confident note …
    note[fr(2):fr(4), 64 - 21] = 0.25  # … then a faint voice, loud in the recording, two syllables …
    note[fr(4):fr(6), 67 - 21] = 0.25  # … then the same in silence (tape noise)
    level = np.full(600, 60.0)
    level[295:305] = 54.0
    level[400:] = 20.0
    s = T.Score([T.Note(0.0, 2.0, 60.0, 0.6)], np.full((n, 264), 0.01), 6.0, note)
    out = T.fill(s, level, 100)
    assert s.notes[0] in out.notes
    new = [x for x in out.notes if x is not s.notes[0]]
    assert [round(x.midi) for x in new] == [64, 64]  # cut at the loudness dip
    assert new[0].t0 == pytest.approx(2, abs=0.1) and new[-1].t1 == pytest.approx(4, abs=0.15)
    assert new[0].t1 == pytest.approx(3, abs=0.1)
    assert out.polyphony() == s.polyphony() == 0  # never adds a second voice


def test_confident_notes_decide_the_lines(score):
    more = T.Score(score.notes + [T.Note(2.05, 2.45, 60.0, 0.3)], score.contour, score.duration)
    assert len(choir.lines(more, score)) == 3


def test_short_hole_is_held():
    ln = choir.Line([T.Note(0.0, 1.0, 60, 0.5), T.Note(1.2, 2.0, 60, 0.5), T.Note(3.0, 4.0, 60, 0.5)])
    choir.bridge([ln], np.full(400, 60.0))
    assert ln.notes[0].t1 == pytest.approx(1.2) and ln.notes[1].t1 == 2.0  # 0.2 s held, 1 s left alone
