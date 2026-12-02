import json

import numpy as np
import pytest

from overexposed import chimera, ipa
from overexposed.hud import ChimeraHud, HudData, Phone
from xenolalia import speech
from xenolalia.listen import RATE, Performance


def test_normalize_to_chimera():
    assert ipa.normalize("ɡ") == (["g"], False)
    assert ipa.normalize("tʰ") == (["t"], False)
    assert ipa.normalize("uə") == (["u", "ə"], False)  # a diphthong becomes its vowels
    assert ipa.normalize("ɑ̃") == (["ɑ"], True)
    assert ipa.normalize("ẽ") == (["e"], True)  # nasal vowels keep their nasality
    assert ipa.normalize("ʘ") == ([], False)  # nothing Chimera can say


def test_cipher_is_lip_safe_and_seeded():
    a, b = ipa.cipher(np.random.default_rng(1)), ipa.cipher(np.random.default_rng(1))
    assert a == b and a != ipa.cipher(np.random.default_rng(2))
    for src, dst in a.items():
        assert ipa.viseme(src) == ipa.viseme(dst)  # the lips can't tell
    assert sum(s != d for s, d in a.items()) > 0.9 * len(a)
    assert sorted(a.values()) == sorted(a)  # a permutation: distinct sounds stay distinct


SYLLABLES = (0.3, 0.52, 0.74, 2.2, 2.42)  # s: centres of five syllables; the last one goes unrecognised


def _perf(dur=3.0):
    phones = [(0.2, "b"), (0.29, "o"), (0.4, "n"), (0.44, "ʒ"), (0.51, "u"), (0.62, "ʁ"), (0.73, "a"),
              (2.08, "s"), (2.19, "a"), (2.3, "l"), (2.5, "t")]
    n = int(dur * RATE)
    t = np.arange(n) / RATE
    level = 35 + sum(25 * np.exp(-0.5 * ((t - c) / 0.05) ** 2) for c in SYLLABLES)
    f0 = np.where(level > 45, 120.0, 0.0)
    return Performance(phones, f0, level, dur)


def test_syllables_found():
    spans = speech.nuclei(_perf())
    assert len(spans) == len(SYLLABLES)
    for (a, b), c in zip(spans, SYLLABLES):
        assert a < c < b and 0.04 <= b - a <= 0.2


@pytest.mark.parametrize("x,kinds", [(0.0, {"kept"}), (0.5, {"cipher"}), (1.0, {"free"})])
def test_strangeness(x, kinds):
    phrases = speech.respell(_perf(), np.random.default_rng(0), x)
    assert {s.kind for ph in phrases for s in ph if s.heard} == kinds


def test_rhythm_follows_your_syllables():
    perf = _perf()
    phrases = speech.respell(perf, np.random.default_rng(0), 0.4)
    assert len(phrases) == 2  # the pause splits them
    for ph in phrases:
        for a, b in zip(ph, ph[1:]):
            assert a.t0 + a.dur == pytest.approx(b.t0)  # back to back: the lips stay on time
    vowels = [s for ph in phrases for s in ph if ipa.is_vowel(s.spoken)]
    for (a, b), c in zip(speech.nuclei(perf), SYLLABLES):  # one vowel sits on every syllable
        assert any(v.t0 <= c <= v.t0 + v.dur for v in vowels)
    missed = [v for v in vowels if v.heard == ""]
    assert len(missed) == 1 and missed[0].t0 <= 2.42 <= missed[0].t0 + missed[0].dur  # an invented vowel fills it
    assert all(s.dur < 0.25 for ph in phrases for s in ph)  # nothing held for long (it sounded inhaled)


def test_chimera_says_it_on_time(tmp_path):
    chimera.ensure_binaries()
    perf = _perf()
    rng = np.random.default_rng(3)
    who = chimera.singer(rng, "female")
    phrases = speech.respell(perf, rng, 0.5)
    f0, _ = speech.voice_f0(perf, who, rng)
    assert np.median(f0[f0 > 0]) > 150  # moved to the new body's register
    y, artic = speech.speak(perf, phrases, who, f0, tmp_path)
    assert len(y) == 3 * chimera.FS and np.isfinite(y).all() and np.abs(y).max() > 0.05
    planned = artic["segments"]
    sent = [s for ph in phrases for s in ph]
    assert [p[0] for p in planned] == [s.spoken for s in sent]
    for (_, t0, _), s in zip(planned, sent):
        assert t0 == pytest.approx(s.t0, abs=1e-6)  # Chimera starts each sound where it was heard
    score = json.loads((tmp_path / "speech.json").read_text())
    assert score["body"] == who.body


def test_hud_draws():
    n = 300
    data = HudData([Phone(0.1, 0.3, "b", "m", "cipher"), Phone(0.3, 0.6, "a", "ɑ", "kept")], ["jaw", "lipAp"],
                   np.random.default_rng(0).random((n, 2)), np.full(n, 110.0), np.full(n, 220.0), 100, "CHIMERA")
    frame = np.zeros((1350, 1080, 3), np.uint8)
    out = ChimeraHud(data, (1080, 1350)).draw(frame, 0.2)
    assert out.shape == (1350, 1080, 3) and out[1000:].any() and not out[:900].any()  # the panel, at the bottom
