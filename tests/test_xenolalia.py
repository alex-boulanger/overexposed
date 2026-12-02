from pathlib import Path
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


@pytest.mark.parametrize("part", ["mouth", "voice"])
@pytest.mark.parametrize("corner", ["tl", "tr", "bl", "br"])
def test_hud_is_one_boxed_panel(part, corner):
    n = 300
    data = HudData([Phone(0.1, 0.3, "b", "m", "cipher"), Phone(0.3, 0.6, "a", "ɑ", "kept")], ["jaw", "lipAp"],
                   np.random.default_rng(0).random((n, 2)), np.full(n, 110.0), np.full(n, 220.0), 100, "CHIMERA")
    frame = np.zeros((1350, 1080, 3), np.uint8)
    hud = ChimeraHud(data, (1080, 1350), part=part, corner=corner)
    out = hud.draw(frame, 0.2)
    x, y, w, h = hud.rect
    x0, y0, x1, y1 = int(x * 1080), int(y * 1350), int((x + w) * 1080), int((y + h) * 1350)
    assert out[y0:y1, x0:x1].any()
    out[y0:y1, x0:x1] = 0
    assert not out.any()  # everything inside its box
    assert x + w <= 0.42 or x >= 0.58  # a corner, clear of the middle
    picks = {(ChimeraHud(data, (1080, 1350), np.random.default_rng(s)).part,
              ChimeraHud(data, (1080, 1350), np.random.default_rng(s)).corner) for s in range(40)}
    assert {p for p, _ in picks} == {"mouth", "voice"} and len({c for _, c in picks}) == 4

def test_language_sounds_like_one():
    a, b = ipa.language(np.random.default_rng(4)), ipa.language(np.random.default_rng(4))
    assert a.sounds == b.sounds and a.table == b.table
    for p, q in a.table.items():
        assert q in a.sounds and ipa.viseme(p) == ipa.viseme(q)  # lip shape kept
    langs = [ipa.language(np.random.default_rng(s)) for s in range(200)]
    share = lambda p: np.mean([p in L.sounds for L in langs])  # noqa: E731
    assert share("t") > 0.5 > share("q") and share("a") > share("ɤ")  # common sounds are common
    assert {L.coda for L in langs} == set(ipa.CODAS) and {L.onset_max for L in langs} == {1, 2, 3}


def test_phonotactics():
    lang = ipa.Language(sounds=set(ipa.INVENTORY), table={p: p for p in ipa.INVENTORY}, onset_max=1, coda="none",
                        coda_max=1)
    seq = ["a", "s", "t", "r", "o", "n", "k", "i"]
    segs = [speech.Seg(0.1 * i, 0.1, p, p, "cipher") for i, p in enumerate(seq)]
    out = speech.phonotactics(segs, lang)
    assert [s.spoken for s in out] == ["a", "r", "o", "k", "i"]  # CV only: one onset, no codas
    assert sum(s.dur for s in out) == pytest.approx(0.8)  # time kept: dropped sounds' time goes before
    son = ipa.Language(set(ipa.INVENTORY), {p: p for p in ipa.INVENTORY}, onset_max=1, coda="sonorant", coda_max=1)
    out = speech.phonotactics([speech.Seg(0.1 * i, 0.1, p, p, "cipher") for i, p in enumerate(["a", "t", "k", "o"])], son)
    assert [s.spoken for s in out][1] in ("n", "l", "ŋ", "r", "ɾ", "j", "ɫ", "ʎ", "ɲ", "ɳ", "ɭ", "ʀ", "ɰ", "ɹ", "ɻ")
    kept = [speech.Seg(0.1 * i, 0.1, p, p, "kept") for i, p in enumerate(seq)]
    assert [s.spoken for s in speech.phonotactics(kept, lang)] == seq  # your own phones are left alone


def test_sing():
    perf = _perf()
    rng = np.random.default_rng(1)
    phrases = speech.respell(perf, rng, 0.4)
    who = chimera.speaker(np.random.default_rng(2), "female")
    f0, _ = speech.voice_f0(perf, who, rng)
    same, vib0, name0 = speech.sing(phrases, f0, 0.0, who, rng)
    assert (same == f0).all() and vib0 == [] and name0 == ""
    sung, vib, name = speech.sing(phrases, f0, 1.0, who, np.random.default_rng(3))
    assert name and (sung > 0).sum() == (f0 > 0).sum()  # voiced where you were
    for sg in (s for ph in phrases for s in ph if ipa.is_vowel(s.spoken)):
        a, b = int(sg.t0 * RATE), int((sg.t0 + sg.dur) * RATE)
        v = sung[a:b][sung[a:b] > 0]
        if len(v):
            midi = 69 + 12 * np.log2(v / 440)
            assert np.allclose(midi, np.round(midi), atol=1e-6) and np.ptp(midi) < 1e-6  # one steady note
    assert all(t1 - t0 >= 0.15 and c > 0 for t0, t1, c in vib)


def test_folder_batch(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from xenolalia import cli

    monkeypatch.chdir(tmp_path)
    (tmp_path / "input" / "takes").mkdir(parents=True)
    for n in ("b.mov", "a.mp4", "notes.txt"):
        (tmp_path / "input" / "takes" / n).write_bytes(b"")
    calls = []

    def fake(src, seed, out_dir, preset, given, *rest):
        calls.append((src.name, seed, out_dir, preset))
        if src.name == "b.mov":
            raise cli.MediaError("broken")
    monkeypatch.setattr(cli, "_render", fake)
    monkeypatch.setattr(cli.chimera, "ensure_binaries", lambda: None)
    res = CliRunner().invoke(cli.app, ["run", "takes", "--seed", "7", "--preset", "clean-voice"])
    assert [(n, s) for n, s, _, _ in calls] == [("a.mp4", 7), ("b.mov", 8)]  # every video, one seed each
    assert all(o == Path("output/takes") and p == "clean-voice" for _, _, o, p in calls)
    assert res.exit_code == 1 and "b.mov: broken" in res.output  # one failure doesn't stop the batch
    (tmp_path / "input" / "empty").mkdir()
    assert "no videos" in CliRunner().invoke(cli.app, ["run", "empty"]).output
