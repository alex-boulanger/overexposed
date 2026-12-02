"""Re-speak a performance: same timing, intonation and loudness, other sounds, another body.

Strangeness `x` (0..1) decides, phone by phone:
- 0 → 0.5: from your own phones (a ghost of meaning) to the seed's cipher, which swaps every sound for one
  that looks the same on the lips (lip sync holds) and is fixed per seed (a word always becomes the same
  alien word, so it sounds like a language)
- 0.5 → 1: from the cipher to free invention (any sound, lip sync gives way)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from overexposed import chimera, ipa
from overexposed.audio import convolve, eq, impulse, lufs, soft_clip
from overexposed.scales import MODES
from overexposed.hud import Phone
from xenolalia.listen import RATE, Performance

LUFS = -16.0
BREAK = 0.15  # s of silence that ends a phrase
CONS = {"obstruent": 0.08, "sonorant": 0.06}  # s: a consonant's natural length (shares of a gap)
CONS_MIN, VOWEL_MIN = 0.03, 0.04  # s
NEAR = 0.08  # s: how far outside a syllable a recognised vowel may be stamped and still belong to it
BODY_F0 = {"male": 110.0, "female": 205.0, "child": 290.0}  # Hz, a typical speaking median


@dataclass
class Seg:
    t0: float
    dur: float
    heard: str  # "" = nothing heard there (a syllable the recogniser missed)
    spoken: str
    kind: str
    nasal: bool = False


def nuclei(perf: Performance) -> list[tuple[float, float]]:
    """Your syllables: peaks of voiced loudness (a dip of 2 dB between two peaks makes two syllables), each
    spanning where it stays within 6 dB of its peak. → [(start, end)] in s."""
    lv = np.convolve(perf.level, np.ones(3) / 3, mode="same")
    voiced = perf.f0 > 0
    floor = np.percentile(lv, 95) - 25
    ok = voiced & (lv > floor)
    peaks = [i for i in range(1, len(lv) - 1) if ok[i] and lv[i] >= lv[i - 1] and lv[i] > lv[i + 1]]
    kept: list[int] = []
    for i in peaks:  # merge peaks without a real dip between them
        if kept and ok[kept[-1]:i + 1].all() and lv[kept[-1]:i + 1].min() > min(lv[kept[-1]], lv[i]) - 2:
            if lv[i] > lv[kept[-1]]:
                kept[-1] = i
            continue
        kept.append(i)
    spans = []
    for n, i in enumerate(kept):
        lo = (kept[n - 1] + i) // 2 if n else 0
        hi = (kept[n + 1] + i) // 2 if n + 1 < len(kept) else len(lv) - 1
        a = i
        while a > lo and ok[a - 1] and lv[a - 1] > lv[i] - 6:
            a -= 1
        b = i
        while b < hi and ok[b + 1] and lv[b + 1] > lv[i] - 6:
            b += 1
        if (b - a + 1) / RATE >= VOWEL_MIN:
            spans.append((a / RATE, (b + 1) / RATE))
    return spans


def _cons_len(p: str) -> float:
    return CONS["sonorant" if ipa.CONSONANTS[p][1] else "obstruent"]


def phonotactics(segs: list[Seg], lang: ipa.Language) -> list[Seg]:
    """Make the invented sounds fit the language's syllables: consonants between two vowels split into the
    first one's coda and the next one's onset; extras are dropped (their time goes to the sound before, so
    nothing after moves), and a syllable may only end on what the language allows. Your own phones (kept)
    stay as they were."""
    out: list[Seg] = []
    i = 0
    while i < len(segs):
        if ipa.is_vowel(segs[i].spoken):
            out.append(segs[i])
            i += 1
            continue
        j = i
        while j < len(segs) and not ipa.is_vowel(segs[j].spoken):
            j += 1
        run = segs[i:j]
        after_vowel, before_vowel = bool(out) and ipa.is_vowel(out[-1].spoken), j < len(segs)
        n_coda = 0
        if after_vowel and lang.coda != "none":
            n_coda = min(lang.coda_max, len(run) - (min(lang.onset_max, len(run)) if before_vowel else 0))
        n_onset = min(lang.onset_max, len(run) - n_coda) if before_vowel else 0
        keep = set(range(n_coda)) | set(range(len(run) - n_onset, len(run)))
        for k, sg in enumerate(run):
            if k < n_coda and lang.coda == "sonorant" and sg.kind != "kept":
                son = lang.sonorant_like(sg.spoken)
                if son is None:
                    keep.discard(k)
                else:
                    sg.spoken = son
            if k in keep or sg.kind == "kept":
                out.append(sg)
            elif out and abs(out[-1].t0 + out[-1].dur - sg.t0) < 1e-6:
                out[-1].dur += sg.dur  # the sound before holds through
        i = j
    return out


def respell(perf: Performance, rng: np.random.Generator, x: float,
            lang: ipa.Language | None = None) -> list[list[Seg]]:
    """Phrases of timed segments. The rhythm is your syllables': each one gets a vowel over its loud voiced
    part (the recognised one, or an invented one if it heard none), and the consonants heard between two
    syllables share the gap. Inside a phrase segments are back to back (the planner places them so)."""
    lang = lang or ipa.language(rng)
    phones: list[tuple[float, str, bool]] = []
    for t, raw in perf.phones:
        parts, nasal = ipa.normalize(raw)
        phones += [(t, p, nasal) for p in parts]
    syl = nuclei(perf)

    # each syllable takes the recognised vowel stamped nearest inside it; a second vowel there is a diphthong
    vowels: list[list[tuple[str, bool]]] = [[] for _ in syl]
    owner: dict[int, int] = {}
    for k, (t, p, nasal) in enumerate(phones):
        if not ipa.is_vowel(p):
            continue
        near = [j for j, (a, b) in enumerate(syl) if a - NEAR <= t <= b + NEAR]
        if near:
            j = min(near, key=lambda j: abs(t - (syl[j][0] + syl[j][1]) / 2))
            if len(vowels[j]) < 2:
                vowels[j].append((p, nasal))
                owner[k] = j

    # consonants: in the gap after the syllable whose vowel (or stamp time) precedes them
    def slot(t: float) -> int:  # index of the last syllable starting before t (-1: before the first)
        return max((j for j, (a, _) in enumerate(syl) if a <= t), default=-1)
    gaps: dict[int, list[tuple[str, bool]]] = {}
    for k, (t, p, nasal) in enumerate(phones):
        if k in owner or ipa.is_vowel(p):
            continue
        gaps.setdefault(slot(t), []).append((p, nasal))

    def say(p: str, nasal: bool, t0: float, dur: float, heard: bool = True) -> Seg:
        if not heard:
            return Seg(t0, dur, "", p, "free", nasal)
        u = rng.random()
        kind = ("kept" if u < 1 - 2 * x else "cipher") if x <= 0.5 else ("cipher" if u < 2 - 2 * x else "free")
        return Seg(t0, dur, p, {"kept": p, "cipher": lang.table[p], "free": ipa.free(p, rng, lang.sounds)}[kind], kind, nasal)

    # the timeline: vowels on the syllables, consonants fitted into the gaps (codas after the syllable,
    # onsets before the next one; a long gap is a pause between them)
    segs: list[Seg] = []
    edges = [(0.0, 0.0)] + syl + [(perf.duration, perf.duration)]
    for j in range(-1, len(syl)):
        if j >= 0:
            a, b = syl[j]
            vs = vowels[j] or [(str(rng.choice(sorted(v for v in lang.sounds if ipa.is_vowel(v)))), False)]
            step = (b - a) / len(vs)
            for i, (p, nasal) in enumerate(vs):
                segs.append(say(p, nasal, a + i * step, step, heard=bool(vowels[j])))
        cons = gaps.get(j, [])
        if not cons:
            continue
        g0, g1 = edges[j + 1][1], edges[j + 2][0]  # the gap after syllable j
        lens = [_cons_len(p) for p, _ in cons]
        if g1 - g0 >= sum(lens) + BREAK:  # a pause: split codas / onsets by where they were stamped
            mid = (g0 + g1) / 2
            stamps = [t for k, (t, p, _) in enumerate(phones) if k not in owner and not ipa.is_vowel(p) and slot(t) == j]
            n_coda = sum(t < mid for t in stamps) if j >= 0 else 0
            if j + 1 >= len(syl):
                n_coda = len(cons)
            t = g0
            for (p, nasal), d in zip(cons[:n_coda], lens[:n_coda]):
                segs.append(say(p, nasal, t, d)); t += d
            t = g1 - sum(lens[n_coda:])
            for (p, nasal), d in zip(cons[n_coda:], lens[n_coda:]):
                segs.append(say(p, nasal, t, d)); t += d
        else:  # a tight gap: they share it (the vowels around give way if it's too short)
            need = CONS_MIN * len(cons)
            if g1 - g0 < need:
                give = need - (g1 - g0)
                if segs and j >= 0:
                    take = min(give / 2, max(0.0, segs[-1].dur - VOWEL_MIN))
                    segs[-1].dur -= take
                    g0 -= take
                g1 = g0 + max(g1 - g0, need)
            scale = (g1 - g0) / sum(lens)
            t = g0
            for (p, nasal), d in zip(cons, lens):
                segs.append(say(p, nasal, t, d * scale)); t += d * scale
    segs.sort(key=lambda s: s.t0)
    segs = phonotactics(segs, lang)
    for prev, nxt in zip(segs, segs[1:]):  # no overlaps (an onset squeezed into a short gap)
        if prev.t0 + prev.dur > nxt.t0:
            prev.dur = max(0.01, nxt.t0 - prev.t0)

    phrases: list[list[Seg]] = []
    for sg in segs:
        if phrases and sg.t0 - (phrases[-1][-1].t0 + phrases[-1][-1].dur) < BREAK:
            last = phrases[-1][-1]
            last.dur = sg.t0 - last.t0  # back to back: the planner has no gaps inside a phrase
            phrases[-1].append(sg)
        else:
            phrases.append([sg])
    return [ph for ph in phrases if any(ipa.is_vowel(s.spoken) for s in ph)]  # a phrase needs a vowel to sound


def voice_f0(perf: Performance, who: chimera.Singer, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Your intonation, moved to the new body's register (and a little more, or less, expressive)."""
    target = (BODY_F0["male"] * (1 - who.female) + BODY_F0["female"] * who.female) * (1 - who.child) \
        + BODY_F0["child"] * who.child
    target *= rng.uniform(0.9, 1.12)
    k = rng.uniform(0.9, 1.5)
    f = perf.f0
    out = np.where(f > 0, target * (np.maximum(f, 1) / perf.median_f0) ** k, 0.0)
    return np.clip(out, 50, 900) * (f > 0), float(k)


def level(perf: Performance) -> np.ndarray:
    top = np.percentile(perf.level, 95)
    return np.clip((perf.level - (top - 30)) / 30, 0, 1)


def sing(phrases: list[list[Seg]], f0: np.ndarray, amount: float, who: chimera.Singer,
         rng: np.random.Generator) -> tuple[np.ndarray, list[list[float]], str]:
    """Pull the intonation towards a tune: each vowel towards a steady note of a seeded scale (the nearest to
    what you said there), gliding between them; held vowels get vibrato. `amount` 0 = speech, 1 = chant.
    The timing never changes (lip sync). → (pitch track, vibrato spans, the scale's name)."""
    if amount <= 0:
        return f0, [], ""
    voiced = f0 > 0
    if not voiced.any():
        return f0, [], ""
    midi = np.where(voiced, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), 0.0)
    mode = str(rng.choice(sorted(MODES)))
    tonic = round(float(np.median(midi[voiced]))) + int(rng.integers(-3, 3))
    degrees = np.array([tonic + o * 12 + d for o in range(-3, 4) for d in MODES[mode]], float)
    knots, notes, vib = [], [], []
    for sg in (sg for ph in phrases for sg in ph if ipa.is_vowel(sg.spoken)):
        a, b = int(sg.t0 * RATE), max(int(sg.t0 * RATE) + 1, int((sg.t0 + sg.dur) * RATE))
        here = midi[a:b][voiced[a:b]]
        if not len(here):
            continue
        notes.append(float(degrees[np.argmin(np.abs(degrees - np.median(here)))]))
        knots += [(sg.t0, notes[-1]), (sg.t0 + sg.dur, notes[-1])]  # the note holds the whole vowel
        if sg.dur >= 0.15:
            vib.append([round(sg.t0, 4), round(sg.t0 + sg.dur, 4), round(amount * max(25.0, who.vibrato * 1.4), 1)])
        midi[a:b] = np.where(voiced[a:b], midi[a:b] * (1 - amount) + notes[-1] * amount, 0)  # held on the note
    if not notes:
        return f0, [], ""
    t = np.arange(len(midi)) / RATE
    tune = np.interp(t, [k[0] for k in knots], [k[1] for k in knots])  # the glides happen on the consonants
    inside = np.zeros(len(midi), bool)
    for sg in (sg for ph in phrases for sg in ph if ipa.is_vowel(sg.spoken)):
        inside[int(sg.t0 * RATE): int((sg.t0 + sg.dur) * RATE)] = True
    between = voiced & ~inside
    midi[between] = midi[between] * (1 - amount) + tune[between] * amount
    out = np.where(voiced, 440 * 2 ** ((midi - 69) / 12), 0.0)
    return out, vib, f"{mode} on {['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B'][tonic % 12]}"


def in_tune(perf: Performance, phrases: list[list[Seg]], who: chimera.Singer, f0: np.ndarray, work: Path,
            vibrato: list[list[float]]) -> np.ndarray:
    """Chimera's glottis is physical: the pitch it reaches drifts from the one asked for with the vowel and
    the breath (up to ~70 cents on held notes). One trial render, measure each vowel, ask that much off."""
    from xenolalia.listen import prosody

    y, _ = speak(perf, phrases, who, f0, work, artic=False, vibrato=vibrato)
    sf.write(work / "trial.wav", y, chimera.FS)
    got, _ = prosody(work / "trial.wav", perf.duration, max(600.0, 1.5 * float(f0.max())))
    edges, corr = [], []
    for sg in (sg for ph in phrases for sg in ph if ipa.is_vowel(sg.spoken)):
        a, b = int((sg.t0 + 0.02) * RATE), int((sg.t0 + sg.dur - 0.02) * RATE)
        ok = (f0[a:b] > 0) & (got[a:b] > 0)
        if b - a < 3 or ok.sum() < 3:
            continue
        c = float(np.clip(np.median(np.log2(f0[a:b][ok] / got[a:b][ok])), -0.15, 0.15))  # octaves, ≤ 180 cents
        edges += [sg.t0, sg.t0 + sg.dur]
        corr += [c, c]
    if not edges:
        return f0
    shift = np.interp(np.arange(len(f0)) / RATE, edges, corr)  # between vowels: from one correction to the next
    return np.where(f0 > 0, f0 * 2 ** shift, 0.0)


def speak(perf: Performance, phrases: list[list[Seg]], who: chimera.Singer, f0: np.ndarray, work: Path,
          artic: bool = True, vibrato: list[list[float]] | None = None) -> tuple[np.ndarray, dict | None]:
    """Render with chimera-speaker → (mono audio at chimera.FS, articulators at 100 Hz or None)."""
    p = who.source["pressure"]
    score = {
        "phrases": [{"t0": ph[0].t0, "segments": [{"ipa": s.spoken, "dur": s.dur, "nasal": s.nasal} for s in ph]}
                    for ph in phrases],
        "f0": {"rate": RATE, "values": [round(float(v), 2) for v in f0]},
        "level": {"rate": RATE, "values": [round(float(v), 3) for v in level(perf)]},
        "pressure": [max(3.0, p - 4), p + 2], "body": who.body,
        "source": {k: v for k, v in who.source.items() if k != "pressure"},
        "duration": perf.duration,
        "vibrato": vibrato or [],
    }
    (work / "speech.json").write_text(json.dumps(score, ensure_ascii=False))
    cmd = [str(chimera.SPEAKER), str(work / "speech.json"), str(work / "speech.wav")]
    if artic:
        cmd.append(str(work / "speech.artic.json"))
    chimera.run(cmd)
    y, sr = sf.read(work / "speech.wav", dtype="float32")
    assert sr == chimera.FS, sr
    y = chimera.fit(y, int(round(perf.duration * chimera.FS)))
    a = json.loads((work / "speech.artic.json").read_text()) if artic else None
    return y, a


ROOM_RT60, ROOM_WET = 0.35, 0.12  # s, share: a small room, heard through a webcam mic


def master(y: np.ndarray, fs: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """A synthetic voice in a real place: a webcam mic's band (no deep lows, a little presence, no air) and
    a small room behind it, so it sits in the video instead of floating dry on top. Then loudness."""
    if not np.any(y):
        return y
    rng = rng if rng is not None else np.random.default_rng(0)
    x = eq(y.astype(np.float64), fs, 110, 9500, ((2600, 2.5, 1.0), (350, -1.5, 1.0)))
    room = convolve(x, impulse(fs, ROOM_RT60, rng)[:, 0])[: len(x)]
    x = x + ROOM_WET * room / max(np.abs(room).max(), 1e-9) * np.abs(x).max()
    g = 10 ** ((LUFS - lufs(x, fs)) / 20)
    return soft_clip(x * g).astype(np.float32)


def phones_for_hud(phrases: list[list[Seg]]) -> list[Phone]:
    return [Phone(s.t0, s.t0 + s.dur, s.heard, s.spoken, s.kind) for ph in phrases for s in ph]
