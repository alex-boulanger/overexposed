"""Several singers at once: the transcribed notes split into lines, each line re-sung by its own Chimera voice.
Nothing here knows who sings which consonant, so the words are the seed's language: one syllable per note, shared
by the voices that enter together."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from overexposed import chimera, ipa
from overexposed.audio import convolve, eq, impulse, lufs, soft_clip
from xenolalia import speech
from xenolalia.listen import RATE, Performance
from xenolalia.speech import Seg
from xenolalia.transcribe import Note, Score, fill

POLYPHONIC = 0.3  # share of sounding time with two notes or more (solo voices measured 0.00, choirs 0.59-0.88)
MOST = 6  # lines
TOGETHER = 0.08  # s: onsets this close are one entry (same syllable)
LEGATO = 0.15  # s: a shorter gap is sung through
CONSONANT = 0.07  # s
BRIDGE = 0.3  # s: a shorter hole in the whole choir is held through
SHORT = 0.09  # s: what a note keeps at least when the next one needs its consonant


@dataclass
class Line:
    notes: list[Note] = field(default_factory=list)
    who: chimera.Singer | None = None

    @property
    def centre(self) -> float:
        return float(np.average([n.midi for n in self.notes], weights=[n.dur for n in self.notes]))


def lines(score: Score, sure: Score | None = None) -> list[Line]:
    """Notes → continuous lines, low to high: each note goes to the free line it is closest to. `sure`: the
    confident notes, which decide how many lines there are and where they sit (default: all)."""
    sure = sure or score
    if not score.notes:
        return []
    c = sure.count()
    n = int(np.clip(np.percentile(c[c > 0], 95), 1, MOST))
    ms, w = np.array([x.midi for x in sure.notes]), np.array([x.dur * x.amp for x in sure.notes])
    order = np.argsort(ms)
    cw = np.cumsum(w[order]) / w.sum()
    homes = [float(ms[order][np.searchsorted(cw, (i + 0.5) / n)]) for i in range(n)]
    out = [Line() for _ in range(n)]
    for x in sorted(score.notes, key=lambda x: (round(x.t0 / TOGETHER), -x.amp)):  # an entry: the clearest first
        best = None
        for i, ln in enumerate(out):
            last = ln.notes[-1] if ln.notes else None
            if last and last.t1 > x.t0 + 0.06 and last.t0 > x.t0 - SHORT:
                continue  # busy, and too new to be cut
            busy = max(0.0, last.t1 - x.t0) if last else 0.0
            if busy > 0.06 and busy > 0.35 * last.dur:
                continue
            near = abs(x.midi - last.midi) if last and x.t0 - last.t1 < 1.5 else abs(x.midi - homes[i])
            cost = 0.5 * near + 0.5 * abs(x.midi - homes[i]) + 20 * busy
            if best is None or cost < best[0]:
                best = (cost, i)
        if best is None:
            continue  # more voices than lines: the weakest goes
        ln = out[best[1]]
        if ln.notes and ln.notes[-1].t1 > x.t0:
            ln.notes[-1] = Note(ln.notes[-1].t0, x.t0, ln.notes[-1].midi, ln.notes[-1].amp)
        ln.notes.append(x)
    return sorted((ln for ln in out if ln.notes), key=lambda ln: ln.centre)


def bridge(ls: list[Line], level: np.ndarray) -> None:
    """Short holes where nobody sings but the recording is loud: the voice that stopped last holds on."""
    n = len(level)
    sounding = np.zeros(n, bool)
    for ln in ls:
        for x in ln.notes:
            sounding[int(x.t0 * RATE):int(x.t1 * RATE)] = True
    loud = level > np.percentile(level, 95) - 25
    for ln in ls:
        for i, x in enumerate(ln.notes):
            a = int(x.t1 * RATE)
            if a >= n or sounding[a]:
                continue
            b = a
            while b < n and not sounding[b]:
                b += 1
            nxt = ln.notes[i + 1].t0 if i + 1 < len(ln.notes) else n / RATE
            if b - a <= BRIDGE * RATE and loud[a:b].mean() > 0.5:
                end = min(b / RATE, nxt)
                ln.notes[i] = Note(x.t0, max(x.t1, end), x.midi, x.amp)
                sounding[a:b] = True


def cast(ls: list[Line], rng: np.random.Generator) -> None:
    for ln in ls:
        preset = "male" if ln.centre < 54 else "female" if ln.centre < 66 else "child"
        ln.who = chimera.singer(rng, preset)


def syllables(ls: list[Line], lang: ipa.Language, rng: np.random.Generator) -> dict[float, tuple[str, str]]:
    """One (consonant, vowel) per entry: onset time → syllable, the same for every line entering there."""
    onsets = sorted({n.t0 for ln in ls for n in ln.notes})
    cons = sorted(p for p in lang.sounds if p in ipa.CONSONANTS and p != "ʔ")
    vows = sorted(p for p in lang.sounds if p in ipa.VOWELS)
    weigh = lambda ps: (lambda w: w / w.sum())(np.array([ipa.COMMON.get(p, 0.05) for p in ps]))  # noqa: E731
    out: dict[float, tuple[str, str]] = {}
    start, syl = -1.0, ("", "")
    for t in onsets:
        if t - start > TOGETHER:
            start = t
            syl = (str(rng.choice(cons, p=weigh(cons))), str(rng.choice(vows, p=weigh(vows))))
        out[t] = syl
    return out


def script(ln: Line, syl: dict[float, tuple[str, str]]) -> list[list[Seg]]:
    """A line's notes → phrases: the vowel sits on the note, the consonant leads into it."""
    phrases: list[list[Seg]] = []
    for i, n in enumerate(ln.notes):
        c, v = syl[n.t0]
        joined = bool(phrases) and n.t0 - ln.notes[i - 1].t1 < LEGATO
        lead = min(CONSONANT, n.t0)
        if joined:
            prev = phrases[-1][-1]
            lead = min(CONSONANT, max(0.03, n.t0 - prev.t0 - SHORT))
            prev.dur = max(0.02, n.t0 - lead - prev.t0)
            lead = n.t0 - (prev.t0 + prev.dur)
        else:
            phrases.append([])
        if lead >= 0.02:
            phrases[-1].append(Seg(n.t0 - lead, lead, "", c, "free"))
            at = n.t0
        else:
            at = phrases[-1][-1].t0 + phrases[-1][-1].dur if phrases[-1] else n.t0
        phrases[-1].append(Seg(at, max(0.03, n.t1 - at), NAMES[round(n.midi) % 12] + str(round(n.midi) // 12 - 1), v, "free"))
    return phrases


NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


def melody(ln: Line, score: Score, steady: float) -> tuple[np.ndarray, list[list[float]]]:
    """The line's pitch (Hz at RATE; glides in the gaps it sings through) and its vibrato spans. `steady` 0 keeps
    the measured bends, 1 holds each note."""
    n = int(round(score.duration * RATE))
    midi = np.full(n, np.nan)
    vib = []
    for x in ln.notes:
        a, b = int(x.t0 * RATE), min(n, int(x.t1 * RATE))
        curve = score.bend(x, RATE)[: b - a]
        midi[a:a + len(curve)] = curve * (1 - steady) + float(np.median(curve)) * steady
        if x.dur >= 0.4:
            vib.append([round(x.t0, 3), round(x.t1, 3), round(max(15.0, ln.who.vibrato) * steady, 1)])
    ok = ~np.isnan(midi)
    full = np.interp(np.arange(n), np.flatnonzero(ok), midi[ok])  # consonants and gaps glide to the next note
    return 440 * 2 ** ((full - 69) / 12), vib


def loudness(ln: Line, perf_level: np.ndarray, duration: float) -> np.ndarray:
    """dB at RATE: the recording's own loudness, weighted by how clear this line's note is; silence between."""
    n = int(round(duration * RATE))
    top = max(x.amp for x in ln.notes)
    out = np.full(n, float(perf_level.max()) - 60)
    for x in ln.notes:
        a, b = max(0, int((x.t0 - CONSONANT) * RATE)), int(x.t1 * RATE)
        out[a:b] = perf_level[a:b] + 10 * np.log10(x.amp / top)
    return out


@dataclass
class Sung:
    lines: list[Line]
    stems: list[np.ndarray]
    lead: int  # the line shown in the HUD: the one that sings most
    phrases: list[list[Seg]]
    f0: np.ndarray
    artic: dict | None


def sing(score: Score, perf_level: np.ndarray, lang: ipa.Language, rng: np.random.Generator, steady: float,
         work: Path, artic: bool = False) -> Sung:
    sure, score = score, fill(score, perf_level, RATE)
    ls = lines(score, sure)
    if not ls:
        raise chimera.SynthError("no sung notes found")
    bridge(ls, perf_level)
    cast(ls, rng)
    syl = syllables(ls, lang, rng)
    lead = int(np.argmax([sum(x.dur * x.amp for x in ln.notes) for ln in ls]))

    def one(i: int):
        ln, d = ls[i], work / f"line{i}"
        d.mkdir(exist_ok=True)
        phrases = script(ln, syl)
        f0, vib = melody(ln, score, steady)
        voiced = np.zeros(len(f0), bool)
        for x in ln.notes:
            voiced[int(x.t0 * RATE):int(x.t1 * RATE)] = True
        perf = Performance([], np.where(voiced, f0, 0.0), loudness(ln, perf_level, score.duration), score.duration)
        f0 = speech.in_tune(perf, phrases, ln.who, f0, d, vib)
        y, art = speech.speak(perf, phrases, ln.who, f0, d, artic=artic and i == lead, vibrato=vib)
        return y, art, phrases, perf.f0

    with ThreadPoolExecutor(max_workers=4) as ex:
        done = list(ex.map(one, range(len(ls))))
    return Sung(ls, [x[0] for x in done], lead, done[lead][2], done[lead][3], done[lead][1])


def mix(s: Sung, fs: int, rng: np.random.Generator) -> np.ndarray:
    """Stereo: each line at the weight its notes had in the recording, low voices in the middle, a shared room."""
    n = len(s.stems)
    out = np.zeros((len(s.stems[0]), 2))
    for i, (ln, y) in enumerate(zip(s.lines, s.stems)):
        active = np.zeros(len(y), bool)
        for x in ln.notes:
            active[int(x.t0 * fs):int(x.t1 * fs)] = True
        rms = float(np.sqrt((y[active] ** 2).mean())) if active.any() else 0.0
        if rms < 1e-6:
            continue
        gain = float(np.average([x.amp for x in ln.notes], weights=[x.dur for x in ln.notes])) / rms
        p = 0.0 if i == 0 else 0.55 * (-1) ** i * (i / max(1, n - 1))
        a = (p + 1) * np.pi / 4
        out += gain * y[:, None] * np.array([np.cos(a), np.sin(a)])
    out = eq(out, fs, 70, 11000, ((350, -1.5, 1.0), (2800, 2.0, 1.0)))
    room = convolve(out, impulse(fs, 0.9, rng))[: len(out)]
    out += 0.2 * room / max(np.abs(room).max(), 1e-9) * np.abs(out).max()
    if not np.any(out):
        return out.astype(np.float32)
    return soft_clip(out * 10 ** ((speech.LUFS - lufs(out, fs)) / 20)).astype(np.float32)
