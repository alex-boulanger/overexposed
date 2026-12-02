"""Procedural choir. One seed → one piece.

- a scale: major, minor, any diatonic mode (12-TET, triads, no diminished, root motion by fourths, fifths and
  thirds) or microtonal (an EDO ≠ 12, its own chords); "random" lets the seed pick
- every singer is generated: a blend of the male/female/child anatomies and a voice source (breath,
  tension, pressure, roughness, fry, vibrato) that follows the arc
- a lead human sings an invented language; a songbird and a seal trade calls and responses with it
  (overlaps when intense); held melody notes land on chord tones
- a three-part human choir chants the same words homophonically (or hums), with voice-leading
- an alligator bass plays the chord roots (or holds a pedal)
- the form is generated: a random intensity curve over the loop (peaks anywhere), cut into episodes, each
  with its own texture (tutti, dialogue, canon, chorale, solo, creatures, breath), cast, harmonic rhythm
  and key; the loop point is always home, so the end flows into the start

Time is in seconds; notes may cross the loop end (the mix wraps them onto the start).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

LEAD, BIRD, SEAL, BASS = "human", "songbird", "seal", "bass"
CHOIR = {"choir_low": "male", "choir_mid": "female", "choir_high": "child"}
CHOIR_RANGE = {"choir_low": (43.0, 57.0), "choir_mid": (55.0, 69.0), "choir_high": (62.0, 76.0)}  # MIDI
VOICES = (LEAD, *CHOIR, BIRD, SEAL, BASS)
SINGERS = (LEAD, BIRD, SEAL)  # call-and-response
HUMANS = (LEAD, *CHOIR)
MODES = {  # consonant diatonic modes (semitones)
    "ionian": [0, 2, 4, 5, 7, 9, 11], "dorian": [0, 2, 3, 5, 7, 9, 10], "lydian": [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10], "aeolian": [0, 2, 3, 5, 7, 8, 10],
}
EDOS = (17, 19, 22, 24, 31)  # microtonal: equal divisions of the octave, never 12
SCALES = ("random", "major", "minor", "diatonic", "microtonal")
ROOT_MOTION = {3: 3, 4: 3, -2: 2, 2: 1, 1: 1, -1: 1}  # scale degrees: up a 4th, up a 5th, down a 3rd, ...
# the lead sings an invented language, written in Turkish orthography: Chimera's Turkish front end reads it
# letter by letter as IPA (ş ʃ, ç tʃ, c dʒ, j ʒ, y j, ı ɯ, ö ø, ü y), one syllable per note
ONSETS = ("k", "t", "p", "b", "d", "g", "m", "n", "l", "r", "s", "z", "ş", "ç", "c", "j", "v", "f", "h", "y")
NUCLEI = ("a", "e", "ı", "i", "o", "ö", "u", "ü")
CODAS = ("n", "m", "r", "l", "s", "ş")
BODIES = ("male", "female", "child")
LEAD_ROOT = {"male": 48.0, "female": 57.0, "child": 62.0}  # MIDI
# the creature roles (high = BIRD, mid = SEAL, low = BASS) are cast per seed from Chimera's creatures
CALLS = {"songbird": ("trill", "chirps", "flute", "buzz"), "seal": ("zap", "trill", "whistle", "chug"),
         "alligator": ("bellow", "hiss"), "elephant": ("trumpet", "squeak", "rumble")}
CAST = {  # role → (creature, weight)
    BIRD: (("songbird", 0.75), ("seal", 0.25)),
    SEAL: (("seal", 0.7), ("songbird", 0.3)),
    BASS: (("alligator", 0.55), ("seal", 0.45)),
}
GUEST = "guest"  # sometimes an elephant drops in: calls only (its trumpet can't hold a note)
RANGE = {  # (role, creature) → MIDI range the creature really sings in that role (None: the lead's octave)
    (BIRD, "songbird"): (68.0, 89.0), (BIRD, "seal"): (66.0, 84.0),
    (SEAL, "seal"): None, (SEAL, "songbird"): (68.0, 84.0),
    (BASS, "alligator"): (35.0, 46.5),  # the alligator's pitch stops at 120 Hz
    (BASS, "seal"): (40.0, 56.0),
}
NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


@dataclass
class Note:
    t: float  # start (s)
    dur: float  # (s)
    pitch: float  # MIDI
    glide: float = 0.0  # semitones reached by the end of the note
    amp: float = 1.0
    syl: str = "a"  # sung syllable (Turkish orthography → IPA)
    params: dict[str, float] = field(default_factory=dict)  # creature parameters for this note


@dataclass
class Call:
    t: float
    id: str
    pitch: float  # Hz
    amp: float = 1.0


@dataclass
class Singer:
    """One generated voice: anatomy (blend of the three bodies) and source (Chimera's VoiceSource fields)."""
    female: float
    child: float
    source: dict[str, float]
    vibrato: float  # cents on held vowels


SECTION = 2  # singers per choir part


def singer(rng: np.random.Generator, preset: str) -> Singer:
    """A random person near a body preset: anything from a breathy child to a pressed, rough baritone."""
    f, c = {"male": (rng.uniform(0, 0.4), rng.uniform(0, 0.15)),
            "female": (rng.uniform(0.6, 1), rng.uniform(0, 0.35)),
            "child": (rng.uniform(0, 1), rng.uniform(0.55, 1))}[preset]
    source = {
        "pressure": float(rng.uniform(7, 12)),
        "tension": float(rng.uniform(0.3, 0.85)),
        "breathiness": float(rng.uniform(0.03, 0.5) ** 1.3),
        "roughness": float(rng.uniform(0, 0.35) ** 1.5),
        "fry": float(rng.uniform(0, 0.25) * (1 - c) * (rng.random() < 0.4)),
        "brightness": float(rng.uniform(0.1, 0.6)),
        "drift": float(rng.uniform(3, 14)),
        "vibratoRate": float(rng.uniform(4.5, 6.8)),
    }
    return Singer(float(f), float(c), source, vibrato=float(rng.uniform(8, 45)))


@dataclass
class Part:
    notes: list[Note] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)


@dataclass
class Piece:
    seed: int
    duration: float
    bpm: float
    mode: str  # "ionian" ... or "19-EDO"
    edo: int  # 12, or the microtonal division
    scale: list[int]  # steps of the EDO above the root
    body: str  # lead's register (nearest body preset)
    tonic: float  # MIDI of the lead's tonic
    parts: dict[str, Part]
    turns: list[tuple[float, str, str]]  # (t, voice, "call" | "response")
    chords: list[tuple[float, float, list[float]]]  # (start, end, choir pitches low→high)
    lexicon: list[str] = field(default_factory=list)  # the invented language's words
    singers: dict[str, list[Singer]] = field(default_factory=dict)
    cast: dict[str, str] = field(default_factory=dict)  # creature role → Chimera creature
    theme: list[tuple[int, float]] = field(default_factory=list)  # (degree, beats): returns transformed
    theme_uses: int = 0  # human part → its singer(s)
    waves: int = 1  # main swells per loop: one per ~30 s
    curve: list[float] = field(default_factory=lambda: [0.0])  # intensity over the loop (see make_curve)
    form: list[tuple[float, float, str]] = field(default_factory=list)  # (start, end, texture) episodes

    def arc(self, t: float | np.ndarray) -> float | np.ndarray:
        return arc(t, self.duration, np.asarray(self.curve))

    def describe(self) -> str:
        n = {v: len(p.notes) + len(p.calls) for v, p in self.parts.items() if v != GUEST or GUEST in self.cast}
        return (f"seed {self.seed}  {NAMES[round(self.tonic) % 12]} {self.mode}  {self.bpm:.1f} bpm  lead={self.body}  "
                f"cast={'/'.join(self.cast.values())}  form={'→'.join(x[2] for x in self.form)}  chords={len(self.chords)}  " + "  ".join(f"{v}={k}" for v, k in n.items()))


def hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def make_curve(rng: np.random.Generator, waves: int, n: int = 1024) -> np.ndarray:
    """A seeded intensity curve over one loop: a few random periodic harmonics (whole cycles → it loops),
    normalised to 0..1 and bent by a random contrast. Peaks, troughs and plateaus land anywhere."""
    u = np.arange(n) / n
    y = np.zeros(n)
    for k in range(1, 2 * waves + 3):
        amp = (1.0 if k == waves else float(rng.uniform(0, 0.8))) / k**0.6
        y += amp * np.cos(2 * np.pi * k * u + rng.uniform(0, 2 * np.pi))
    y = (y - y.min()) / (np.ptp(y) + 1e-9)
    return y ** float(rng.uniform(0.6, 1.7))


def arc(t: float | np.ndarray, duration: float, curve: np.ndarray) -> float | np.ndarray:
    """Intensity 0..1 at time t, read (periodically) from the piece's curve."""
    u = np.mod(np.asarray(t, float) / duration, 1.0) * len(curve)
    out = np.interp(u, np.arange(len(curve) + 1), np.append(curve, curve[0]))
    return float(out) if out.ndim == 0 else out


def compose(seed: int, duration: float = 30.0, scale_kind: str = "random") -> Piece:
    if scale_kind not in SCALES:
        raise ValueError(f"unknown scale {scale_kind!r} (available: {', '.join(SCALES)})")
    rng = np.random.default_rng(seed)
    kind = str(rng.choice(SCALES[1:])) if scale_kind == "random" else scale_kind
    # tempo: an integer number of beats fills the loop exactly
    beats = max(4, round(duration * float(rng.uniform(52, 80)) / 60))
    bpm = 60.0 * beats / duration
    beat = 60.0 / bpm
    if kind == "microtonal":
        edo = int(rng.choice(EDOS))
        size = int(rng.integers(5, 9))  # 5-8 degrees picked from the EDO, always containing the root
        scale = sorted({0, *rng.choice(np.arange(1, edo), size - 1, replace=False).tolist()})
        mode = f"{edo}-EDO"
    else:
        edo = 12
        mode = {"major": "ionian", "minor": "aeolian"}.get(kind) or str(rng.choice(list(MODES)))
        scale = MODES[mode]
    step = 12.0 / edo
    body = str(rng.choice(BODIES))
    root = LEAD_ROOT[body] + (float(rng.uniform(-2, 2)) if edo != 12 else int(rng.integers(-2, 3)))
    cast = {role: str(rng.choice([c for c, _ in opts], p=[w for _, w in opts])) for role, opts in CAST.items()}
    if rng.random() < 0.5:
        cast[GUEST] = "elephant"
    singers = {LEAD: [singer(rng, body)], **{name: [singer(rng, preset) for _ in range(SECTION)]
                                            for name, preset in CHOIR.items()}}

    def degree(d: int) -> float:
        """Scale degree (any integer, wraps octaves) → semitones above the root."""
        o, i = divmod(d, len(scale))
        return 12.0 * o + scale[i] * step

    def placed(role: str, d: int) -> float:
        rg = RANGE[(role, cast[role])]
        p = root + key + degree(d % len(scale) if role == BASS else d)
        return p if rg is None else _fold(p, *rg)

    register = {LEAD: lambda d: root + key + degree(d), **{r: (lambda d, r=r: placed(r, d)) for r in (BIRD, SEAL, BASS)}}

    def cparams(role: str, d: int, lvl: float) -> dict[str, float]:
        """Per-note creature parameters, by what the cast creature can do, following intensity."""
        c = cast[role]
        if c == "songbird":  # the syrinx's second voice sings the third above
            return {"interval": degree(d + 2) - degree(d), "voices": 0.5, "drive": 0.2 + 0.5 * lvl}
        if c == "seal":
            return {"pulse": 0.15 + 0.7 * lvl, "pulseRate": 10.0 + 30.0 * lvl}
        return {"chaos": 0.02 + 0.5 * lvl**2}  # alligator: the roar follows intensity
    # the piece's language: a few sounds, a small lexicon of 1-3 syllable words that recur
    onsets = [str(o) for o in rng.choice(ONSETS, int(rng.integers(6, 11)), replace=False)]
    nuclei = [str(v) for v in rng.choice(NUCLEI, int(rng.integers(4, 7)), replace=False)]
    p_coda, p_bare = float(rng.uniform(0.1, 0.35)), float(rng.uniform(0.05, 0.2))

    def syllable() -> str:
        on = "" if rng.random() < p_bare else str(rng.choice(onsets))
        return on + str(rng.choice(nuclei)) + (str(rng.choice(CODAS)) if rng.random() < p_coda else "")

    lexicon = [[syllable() for _ in range(int(rng.choice([1, 2, 2, 3, 3])))] for _ in range(int(rng.integers(8, 15)))]

    def sentence(n: int) -> list[str]:
        out: list[str] = []
        while len(out) < n:
            out += lexicon[int(rng.integers(0, len(lexicon)))]
        return out[:n]

    def echo(sy: list[str], n: int) -> list[str]:
        """The answer re-uses the call's words, a vowel shifted here and there."""
        out = [s if rng.random() < 0.7 else s.replace(next((c for c in s if c in NUCLEI), "a"),
                                                       str(rng.choice(nuclei)), 1) for s in sy]
        return (out + sentence(n))[:n]

    parts = {v: Part() for v in (*VOICES, GUEST)}
    turns: list[tuple[float, str, str]] = []
    chords: list[tuple[float, float, list[float]]] = []
    waves = max(1, round(duration / 30))
    curve = make_curve(rng, waves)
    a = lambda t: float(arc(t, duration, curve))  # noqa: E731
    key = 0.0  # the current episode's transposition (semitones)

    # chords: triads in 12-TET; in an EDO, the degree stack giving this scale the most distinct chords
    def _distinct(shape: tuple[int, ...]) -> int:
        return len({frozenset(round(degree(d + k) % 12.0, 6) for k in shape) for d in range(len(scale))})

    shape = (0, 2, 4) if edo == 12 else max(((0, 2, 4), (0, 2, 5), (0, 3, 5), (0, 1, 4)), key=_distinct)

    def chord_pitch_classes(d: int) -> list[float]:
        return [((degree(d + k) + key) % 12.0) for k in shape]

    def diminished(d: int) -> bool:
        return edo == 12 and round((degree(d + 4) - degree(d)) % 12) == 6

    def next_root(d: int) -> int:
        moves, w = zip(*ROOT_MOTION.items())
        for _ in range(16):
            n = d + int(rng.choice(moves, p=np.array(w) / sum(w)))
            if not diminished(n):
                return n
        return 0

    voicing: list[float] | None = None

    def voice_lead(pcs: list[float]) -> list[float]:
        """Assign chord tones to low/mid/high choir voices: least total movement, each in its range."""
        nonlocal voicing
        names = list(CHOIR)
        best, best_cost = None, np.inf
        for perm in itertools.permutations(pcs):
            pitches = []
            for name, pc, i in zip(names, perm, range(3)):
                lo, hi = CHOIR_RANGE[name]
                target = voicing[i] if voicing else (lo + hi) / 2
                # soft range: a voice may step up to 3 semitones outside it rather than leap
                cands = [pc + 12 * o for o in range(2, 8) if lo - 3 <= pc + 12 * o < hi + 3]
                out = lambda p: max(lo - p, p - hi + 1, 0)  # noqa: E731
                pitches.append(min(cands, key=lambda p: abs(p - target) + 2 * out(p)))
            cost = sum(abs(p - q) for p, q in zip(pitches, voicing)) if voicing else 0.0
            if cost < best_cost:
                best, best_cost = pitches, cost
        voicing = best
        return best

    def harmony(start: float, end: float, d: int, ep: dict) -> None:
        """One chord on degree d over [start, end): the episode's choir parts (chanting or humming) + bass."""
        if end - start < 0.75 * beat:
            return
        pitches = voice_lead(chord_pitch_classes(d))
        chords.append((start, end, pitches))
        lvl = a(start)
        if ep["choir_mode"] == "words":  # homophony: everyone on the same syllables
            words = sentence(max(1, int(round((end - start) / (ep["syl_beats"] * beat)))))
        else:  # hum on one soft syllable, vowel brightening with intensity
            words = [ep["hum"] + ("u" if lvl < 0.3 else "o" if lvl < 0.7 else "a")]
        seg = (end - start) / len(words)
        for name, p in zip(CHOIR, pitches):
            if name in ep["choir"]:
                for k, w in enumerate(words):
                    parts[name].notes.append(Note(start + k * seg, seg - 0.05, p, amp=0.5 + 0.45 * lvl, syl=w))
        if ep["bass"]:
            bd = 0 if ep["pedal"] else d
            parts[BASS].notes.append(Note(start, end - start - 0.03, register[BASS](bd), amp=0.7 + 0.25 * lvl,
                                          params=cparams(BASS, bd, lvl)))

    def motif(voice: str, room: float) -> list[tuple[int, float]]:
        """(degree, beats) phrase moving by small steps: the lead declaims, creatures call. `room`: beats free."""
        d, out = int(rng.integers(0, len(scale))), []
        lead = voice == LEAD
        hi = 10 if lead and room >= 10 else 7
        for _ in range(int(rng.integers(3, max(4, min(hi, int(room) + 1))))):
            out.append((d, float(rng.choice([0.5, 0.5, 0.5, 1.0, 1.0, 1.5] if lead else [0.5, 0.5, 1.0, 1.0, 1.5, 2.0]))))
            d += int(rng.choice([-2, -1, -1, 1, 1, 2, 3]))
        return out

    def answer(m: list[tuple[int, float]]) -> list[tuple[int, float]]:
        """Response: transposed, and sometimes inverted or reversed."""
        shift = int(rng.integers(-3, 4))
        first = m[0][0]
        r = rng.random()
        if r < 0.33:
            m = [(2 * first - d, b) for d, b in m]  # inversion
        elif r < 0.66:
            m = m[::-1]  # retrograde
        return [(d + shift, b) for d, b in m]

    # the theme: one motif per piece that keeps coming back, never quite the same
    theme = [(d, b) for d, b in motif(LEAD, 9)][: int(rng.integers(4, 7))]
    theme_uses = 0

    def variation(room: float) -> list[tuple[int, float]]:
        """The theme, transformed: as is, transposed, inverted, reversed, slower, faster, or a fragment."""
        m = list(theme)
        kind = str(rng.choice(["same", "shift", "invert", "retro", "slow", "fast", "fragment"])) if theme_uses else "same"
        first = m[0][0]
        if kind == "invert":
            m = [(2 * first - d, b) for d, b in m]
        elif kind == "retro":
            m = m[::-1]
        elif kind == "slow":
            m = [(d, b * 2) for d, b in m]
        elif kind == "fast":
            m = [(d, max(0.5, b / 2)) for d, b in m]
        elif kind == "fragment":
            k = int(rng.integers(2, 4))
            m = m[:k] if rng.random() < 0.5 else m[-k:]
        shift = int(rng.integers(-3, 4)) if kind != "same" else 0
        m = [(d + shift, b) for d, b in m]
        while len(m) > 2 and sum(b for _, b in m) > room:  # fit what's left of the episode
            m = m[:-1]
        return m

    def play(voice: str, t: float, m: list[tuple[int, float]], amp: float, words: list[str]) -> float:
        p = parts[voice]
        for (d, b), w in zip(m, words):
            dur = b * beat
            lvl = a(t)
            if voice == LEAD:
                p.notes.append(Note(t, dur * 0.95, register[LEAD](d), amp=amp, syl=w))
            else:
                glide = float(rng.choice([0, 0, step, -step, -2 * step, 3 * step]))
                legato = 0.9 if cast[voice] in ("seal", "elephant") else 0.6
                params = cparams(voice, d, lvl)
                p.notes.append(Note(t, dur * legato, register[voice](d), glide=glide, amp=amp, params=params))
            t += dur
        return t

    # ── the form: a seeded series of episodes, each with its own texture, cast, harmonic rhythm and key ──
    def plan_form() -> list[tuple[int, int]]:
        if beats < 16:
            return [(0, beats)]
        n = int(rng.integers(2, min(4 + 2 * waves, beats // 5) + 1))
        for _ in range(50):  # no single episode takes over the loop
            cuts = sorted(rng.choice(np.arange(4, beats - 3), n - 1, replace=False).tolist())
            bounds = [0, *cuts, beats]
            if max(np.diff(bounds)) <= max(0.45 * beats, beats / n + 4):
                break
        out = [(bounds[i], bounds[i + 1]) for i in range(n) if bounds[i + 1] - bounds[i] >= 3]
        return out or [(0, beats)]

    TEXTURE = {  # weight as a function of intensity
        "tutti": lambda v: 1.5 * v**2, "dialogue": lambda v: 1.6, "canon": lambda v: 1.4 * v + 0.2,
        "chorale": lambda v: 1.1, "solo": lambda v: 1.2 * (1 - v) + 0.2, "creatures": lambda v: 0.8,
        "breath": lambda v: 1.5 * (1 - v) ** 2,
    }
    sections = plan_form()
    levels = [a((s0 + s1) / 2 * beat) for s0, s1 in sections]
    textures: list[str | None] = [None] * len(sections)
    textures[int(np.argmax(levels))] = "tutti"  # the climax gathers everyone (and everyone is heard)
    for i, v in enumerate(levels):
        if textures[i]:
            continue
        near = {textures[j] for j in (i - 1, i + 1) if 0 <= j < len(textures)}
        names = list(TEXTURE)
        w = np.array([TEXTURE[x](v) * (x not in near) for x in names])  # neighbours always differ
        textures[i] = str(rng.choice(names, p=w / w.sum()))
    form: list[tuple[float, float, str]] = []

    for idx, ((b0, b1), texture) in enumerate(zip(sections, textures)):
        s0, s1 = b0 * beat, b1 * beat
        lvl = a((s0 + s1) / 2)
        form.append((s0, s1, texture))
        # key: home at the loop point, elsewhere sometimes a move
        if 0 < idx < len(sections) - 1 and rng.random() < 0.35:
            key = float(rng.choice([5, 7, -5, -7, 3, -3, 2])) if edo == 12 else \
                (degree(int(rng.integers(1, len(scale)))) + 6) % 12 - 6
        else:
            key = 0.0
        parts_in = list(CHOIR)
        rng.shuffle(parts_in)
        ep = {
            "choir": {"tutti": parts_in, "chorale": parts_in,
                      "breath": parts_in[: int(rng.integers(0, 2))]}.get(texture,
                      parts_in[: int(rng.integers(1, 4)) if texture in ("dialogue", "canon") else int(rng.integers(0, 3))]),
            "choir_mode": "words" if texture in ("chorale", "tutti") or (texture == "dialogue" and rng.random() < 0.4)
                          else "hum",
            "syl_beats": float(rng.choice([0.5, 1.0, 1.0, 2.0] if texture != "chorale" else [0.5, 1.0])),
            "hum": str(rng.choice(["m", "n", "l", "", "y"])),
            "bass": texture not in ("breath", "solo") or rng.random() < 0.4,
            "pedal": texture in ("breath", "solo", "creatures") and rng.random() < 0.6 or rng.random() < 0.15,
        }
        # harmony fills the episode at its own harmonic rhythm
        rhythm = float(rng.choice([1, 2, 2, 3, 4, 4, 6, 8]))
        t, d = s0, 0 if rng.random() < 0.5 else next_root(0)
        roots = [dd for dd, _ in theme] if texture in ("chorale", "breath") and rng.random() < 0.6 else None
        if roots:  # the theme slowed down to a chord progression
            theme_uses += 1
        ci = 0
        while s1 - t >= 0.75 * beat:
            span = min(s1 - t, rhythm * beat * float(rng.choice([1, 1, 1, 0.5, 2])))
            if s1 - (t + span) < 0.75 * beat:
                span = s1 - t
            harmony(t, t + span, d, ep)
            t += span
            ci += 1
            d = next_root(d) if not roots or diminished(roots[ci % len(roots)]) else roots[ci % len(roots)]
        # who sings over it
        # the lead is the protagonist: it opens most episodes and is in nearly all of them
        others_ = [str(x) for x in rng.permutation([BIRD, SEAL])]
        pool = {"tutti": [LEAD, *others_], "dialogue": [LEAD, *others_[: int(rng.integers(1, 3))]],
                "canon": [LEAD, others_[0]], "solo": [LEAD],
                "creatures": others_ + ([LEAD] if rng.random() < 0.5 else []),
                "chorale": [LEAD] if rng.random() < 0.85 else [],  # a descant over the chant
                "breath": [LEAD] if rng.random() < 0.4 else []}[texture]
        if len(pool) > 1 and rng.random() < 0.3:
            pool = pool[1:] + pool[:1]  # sometimes someone else opens
        t = s0 + float(rng.choice([0, 0.5, 1, 2])) * beat
        if texture == "breath" and rng.random() < 0.8:  # a single sound in the open
            who = str(rng.choice([BIRD, SEAL]))
            cid = str(rng.choice(CALLS[cast[who]]))
            parts[who].calls.append(Call(t + (s1 - t) * float(rng.uniform(0.1, 0.5)), cid,
                                         hz(register[who](int(rng.integers(0, len(scale))))), amp=0.4 + 0.3 * lvl))
        k = 0
        while pool and s1 - t >= 2 * beat:
            lvl = a(t)
            caller = str(pool[k % len(pool)] if k < len(pool) or rng.random() < 0.6 else rng.choice(pool))
            others = [x for x in pool if x != caller] or [caller]
            responder = str(rng.choice(others))
            room = (s1 - t) / beat / (2 if len(pool) > 1 else 1)  # leave room for the answer
            if rng.random() < (0.8 if texture == "canon" else 0.6):
                m = variation(room)
                theme_uses += 1
            else:
                m = motif(caller, room)
            said = sentence(len(m))
            turns.append((t, caller, "call"))
            call_end = play(caller, t, m, amp=0.7 + 0.3 * lvl, words=said)
            if texture == "canon":  # imitation: same line, entering 1-2 beats later
                rt, resp = t + float(rng.choice([1, 1.5, 2])) * beat, [(dd + int(rng.choice([0, 2, 4, -3])), b) for dd, b in m]
            else:
                # stretto: the more intense, the earlier (and more often) the response overlaps the call
                overlap = (1 + int(2 * lvl)) * beat if rng.random() < 0.15 + 0.7 * lvl else 0.0
                rt, resp = max(t + beat, call_end - overlap), answer(m)
            end = call_end
            if texture in ("tutti", "canon") or rng.random() < {"solo": 0.5, "creatures": 0.8}.get(texture, 0.9):
                turns.append((rt, responder, "response"))
                end = play(responder, rt, resp, amp=0.6 + 0.35 * lvl, words=echo(said, len(resp)))
            # punctuation: a creature's own call, more likely when intense
            if GUEST in cast and texture in ("tutti", "creatures", "breath", "dialogue") and rng.random() < 0.25:
                cid = str(rng.choice(CALLS["elephant"]))
                parts[GUEST].calls.append(Call(t + float(rng.uniform(0, 2)) * beat, cid,
                                               14.0 if cid == "rumble" else hz(root + key + degree(int(rng.integers(0, 7)))),
                                               amp=0.5 + 0.4 * lvl))
            if texture != "solo" and rng.random() < 0.2 + 0.5 * lvl:
                who = str(rng.choice([BIRD, SEAL]))
                cid = str(rng.choice(CALLS[cast[who]]))
                parts[who].calls.append(Call(end + 0.25 * beat, cid, hz(register[who](int(rng.integers(0, len(scale))))),
                                             amp=0.5 + 0.4 * lvl))
                end += 1.0 * beat * (1 - lvl)
            # rests: shorter when intense, sometimes a long silence anyway
            gap = float(rng.choice([0.5, 1.0, 1.0, 2.0, 4.0])) * beat * (1.6 - 1.3 * lvl)
            t = rt + (end - rt) * (1 - 0.7 * lvl) + gap
            k += 1
    key = 0.0
    t0_, t1_, _ = next(f for f in form if f[2] == "tutti")
    for v in SINGERS:
        if not parts[v].notes and t1_ - t0_ > 2 * beat:
            at = t0_ + float(rng.uniform(0, max(0.0, t1_ - t0_ - 3 * beat)))
            m = motif(v, 3)
            turns.append((at, v, "call"))
            play(v, at, m, amp=0.7, words=sentence(len(m)))
    # a guest who was invited shows up at least twice
    while GUEST in cast and len(parts[GUEST].calls) < 2:
        g0, g1, _ = form[int(rng.integers(0, len(form)))]
        cid = str(rng.choice(CALLS["elephant"]))
        parts[GUEST].calls.append(Call(float(rng.uniform(g0, max(g0, g1 - 1.0))), cid,
                                       14.0 if cid == "rumble" else hz(root + degree(int(rng.integers(0, 7)))),
                                       amp=0.6 + 0.3 * a(g0)))
    # the lead stays present: fill its longest silences until it sings at least a note every ~3 s
    for _ in range(12):
        lead = sorted(parts[LEAD].notes, key=lambda n: n.t)
        if len(lead) >= duration / 2.5:  # (a margin: overlapping notes get trimmed later)
            break
        edges = [0.0, *[x for n in lead for x in (n.t, n.t + n.dur)], duration - 2 * beat]
        gaps = [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2) if edges[i + 1] - edges[i] > 3 * beat]
        if not gaps:
            break
        g0, g1 = max(gaps, key=lambda g: g[1] - g[0])
        at = g0 + beat
        m = motif(LEAD, (g1 - at) / beat - 1)
        turns.append((at, LEAD, "call"))
        play(LEAD, at, m, amp=0.7 + 0.3 * a(at), words=sentence(len(m)))
    _consonant(parts, chords, beat, step)
    for role in (BIRD, SEAL, BASS):  # back into each creature's range (octaves keep the chord tone)
        if RANGE[(role, cast[role])]:
            for n in parts[role].notes:
                n.pitch = _fold(n.pitch, *RANGE[(role, cast[role])])
    for p in parts.values():
        # material may cross the loop point (it wraps onto the start) but never start after it
        p.notes = [n for n in p.notes if n.t < duration - 0.1]
        p.calls = [c for c in p.calls if c.t < duration - 0.1]
        _monophonic(p)
    turns = [x for x in turns if x[0] < duration - 0.1]
    chords = [c for c in chords if c[0] < duration - 0.1]
    return Piece(seed=seed, duration=duration, bpm=bpm, scale=scale, body=body,
                 parts=parts, turns=turns, chords=chords, waves=waves, curve=curve.tolist(), form=form, cast=cast, theme=theme, theme_uses=theme_uses, tonic=float(root), mode=mode, edo=edo, singers=singers,
                 lexicon=["".join(w) for w in lexicon])


def _consonant(parts: dict[str, Part], chords: list, beat: float, step: float = 1.0) -> None:
    """Melody notes of a beat or longer move (by up to 2 scale steps) to the nearest tone of the chord under
    them; short ones pass."""
    for v in SINGERS:
        for n in parts[v].notes:
            if n.dur < 0.9 * beat:
                continue
            ch = next((c for c in chords if c[0] <= n.t < c[1]), None)
            if ch is None:
                continue
            pcs = [p % 12 for p in ch[2]]
            off = lambda q: min(min(abs(q % 12 - p), 12 - abs(q % 12 - p)) for p in pcs) > 1e-6  # noqa: E731
            n.pitch = min((n.pitch + k * step for k in range(-2, 3)), key=lambda q: (off(q), abs(q - n.pitch)))


def _fold(midi: float, lo: float, hi: float) -> float:
    """Move a pitch by octaves into [lo, hi)."""
    while midi < lo:
        midi += 12
    while midi >= hi:
        midi -= 12
    return midi


def _monophonic(p: Part) -> None:
    """One voice sings one thing at a time: trim overlaps (notes and calls share the instrument)."""
    p.notes.sort(key=lambda n: n.t)
    for a, b in zip(p.notes, p.notes[1:]):
        a.dur = max(0.05, min(a.dur, b.t - a.t - 0.02))
    p.calls = [c for c in p.calls if not any(n.t <= c.t < n.t + n.dur for n in p.notes)]
