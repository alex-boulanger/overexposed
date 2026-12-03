"""Polyphonic notes: basic-pitch's model (Spotify, Apache-2.0, 230 kB ONNX) run on onnxruntime alone, and our own
decoding (its note extraction idea: follow each onset while its pitch stays lit, then what is left over)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import argrelmax

URL = "https://github.com/spotify/basic-pitch/raw/v0.4.0/basic_pitch/saved_models/icassp_2022/nmp.onnx"
FS, HOP, WINDOW = 22050, 256, 43844  # the model's audio rate, frame hop and input length (samples)
EDGE = 15  # frames dropped at each side of a window (the model sees too little context there)
FPS = FS / HOP
LOW, HIGH = 36, 88  # MIDI: what voices sing
ONSET, FRAME = 0.5, 0.3  # activations that start / hold a note
SHORTEST = 0.12  # s
HOLD = 8  # frames a note may flicker under FRAME before it ends


@dataclass
class Note:
    t0: float
    t1: float
    midi: float  # measured (a third of a semitone or finer), not rounded
    amp: float  # 0..1

    @property
    def dur(self) -> float:
        return self.t1 - self.t0


@dataclass
class Score:
    notes: list[Note]
    contour: np.ndarray  # (frames, 264) pitch salience, 3 bins per semitone from MIDI 21
    duration: float
    note: np.ndarray | None = None  # (frames, 88) note activation

    def polyphony(self) -> float:
        """Share of the sounding time with two notes or more."""
        n = self.count()
        return float((n >= 2).sum() / max(1, (n >= 1).sum()))

    def count(self, rate: int = 50) -> np.ndarray:
        """Notes sounding at once, over time."""
        n = np.zeros(int(self.duration * rate) + 1, int)
        for x in self.notes:
            n[int(x.t0 * rate):int(x.t1 * rate)] += 1
        return n

    def bend(self, x: Note, rate: int) -> np.ndarray:
        """The pitch (MIDI) inside a note, at `rate`: the salience peak within a semitone of it."""
        t = np.arange(int(x.t0 * rate), max(int(x.t0 * rate) + 1, int(x.t1 * rate))) / rate
        fr = np.clip((t * FPS).astype(int), 0, len(self.contour) - 1)
        c = int(round((x.midi - 21) * 3)) + 1
        bins = np.arange(max(0, c - 3), min(264, c + 4))
        w = self.contour[fr][:, bins] ** 2 + 1e-9
        return (w * ((bins - 1) / 3 + 21)).sum(1) / w.sum(1)


@lru_cache(maxsize=1)
def _model():
    import onnxruntime as ort

    from hyperopsia.device import fetch

    return ort.InferenceSession(fetch(URL, "basic_pitch_nmp.onnx"), providers=["CPUExecutionProvider"])


def activations(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mono audio at FS → (note, onset) (frames, 88) and contour (frames, 264)."""
    n = int(np.ceil(len(x) / HOP)) + 1
    out = [np.zeros((n, 88)), np.zeros((n, 88)), np.zeros((n, 264))]
    pad = EDGE * HOP
    padded = np.concatenate([np.zeros(pad, np.float32), x.astype(np.float32), np.zeros(WINDOW, np.float32)])
    step = (WINDOW // HOP - 2 * EDGE) * HOP  # whole frames: every frame lands exactly on the global grid
    for start in range(0, len(x) + pad, step):
        res = _model().run(["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"],
                           {"serving_default_input_2:0": padded[start:start + WINDOW][None, :, None]})
        a = start // HOP  # global index of the window's first kept frame (the padding is EDGE frames)
        for o, r in zip(out, res):
            part = r[0, EDGE:-EDGE][: max(0, n - a)]
            o[a:a + len(part)] = part
    return out[0], out[1], out[2]


def decode(note: np.ndarray, onset: np.ndarray, contour: np.ndarray) -> list[Note]:
    left = note.copy()
    left[:, : LOW - 21] = left[:, HIGH - 21 + 1:] = 0
    rise = np.zeros_like(note)  # an attack the onset head missed: the note lights up fast
    rise[2:] = np.maximum(note[2:] - note[:-2], 0)
    on = np.maximum(onset, rise * (onset.max() / max(rise.max(), 1e-9)))
    peaks = np.zeros_like(on, bool)
    peaks[argrelmax(on, axis=0)] = True
    spans: list[tuple[int, int, int]] = []

    def follow(i: int, p: int, step: int) -> int:
        k, j = 0, i
        while 0 <= j + step < len(left) and k < HOLD:
            j += step
            k = k + 1 if left[j, p] < FRAME else 0
        return j - step * k

    def take(a: int, b: int, p: int) -> None:
        if (b - a) / FPS >= SHORTEST:
            spans.append((a, b, p))
        left[a:b + 1, max(0, p - 1):p + 2] = 0

    for i, p in sorted(zip(*np.where(peaks & (on >= ONSET))), key=lambda ip: -ip[0]):  # backwards: a repeat cuts it
        if left[i:i + 3, p].max(initial=0) >= FRAME:
            take(i, follow(i, p, 1), p)
    while left.max() >= FRAME + 0.1:
        i, p = np.unravel_index(np.argmax(left), left.shape)
        a, b = follow(i, p, -1), follow(i, p, 1)
        take(a, max(b, a), p)
        left[i, p] = 0
    out = []
    for a, b, p in spans:
        c = (p * 3) + 1
        w = contour[a:b, max(0, c - 2):c + 3].sum(0) ** 2 + 1e-9
        out.append(Note(float(a / FPS), float(b / FPS), 21 + p + float((w * (np.arange(len(w)) - min(2, c))).sum() / w.sum()) / 3,
                        float(note[a:b, p].mean())))
    return sorted(out, key=lambda x: (x.t0, x.midi))


def drop_ghosts(notes: list[Note]) -> list[Note]:
    """Overtones read as notes: an octave, a twelfth or two octaves above a clearly stronger note, inside it."""
    keep = []
    for x in notes:
        ghost = any(abs(x.midi - y.midi - k) < 0.6 and x.amp < 0.75 * y.amp
                    and min(x.t1, y.t1) - max(x.t0, y.t0) > 0.7 * x.dur for y in notes for k in (12, 19, 24))
        if not ghost:
            keep.append(x)
    return keep


def transcribe(wav22k: Path) -> Score:
    x, fs = sf.read(wav22k, dtype="float32")
    assert fs == FS and x.ndim == 1, (fs, x.shape)
    note, onset, contour = activations(x)
    return Score(drop_ghosts(decode(note, onset, contour)), contour, len(x) / FS, note)


FAINT = 0.1  # activation a filled pitch still needs
LOUD = 25  # dB under the loud level: below, the recording is taken as silent
DIP = 2.0  # dB: a dip this deep starts a new syllable
FILL_MIN = 0.1  # s


def path(note: np.ndarray) -> np.ndarray:
    """The strongest continuous pitch, frame by frame (index into the 88 notes): Viterbi over the activations."""
    lo, hi = LOW - 21, HIGH - 21 + 1
    sal = np.log(note[:, lo:hi] + 0.02)
    k = np.arange(hi - lo)
    move = -0.35 * np.minimum(np.abs(k[:, None] - k[None]), 12)
    best, back = sal[0].copy(), np.zeros(sal.shape, int)
    for i in range(1, len(sal)):
        step = best[None] + move
        back[i] = step.argmax(1)
        best = step[k, back[i]] + sal[i]
    out = np.zeros(len(sal), int)
    out[-1] = best.argmax()
    for i in range(len(sal) - 1, 0, -1):
        out[i - 1] = back[i, out[i]]
    return out + lo


def fill(score: Score, level: np.ndarray, rate: int) -> Score:
    """Lo-fi or gliding voices leave holes: where the recording is loud and no note was found, follow its
    strongest pitch and cut it into syllables at the loudness dips. The notes already found don't change."""
    if score.note is None or not score.notes:
        return score
    n = len(score.note)
    t = np.arange(n) / FPS
    lv = np.interp(t, np.arange(len(level)) / rate, level)
    lv = np.convolve(np.pad(lv, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    covered = np.zeros(n, bool)
    for x in score.notes:
        covered[int(x.t0 * FPS):int(x.t1 * FPS) + 1] = True
    p = path(score.note)
    sal = score.note[np.arange(n), p]
    hole = ~covered & (lv > np.percentile(lv, 95) - LOUD) & (sal >= FAINT)
    least = max(2, int(FILL_MIN * FPS))
    added = []
    i = 0
    while i < n:
        if not hole[i]:
            i += 1
            continue
        j = i
        while j < n and hole[j]:
            j += 1
        cuts, start, peak, low = [i], i, lv[i], i
        for k in range(i + 1, j):
            peak = max(peak, lv[k])
            if lv[k] < lv[low] or lv[low] > peak - DIP:
                low = k
            dip = lv[low] < peak - DIP and lv[k] > lv[low] + DIP
            far = abs(int(p[k]) - int(np.median(p[start:k]))) > 1 and (p[k:k + 3] == p[k]).all()
            cut = low if dip else k
            if (dip or far) and cut - start >= least and j - cut >= least:
                cuts.append(cut)
                start, peak, low = cut, lv[k], k
        for a, b in zip(cuts, cuts[1:] + [j]):
            if b - a >= least:
                m = 21 + float(np.median(p[a:b]))
                added.append(Note(float(a / FPS), float(b / FPS), m, float(max(0.3, sal[a:b].mean()))))
        i = j
    return replace(score, notes=sorted(score.notes + added, key=lambda x: (x.t0, x.midi)))
