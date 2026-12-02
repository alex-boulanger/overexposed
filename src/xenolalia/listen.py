"""What the real voice did: phones with their times (allosaurus, language-independent IPA), pitch and
loudness (Praat, via parselmouth)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

RATE = 100  # Hz of the pitch / level tracks
# how readily the recogniser outputs a phone. At its default (1.0) it heard ~9 phones/s of a real voice and
# Chimera held one vowel across whole syllables (it sounded inhaled, reversed); 1.5 → ~14/s, like speech;
# from 2.0 it invents glottal stops in the silences
EMIT = 1.5


@dataclass
class Performance:
    phones: list[tuple[float, str]]  # (onset s, raw IPA)
    f0: np.ndarray  # Hz at RATE, 0 = unvoiced
    level: np.ndarray  # dB at RATE
    duration: float

    @property
    def median_f0(self) -> float:
        v = self.f0[self.f0 > 0]
        return float(np.median(v)) if len(v) else 120.0


@lru_cache(maxsize=1)
def _recognizer():
    from allosaurus.app import read_recognizer

    return read_recognizer()  # first call downloads the universal model (then offline)


def phones(wav16k: Path) -> list[tuple[float, str]]:
    out = _recognizer().recognize(str(wav16k), timestamp=True, emit=EMIT)
    res = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3:
            res.append((float(parts[0]), parts[2]))
    return res


def prosody(wav: Path, duration: float, ceiling: float = 600) -> tuple[np.ndarray, np.ndarray]:
    import parselmouth

    snd = parselmouth.Sound(str(wav))
    n = int(round(duration * RATE))
    t = np.arange(n) / RATE
    pitch = snd.to_pitch(time_step=1 / RATE, pitch_floor=60, pitch_ceiling=ceiling)
    f0 = np.interp(t, pitch.xs(), pitch.selected_array["frequency"], left=0, right=0)
    voiced = np.interp(t, pitch.xs(), (pitch.selected_array["frequency"] > 0).astype(float), left=0, right=0)
    f0 = np.where(voiced > 0.5, f0, 0.0)
    inten = snd.to_intensity(minimum_pitch=75, time_step=1 / RATE)
    level = np.interp(t, inten.xs(), inten.values[0], left=0, right=0)
    return f0, level


def listen(wav16k: Path, duration: float) -> Performance:
    f0, level = prosody(wav16k, duration)
    return Performance(phones(wav16k), f0, level, duration)
