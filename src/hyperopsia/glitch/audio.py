"""Audio glitch, synced to the video events: bitcrush/decimate by load, stutter on blooms, corrupted MP2 bitstream."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from hyperopsia.ffmpeg import ffmpeg
from hyperopsia.glitch.plan import Events


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, ch)
    return x.copy(), sr


def write_wav(path: Path, x: np.ndarray, sr: int) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(x, np.int16).tobytes())
    return path


def crush(x: np.ndarray, bits: int, hold: int) -> np.ndarray:
    """Quantize to `bits` and sample-and-hold every `hold` samples."""
    if hold > 1:
        x = np.repeat(x[::hold], hold, axis=0)[: len(x)]
    if bits < 16:
        step = 1 << (16 - bits)
        x = (x.astype(np.int32) // step * step).astype(np.int16)
    return x


def glitch_audio(src: Path, work: Path, events: Events, *, fps: float, intensity: float,
                 rng: np.random.Generator, corrupt: bool = True) -> tuple[Path, dict]:
    x, sr = read_wav(src)
    spf = sr / fps  # samples per video frame
    at = lambda f: min(len(x), int(round(f * spf)))  # noqa: E731

    # 1. per-frame bitcrush + decimation following information load
    for f, load in enumerate(events.load):
        a, b = at(f), at(f + 1)
        k = load * intensity
        x[a:b] = crush(x[a:b], bits=16 - int(round(k * 12)), hold=1 + int(k * 12))

    # 2. stutter: the bloomed video frame's audio slice repeats for the bloom length
    for f, length in events.blooms:
        a, b, end = at(f), at(f + 1), at(f + 1 + length)
        if b > a:
            x[a:end] = np.resize(x[a:b], (end - a, x.shape[1]))

    # 3. dropped keyframes: short hard crush burst
    for f in events.drops:
        a, end = at(f), at(f + fps / 4)
        x[a:end] = crush(x[a:end], bits=3, hold=24)

    out = write_wav(work / "audio_glitch.wav", x, sr)
    info = {"stutters": len(events.blooms), "crush_bursts": len(events.drops), "mp2_bytes": 0}

    # 4. codec-level: corrupt the MP2 bitstream, decode what survives
    if corrupt and intensity > 0:
        mp2 = work / "audio.mp2"
        ffmpeg("-i", str(out), "-c:a", "mp2", "-b:a", "128k", str(mp2))
        data = bytearray(mp2.read_bytes())
        n = rng.poisson(3e-4 * intensity * len(data))
        hit = 0
        for pos in rng.integers(4, len(data), size=n):
            if data[pos] != 0xFF and data[pos - 1] != 0xFF:  # leave frame syncs alone
                data[pos] = int(rng.integers(0, 0xFF))
                hit += 1
        mp2.write_bytes(bytes(data))
        out = work / "audio_final.wav"
        ffmpeg("-err_detect", "ignore_err", "-i", str(mp2), "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", str(out))
        info["mp2_bytes"] = hit
    return out, info
