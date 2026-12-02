"""Stereo mix of the choir.

Per voice: EQ (cuts + peaking bands) → gain → (section copies) → pan → reverb send. The reverb return is band-limited so the low
end stays dry and tight. Then the loop is closed (everything past the end wraps onto
the start), and the time-varying stages run on the *looped* signal (circularly), so the seam stays clean:
the bass and choir duck under the lead, gentle bus compression, a master tone (less mud, more air),
loudness to -14 LUFS (BS.1770), and a static soft clipper for the last dB.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

TARGET_LUFS = -14.0  # Instagram / YouTube Shorts
CEILING = 10 ** (-1 / 20)  # -1 dBFS


@dataclass(frozen=True)
class Channel:
    pan: float  # -1 left .. 1 right
    gain: float  # linear, after loudness matching
    send: float  # reverb send 0..1
    hp: float | None = None  # high-pass Hz
    lp: float | None = None  # low-pass Hz
    duck: float = 0.0  # dB of reduction when the lead sings
    bands: tuple[tuple[float, float, float], ...] = ()  # peaking EQ: (Hz, dB, Q)
    ensemble: int = 0  # extra singers: drifting, slightly late copies spread around the voice


def pan(x: np.ndarray, p: float) -> np.ndarray:
    """Mono → stereo; p in -1 (left) .. 1 (right), equal power."""
    a = (p + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], axis=1)


def _biquad(kind: str, f: float, db: float, q: float, fs: int) -> np.ndarray:
    """RBJ cookbook peaking / shelving filter → sos."""
    a, w = 10 ** (db / 40), 2 * np.pi * f / fs
    cw, al = np.cos(w), np.sin(w) / (2 * q)
    if kind == "peak":
        b = [1 + al * a, -2 * cw, 1 - al * a]
        d = [1 + al / a, -2 * cw, 1 - al / a]
    else:  # high shelf
        sq = 2 * np.sqrt(a) * al
        b = [a * ((a + 1) + (a - 1) * cw + sq), -2 * a * ((a - 1) + (a + 1) * cw), a * ((a + 1) + (a - 1) * cw - sq)]
        d = [(a + 1) - (a - 1) * cw + sq, 2 * ((a - 1) - (a + 1) * cw), (a + 1) - (a - 1) * cw - sq]
    return np.array([[*(np.array(b) / d[0]), 1.0, *(np.array(d[1:]) / d[0])]])


def eq(x: np.ndarray, fs: int, hp: float | None, lp: float | None,
       bands: tuple[tuple[float, float, float], ...] = ()) -> np.ndarray:
    if hp:
        x = signal.sosfilt(signal.butter(2, hp, "highpass", fs=fs, output="sos"), x, axis=0)
    if lp:
        x = signal.sosfilt(signal.butter(2, lp, "lowpass", fs=fs, output="sos"), x, axis=0)
    for f, db, q in bands:
        x = signal.sosfilt(_biquad("peak", f, db, q, fs), x, axis=0)
    return x


def ensemble(x: np.ndarray, fs: int, n: int, voices: int, rng: np.random.Generator) -> list[np.ndarray]:
    """One part sung by a section: copies with a slowly drifting delay (12-30 ms → a few cents of detune
    and loose timing). Each LFO makes whole cycles over the loop, so the seam stays clean."""
    t = np.arange(len(x), dtype=np.float64)
    loop = n / fs
    out = []
    for _ in range(voices):
        cycles = max(1, round(float(rng.uniform(0.12, 0.3)) * loop))
        lfo = np.sin(2 * np.pi * cycles * t / n + rng.uniform(0, 2 * np.pi))
        delay = (float(rng.uniform(16, 24)) + 6 * lfo) * fs / 1000
        out.append(np.interp(t - delay, t, x, left=0.0))
    return out


def automation(form: list[tuple[float, float, str]], values: list[float], duration: float, fs: int,
               length: int, glide: float = 1.5) -> np.ndarray:
    """Per-sample control curve: one value per episode, crossfading over `glide` s. Periodic in `duration`,
    so material in the tail (wrapped onto the start later) gets the start's values: the seam stays clean."""
    period = int(round(duration * fs))
    step = np.zeros(period)
    for (t0, t1, _), v in zip(form, values):
        step[int(t0 * fs): int(t1 * fs)] = v
    k = max(1, int(glide * fs))
    padded = np.concatenate([step[-k:], step, step[:k]])  # circular moving average
    c = np.cumsum(np.insert(padded, 0, 0.0))
    smooth = (c[k:] - c[:-k])[k // 2: k // 2 + period] / k
    return np.resize(smooth, length)


def match(x: np.ndarray, fs: int, c: Channel, target_lufs: float) -> float:
    """Linear gain that brings the EQ'd stem to target_lufs (gated, so rests don't count)."""
    y = eq(x.astype(np.float64), fs, c.hp, c.lp, c.bands)
    level = lufs(np.stack([y, y], axis=1), fs)
    return 1.0 if level <= -69 else float(10 ** ((target_lufs - level) / 20))  # silent stem: leave it


def impulse(fs: int, rt60: float, rng: np.random.Generator) -> np.ndarray:
    """Decorrelated stereo noise with an exponential decay, darker as it decays."""
    n = int(rt60 * fs)
    t = np.arange(n) / fs
    env = 10 ** (-3 * t / rt60)  # -60 dB at rt60
    noise = rng.standard_normal((n, 2))
    dark = signal.sosfilt(signal.butter(2, 2500, "lowpass", fs=fs, output="sos"), noise, axis=0) * 2.2
    fade = (t / rt60)[:, None]  # bright early reflections → dark tail (air absorption)
    out = (noise * (1 - fade) + dark * fade) * env[:, None]
    out[: int(0.015 * fs)] = 0  # pre-delay
    return out / np.sqrt((out**2).sum(axis=0, keepdims=True))


def convolve(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    return signal.fftconvolve(x, ir, axes=0)


def wrap(x: np.ndarray, n: int) -> np.ndarray:
    """Fold everything past the loop length back onto the start: a seamless loop."""
    out = x[:n].copy()
    for k in range(n, len(x), n):
        seg = x[k : k + n]
        out[: len(seg)] += seg
    return out


def _circular(fn, x: np.ndarray) -> np.ndarray:
    """Run a stateful filter on a loop: warm it up on one pass, keep the second."""
    return fn(np.concatenate([x, x]))[len(x):]


def _follow(x: np.ndarray, fs: int, attack: float, release: float) -> np.ndarray:
    """Amplitude envelope of a looped mono signal (peak follower, attack/release in seconds)."""
    ka, kr = 1 - np.exp(-1 / (attack * fs)), 1 - np.exp(-1 / (release * fs))

    def run(v: np.ndarray) -> np.ndarray:
        # decimate to 1 ms for speed: an envelope doesn't need audio rate
        hop = max(1, fs // 1000)
        v = np.abs(v[: len(v) // hop * hop]).reshape(-1, hop).max(axis=1)
        a, r = 1 - (1 - ka) ** hop, 1 - (1 - kr) ** hop
        out, s = np.empty_like(v), 0.0
        for i, y in enumerate(v):
            s += (a if y > s else r) * (y - s)
            out[i] = s
        return np.repeat(out, hop)

    env = _circular(run, x)
    return np.pad(env, (0, len(x) - len(env)), mode="edge")


def lufs(x: np.ndarray, fs: int) -> float:
    """Integrated loudness, ITU-R BS.1770-4 (K-weighting, 400 ms blocks, absolute + relative gates)."""
    # K-weighting: high-shelf (+4 dB above ~1.5 kHz) then RLB high-pass (~38 Hz), bilinear from the spec's analog design
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f0 / fs)
    vh = 10 ** (g / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = ([(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
             [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    f0, q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f0 / fs)
    a0 = 1 + k / q + k * k
    hp = ([1, -2, 1], [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    y = signal.lfilter(*hp, signal.lfilter(*shelf, x, axis=0), axis=0)
    block, hop = int(0.4 * fs), int(0.1 * fs)
    ms = np.array([np.mean(y[i : i + block] ** 2, axis=0).sum() for i in range(0, len(y) - block + 1, hop)])
    loud = -0.691 + 10 * np.log10(ms + 1e-12)
    ms = ms[loud > -70]
    if not len(ms):
        return -70.0
    rel = -0.691 + 10 * np.log10(ms.mean()) - 10
    ms = ms[-0.691 + 10 * np.log10(ms) > rel]
    return float(-0.691 + 10 * np.log10(ms.mean()))


def soft_clip(x: np.ndarray, ceiling: float = CEILING, knee: float = 0.8) -> np.ndarray:
    """Static (stateless → loop-safe) soft limiter: linear below knee·ceiling, tanh above."""
    t = knee * ceiling
    a = np.abs(x)
    over = a > t
    y = x.copy()
    y[over] = np.sign(x[over]) * (t + (ceiling - t) * np.tanh((a[over] - t) / (ceiling - t)))
    return y


def mixdown(stems: dict[str, np.ndarray], channels: dict[str, Channel], *, lead: str, n: int, fs: int,
            rt60: float, rng: np.random.Generator, space: np.ndarray | None = None,
            pans: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, dict]:
    """→ (stereo float32 loop of n samples, report). `space`: per-sample reverb-send multiplier (the room
    changes with the episode); `pans`: per-sample pan curves overriding a channel's fixed pan."""
    pans = pans or {}
    dry = {}
    send = 0.0
    for v, x in stems.items():
        c = channels[v]
        x = eq(x.astype(np.float64), fs, c.hp, c.lp, c.bands) * c.gain
        p = pans[v][: len(x)] if v in pans else c.pan
        s = pan(x, p)
        if c.ensemble:
            norm = 1 / np.sqrt(1 + 0.6 * c.ensemble)  # same loudness as the solo part
            s = s * norm
            for k, copy in enumerate(ensemble(x, fs, n, c.ensemble, rng)):
                spread = 0.4 * (1 if k % 2 == 0 else -1) * (1 + k // 2)
                s = s + pan(copy * 0.77 * norm, np.clip(p + spread, -1, 1))
        dry[v] = s
        send = send + s * c.send * (space[: len(s), None] if space is not None else 1.0)
    wet = wrap(eq(convolve(send, impulse(fs, rt60, rng)), fs, 250, 9000), n)  # no low end in the room
    dry = {v: wrap(s, n) for v, s in dry.items()}

    # sidechain: voices with `duck` dip under the lead (envelope 0..1 from the looped lead)
    key = _follow(dry[lead].mean(axis=1), fs, attack=0.01, release=0.25)
    key = key / (key.max() + 1e-9)
    y = wet.copy()
    for v, s in dry.items():
        d = channels[v].duck
        y += s * (10 ** (-d * key / 20))[:, None] if d else s

    # bus glue: 2:1 above 10 dB under the peak, slow and circular (a few dB at the arc's peak, not a squash)
    lvl = _follow(np.abs(y).max(axis=1), fs, attack=0.03, release=0.3)
    lvl_db = 20 * np.log10(lvl / (np.abs(y).max() + 1e-12) + 1e-9)
    gr_db = np.minimum(0.0, (-10.0 - lvl_db) * 0.5)
    y *= (10 ** (gr_db / 20))[:, None]

    # master tone: a little less mud, a little more air (circular → no seam)
    tone = np.concatenate([_biquad("peak", 320, -2.0, 0.8, fs), _biquad("shelf", 4500, 3.0, 0.7, fs)])
    y = _circular(lambda v: signal.sosfilt(tone, v, axis=0), y)

    y -= y.mean(axis=0)
    before = lufs(y, fs)
    y *= 10 ** ((TARGET_LUFS - before) / 20)
    peak_in = float(np.abs(y).max())
    y = soft_clip(y)
    report = {"lufs_in": round(before, 2), "lufs_out": round(lufs(y, fs), 2),
              "peak_before_clip_db": round(20 * np.log10(peak_in + 1e-12), 2),
              "max_gain_reduction_db": round(float(-gr_db.min()), 2)}
    return y.astype(np.float32), report


def envelope(x: np.ndarray, fs: int, fps: float, frames: int) -> np.ndarray:
    """Per-video-frame loudness 0..1 of a looped mono stem: RMS, smoothed with fast attack / slow release, wrapped."""
    hop = fs / fps
    rms = np.array([np.sqrt(np.mean(x[int(i * hop) : int((i + 1) * hop)] ** 2) + 1e-12) for i in range(frames)])
    db = 20 * np.log10(rms)
    v = np.clip((db + 60) / 60, 0, 1)  # -60..0 dBFS → 0..1
    out = np.zeros(frames)
    s = 0.0
    for _ in range(2):  # second pass starts from the loop's end state: wraps seamlessly
        for i in range(frames):
            k = 0.6 if v[i] > s else 0.12
            s += k * (v[i] - s)
            out[i] = s
    top = out.max()
    return out / top if top > 0 else out
