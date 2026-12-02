"""Audio helpers shared by the treatments: BS.1770 loudness, a soft ceiling."""

from __future__ import annotations

import numpy as np
from scipy import signal

CEILING = 10 ** (-1 / 20)  # -1 dBFS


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
