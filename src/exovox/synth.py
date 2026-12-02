"""Render each voice with Chimera (our crate over the Chimera engine): humans via chimera-singer (any body
blend, any voice source), creatures via chimera-creatures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from exovox.compose import Part, Piece, Singer, hz
from overexposed.chimera import CREATURES, FS, SINGER, SynthError, ensure_binaries, fit as _fit  # noqa: F401
from overexposed.chimera import resample as _resample
from overexposed.chimera import run as _run

T0 = 0.3  # lead-in before the first beat


def human(name: str, part: Part, piece: Piece, work: Path, length: int, who: Singer,
          artic_rate: float | None = None) -> tuple[np.ndarray, dict | None]:
    """→ (audio, articulators). With `artic_rate`, also the simulated tongue/jaw/lips resampled to that rate.
    The singer's source follows the arc: more breath when quiet, more pressure and tension at the peak."""
    beat = 60.0 / piece.bpm
    notes, lyrics, moves, t = [], [], [], 0.0
    src = who.source
    for n in part.notes:
        if n.t > t + 1e-6:
            notes.append([0, (n.t - t) / beat])  # rest
        notes.append([round(n.pitch, 4), n.dur / beat])
        lyrics.append(n.syl)
        lvl = float(piece.arc(n.t))
        moves.append({"t": T0 + n.t - 0.05, "source": {
            "pressure": src["pressure"] + 3.0 * (lvl - 0.4),
            "tension": min(0.95, src["tension"] + 0.15 * (lvl - 0.4)),
            "breathiness": max(0.0, src["breathiness"] * (1.4 - 0.8 * lvl)),
        }})
        t = n.t + n.dur
    if not notes:
        return np.zeros(length, np.float32), None
    score = work / f"{name}.json"
    score.write_text(json.dumps({"bpm": piece.bpm, "lyrics": " ".join(lyrics), "lang": "tr", "notes": notes, "t0": T0,
                                 "vibrato": who.vibrato, "body": {"female": who.female, "child": who.child},
                                 "source": src, "moves": moves}))
    cmd = [str(SINGER), str(score), str(work / f"{name}.wav")]
    if artic_rate:
        cmd.append(str(work / f"{name}.artic.json"))
    _run(cmd)
    x, sr = sf.read(work / f"{name}.wav", dtype="float32")
    assert sr == FS, sr
    artic = None
    if artic_rate:
        raw = json.loads((work / f"{name}.artic.json").read_text())
        frames = np.asarray(raw["frames"], float)[int(round(T0 * raw["rate"])):]  # same lead-in trim as the audio
        artic = {"keys": raw["keys"], "frames": _resample(frames, raw["rate"], artic_rate, length / FS)}
    return _fit(x[int(T0 * FS):], length), artic


PITCH_PARAM = {"elephant": "lipPitch"}  # the trumpet valve carries the melody (its "pitch" is infrasound)


def creature(voice: str, cid: str, part: Part, work: Path, length: int, params: dict[str, float],
             tele_rate: float | None = None, seed: int = 0, jitter: float = 0.0) -> tuple[np.ndarray, dict | None]:
    """→ (audio, telemetry). Telemetry: the simulation's smoothed params + output RMS at `tele_rate`."""
    events = [{"t": n.t, "note": {"dur": n.dur, "pitch": hz(n.pitch), "pitch_end": hz(n.pitch + n.glide), "amp": n.amp,
                                  "params": n.params}}
              for n in part.notes]
    events += [{"t": c.t, "call": {"id": c.id, "pitch": c.pitch, "amp": c.amp}} for c in part.calls]
    score = work / f"{voice}.json"
    score.write_text(json.dumps({"creature": cid, "pitch_param": PITCH_PARAM.get(cid, "pitch"), "fs": FS, "duration": length / FS, "params": params, "events": events,
                                 "seed": seed, "jitter": jitter}))
    cmd = [str(CREATURES), str(score), str(work / f"{voice}.wav")]
    if tele_rate:
        cmd += [str(work / f"{voice}.tele.json"), str(tele_rate)]
    _run(cmd)
    x, _ = sf.read(work / f"{voice}.wav", dtype="float32")
    tele = None
    if tele_rate:
        raw = json.loads((work / f"{voice}.tele.json").read_text())
        tele = {"keys": raw["keys"], "frames": np.asarray(raw["frames"], float)}
    return _fit(x, length), tele
