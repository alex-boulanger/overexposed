"""What a long video does over time, on a cheap copy: image change, motion, exposure, sharpness, faces (4 fps,
small frames) and audio energy, voicing, silences, onsets (16 kHz). Everything per second on one timeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from scipy import signal

from core.lib.media import ffmpeg, probe, read_frames
from core.paths import MODELS

FPS = 4  # analysis frames per second
SIZE = (320, 180)
FACE_MODEL = MODELS / "face_detection_yunet_2023mar.onnx"
SILENCE_DB = 30  # below the loud level by this much = silence
SILENCE_MIN = 0.3  # s


@dataclass
class Timeline:
    duration: float
    t: np.ndarray  # frame times (s) at FPS
    change: np.ndarray  # colour-histogram distance to the previous frame (0..1): scene cuts spike
    motion: np.ndarray  # mean abs grey difference to the previous frame (0..1)
    luma: np.ndarray  # 0..1
    sharp: np.ndarray  # Laplacian variance (log)
    faces: np.ndarray  # faces seen (every 4th frame, held)
    hist: np.ndarray  # (n, 48) colour signature per frame (for variety between extracts)
    audio_db: np.ndarray  # loudness per 10 ms
    voiced: np.ndarray  # pitch found, per 10 ms (bool)
    onset: np.ndarray  # spectral flux per 10 ms (0..1)
    has_audio: bool


def _hist(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = np.concatenate([cv2.calcHist([hsv], [c], None, [16], [0, 256 if c else 180]).ravel() for c in range(3)])
    return h / max(h.sum(), 1)


def video(path: Path, duration: float) -> dict[str, np.ndarray]:
    det = cv2.FaceDetectorYN.create(str(FACE_MODEL), "", SIZE, 0.7) if FACE_MODEL.exists() else None
    out: dict[str, list] = {k: [] for k in ("change", "motion", "luma", "sharp", "faces", "hist")}
    prev_h = prev_g = None
    faces = 0
    for i, f in enumerate(read_frames(path, width=SIZE[0], height=SIZE[1], fps=FPS, duration=duration, tolerant=True)):
        h = _hist(f)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        out["change"].append(0.0 if prev_h is None else 0.5 * float(np.abs(h - prev_h).sum()))
        out["motion"].append(0.0 if prev_g is None else float(np.abs(g - prev_g).mean()))
        out["luma"].append(float(g.mean()))
        out["sharp"].append(float(np.log1p(cv2.Laplacian(g, cv2.CV_32F).var() * 1e4)))
        if det is not None and i % 4 == 0:
            _, found = det.detect(f)
            faces = 0 if found is None else len(found)
        out["faces"].append(faces)
        out["hist"].append(h)
        prev_h, prev_g = h, g
    return {k: np.asarray(v, float) for k, v in out.items()}


def audio(path: Path, work: Path, duration: float) -> dict[str, np.ndarray]:
    import parselmouth

    wav = work / "audio16k.wav"
    ffmpeg("-i", str(path), "-t", f"{duration:.3f}", "-vn", "-ac", "1", "-ar", "16000", str(wav))
    x, fs = sf.read(wav, dtype="float32")
    hop = fs // 100
    n = len(x) // hop
    frames = x[: n * hop].reshape(n, hop)
    db = 10 * np.log10((frames**2).mean(1) + 1e-10)
    pitch = parselmouth.Sound(x.astype(np.float64), fs).to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=600)
    f0 = np.interp(np.arange(n) / 100, pitch.xs(), pitch.selected_array["frequency"], left=0, right=0)
    _, _, spec = signal.stft(x, fs, nperseg=512, noverlap=512 - hop)
    mag = np.log1p(np.abs(spec))
    flux = np.maximum(np.diff(mag, axis=1), 0).sum(0)
    flux = np.interp(np.arange(n), np.arange(len(flux)), flux)
    flux = flux / (np.percentile(flux, 99) + 1e-9)
    return {"audio_db": db, "voiced": f0 > 0, "onset": np.clip(flux, 0, 1)}


def analyze(path: Path, work: Path) -> Timeline:
    info = probe(path)
    v = video(path, info.duration)
    a = audio(path, work, info.duration) if info.has_audio else {
        "audio_db": np.full(int(info.duration * 100), -100.0), "voiced": np.zeros(int(info.duration * 100), bool),
        "onset": np.zeros(int(info.duration * 100))}
    return Timeline(info.duration, np.arange(len(v["change"])) / FPS, **v, **a, has_audio=info.has_audio)


def silences(tl: Timeline) -> list[tuple[float, float]]:
    """Quiet stretches ≥ SILENCE_MIN: [(start, end)] s."""
    if not tl.has_audio:
        return []
    quiet = tl.audio_db < np.percentile(tl.audio_db, 95) - SILENCE_DB
    out, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) / 100 >= SILENCE_MIN:
                out.append((start / 100, i / 100))
            start = None
    return out


def kind(tl: Timeline) -> str:
    """speech, music or other: voiced in bursts with pauses (speech), voiced or busy without pauses (music)."""
    if not tl.has_audio:
        return "other"
    loud = tl.audio_db > np.percentile(tl.audio_db, 95) - SILENCE_DB
    if loud.mean() < 0.2:
        return "other"
    v = tl.voiced[loud]
    bursts = np.count_nonzero(np.diff(tl.voiced.astype(int)) == 1) / tl.duration  # voiced onsets per second
    paused = sum(b - a for a, b in silences(tl)) / tl.duration
    if 0.25 < v.mean() < 0.9 and bursts > 1.2 and paused > 0.04:
        return "speech"
    return "music" if np.median(tl.onset[loud]) > 0.08 or v.mean() >= 0.9 else "other"
