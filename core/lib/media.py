"""Thin ffmpeg/ffprobe wrappers: probe, streamed decode, streamed encode, audio extract."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
from typing import Iterator

import numpy as np


class MediaError(RuntimeError):
    """User-facing error (printed without traceback)."""


def require_ffmpeg() -> None:
    for binary in ("ffmpeg", "ffprobe"):
        if not shutil.which(binary):
            raise MediaError(f"{binary} not found on PATH")


def ffmpeg_version() -> str:
    out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    return out.stdout.splitlines()[0] if out.stdout else "unknown"


def has_encoder(name: str) -> bool:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    return any(line.split()[1:2] == [name] for line in out.stdout.splitlines() if line.strip())


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int  # display width (after rotation)
    height: int  # display height (after rotation)
    fps: float
    duration: float
    has_audio: bool


def _parse_rate(rate: str | None) -> float:
    if not rate or rate == "0/0":
        return 0.0
    num, _, den = rate.partition("/")
    return float(num) / float(den or 1)


def _rotation(stream: dict) -> int:
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            return int(side["rotation"])
    return int(stream.get("tags", {}).get("rotate", 0))


def probe(path: Path) -> VideoInfo:
    if not path.exists():
        raise MediaError(f"input not found: {path}")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True,
        text=True,
    )
    if out.returncode:
        raise MediaError(f"ffprobe failed: {out.stderr.strip()}")
    data = json.loads(out.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise MediaError(f"no video stream in {path}")

    width, height = int(video["width"]), int(video["height"])
    if abs(_rotation(video)) % 180 == 90:  # ffmpeg autorotates on decode
        width, height = height, width

    fps = _parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate"))
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0.0)
    if fps <= 0 or duration <= 0:
        raise MediaError(f"could not determine fps/duration of {path}")

    return VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )


def read_frames(
    path: Path, *, width: int, height: int, fps: float, duration: float,
    input_args: list[str] | None = None, tolerant: bool = False,
) -> Iterator[np.ndarray]:
    """Stream BGR frames (H, W, 3) uint8 resampled to `fps`, truncated to `duration`.

    `tolerant`: don't fail on decode errors (for deliberately corrupted streams).
    """
    cmd = [
        "ffmpeg", "-v", "error", *(input_args or []), "-i", str(path), "-t", f"{duration:.3f}",
        "-vf", f"fps={fps},scale={width}:{height}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    # stderr → temp file: a chatty decoder (corrupt input) would otherwise fill the pipe and deadlock
    errf = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf)
    assert proc.stdout is not None
    size = width * height * 3
    eof = False
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                eof = True
                break
            frame = np.frombuffer(buf, np.uint8).reshape(height, width, 3).copy()
            if PEEK is not None:
                PEEK(frame, read=True)
            yield frame
    finally:
        if not eof:  # consumer stopped early: not a decode error
            proc.kill()
        proc.stdout.close()
        code = proc.wait()
        errf.seek(0)
        stderr = errf.read().decode(errors="replace")
        errf.close()
        if code and eof and not tolerant:
            raise MediaError(f"ffmpeg decode failed: {stderr.strip()[-500:]}")


def extract_audio(path: Path, out_wav: Path, *, duration: float) -> Path:
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(path), "-t", f"{duration:.3f}",
        "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(out_wav),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode:
        raise MediaError(f"audio extract failed: {out.stderr.strip()}")
    return out_wav


# Called with every frame read (read=True) and written by these helpers: the lab sets it to show a render
# as it builds. Read frames only count until the first frame is written (an analysis pass, before any output).
PEEK: Callable[..., None] | None = None


class VideoWriter:
    """Pipe BGR frames into ffmpeg → H.264/AAC mp4 (Instagram-friendly)."""

    def __init__(
        self,
        out: Path,
        *,
        width: int,
        height: int,
        fps: float,
        audio: Path | None = None,
        crf: int = 18,
        preset: str = "medium",
        codec_args: list[str] | None = None,
    ) -> None:
        """`codec_args` replaces the default Instagram H.264 settings (e.g. lossless intermediates)."""
        self.width, self.height = width, height
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
        ]
        if audio is not None:
            cmd += ["-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += codec_args or [
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart",
        ]
        cmd.append(str(out))
        out.parent.mkdir(parents=True, exist_ok=True)
        self.errf = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.errf)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(f"bad frame {frame.shape} {frame.dtype}, want {(self.height, self.width, 3)} uint8")
        assert self.proc.stdin is not None
        if PEEK is not None:
            PEEK(frame, read=False)
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError:
            self.close()

    def close(self) -> None:
        if self.proc.returncode is not None:
            return
        if self.proc.stdin and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
        code = self.proc.wait()
        self.errf.seek(0)
        stderr = self.errf.read().decode(errors="replace")
        self.errf.close()
        if code:
            raise MediaError(f"ffmpeg encode failed: {stderr.strip()[-500:]}")

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def ffmpeg(*args: str) -> None:
    """Run ffmpeg with -y -v error; raise on failure."""
    out = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, text=True)
    if out.returncode:
        raise MediaError(f"ffmpeg failed: {out.stderr.strip()[-500:]}")


LOUDNESS_RATE = 50  # Hz


def loudness(src: Path, work: Path, duration: float, start: float = 0.0) -> np.ndarray:
    """The source's sound level (dB at LOUDNESS_RATE), read as a control signal only: no sound is ever written.
    Empty if the file has no sound."""
    import soundfile as sf

    if not probe(src).has_audio:
        return np.zeros(0, np.float32)
    wav = work / "level.wav"
    ffmpeg("-ss", f"{start:.3f}", "-i", str(src), "-t", f"{duration:.3f}", "-vn", "-ac", "1", "-ar", "16000", str(wav))
    x, fs = sf.read(wav, dtype="float32")
    hop = fs // LOUDNESS_RATE
    n = len(x) // hop
    return 10 * np.log10((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-9)
