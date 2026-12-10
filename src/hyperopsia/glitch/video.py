"""Codec-level video corruption: generation loss, MPEG-4 Part 2 datamosh, bitstream bytes, YUV plane abuse."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from hyperopsia.ffmpeg import ffmpeg
from hyperopsia.glitch.plan import Events

VOP = b"\x00\x00\x01\xb6"  # MPEG-4 Part 2 VOP start code
I_VOP, P_VOP = 0, 1


def genloss(src: Path, work: Path, *, passes: int, size: tuple[int, int]) -> Path:
    """Chained lossy re-encodes. A ~3% down/up resample each pass stops the codec converging."""
    w, h = size
    cur = src
    for i in range(passes):
        nxt = work / f"genloss_{i:02d}.mkv"
        codec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "38"] if i % 2 else ["-c:v", "mpeg4", "-q:v", "16"]
        ffmpeg("-i", str(cur), "-vf", f"scale=trunc(iw*0.97/2)*2:-2:flags=bilinear,scale={w}:{h}:flags=bicubic",
               *codec, "-an", str(nxt))
        cur = nxt
    return cur


def blend_by(clean: Path, lossy: Path, weight: np.ndarray, out: Path, *, fps: float, size: tuple[int, int]) -> Path:
    """Per frame: clean·(1-w) + lossy·w (lossless). Lets a whole-video effect follow a per-frame curve."""
    from hyperopsia.ffmpeg import VideoWriter, read_frames

    w, h = size
    dur = len(weight) / fps + 1
    a = read_frames(clean, width=w, height=h, fps=fps, duration=dur)
    b = read_frames(lossy, width=w, height=h, fps=fps, duration=dur)
    with VideoWriter(out, width=w, height=h, fps=fps, codec_args=["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]) as wr:
        last_a = last_b = np.zeros((h, w, 3), np.uint8)
        for k in weight:
            last_a, last_b = next(a, last_a), next(b, last_b)
            wr.write(last_a if k <= 0 else last_b if k >= 1 else cv2.addWeighted(last_a, 1 - k, last_b, k, 0))
    a.close()
    b.close()
    return out


def m4v_args(fps: float, keyframes: list[int]) -> list[str]:
    """Raw MPEG-4 Part 2: no B-frames, no automatic keyframes, I-frames exactly at `keyframes`."""
    # aim a quarter frame early so rounding never pushes the I-frame to k+1
    times = ",".join(f"{max(0.0, (k - 0.25) / fps):.5f}" for k in keyframes) or "0"
    return ["-c:v", "mpeg4", "-q:v", "2", "-bf", "0", "-g", "100000", "-sc_threshold", "1000000000",
            "-force_key_frames", times, "-an", "-f", "m4v"]


def encode_m4v(src: Path, out: Path, *, fps: float, keyframes: list[int]) -> Path:
    ffmpeg("-i", str(src), *m4v_args(fps, keyframes), str(out))
    return out


def split_vops(data: bytes) -> tuple[bytes, list[bytes]]:
    """→ (stream header, one chunk per frame)."""
    starts = []
    i = data.find(VOP)
    while i != -1:
        starts.append(i)
        i = data.find(VOP, i + 4)
    if not starts:
        return data, []
    bounds = starts + [len(data)]
    return data[: starts[0]], [data[a:b] for a, b in zip(bounds, bounds[1:])]


def vop_type(vop: bytes) -> int:
    return (vop[4] >> 6) & 0b11


def datamosh(vops: list[bytes], events: Events) -> tuple[list[bytes], dict]:
    """Remove chosen I-frames (repeat the previous frame in their slot), repeat P-frames for blooms."""
    out = list(vops)
    dropped = []
    for k in events.drops:
        if 0 < k < len(out) and vop_type(out[k]) == I_VOP:
            out[k] = out[k - 1]
            dropped.append(k)
    bloomed = []
    for k, length in events.blooms:
        if 0 < k < len(out) and vop_type(out[k]) == P_VOP:
            for j in range(k + 1, min(len(out), k + 1 + length)):
                out[j] = out[k]
            bloomed.append((k, length))
    return out, {"dropped": dropped, "bloomed": bloomed}


def corrupt_bytes(vops: list[bytes], load: np.ndarray, intensity: float | np.ndarray,
                  rng: np.random.Generator) -> tuple[list[bytes], int]:
    """Overwrite random payload bytes; rate grows with the frame's information load. Frame 0 is spared."""
    out = list(vops)
    total = 0
    for i in range(1, len(out)):
        v = bytearray(out[i])
        payload = len(v) - 8  # keep start code + VOP header
        if payload <= 0:
            continue
        k = float(intensity[min(i, len(intensity) - 1)]) if isinstance(intensity, np.ndarray) else intensity
        rate = 4e-5 * k * (0.2 + float(load[min(i, len(load) - 1)]))
        n = rng.poisson(rate * payload)
        for pos in rng.integers(8, len(v), size=n):
            v[pos] = int(rng.integers(2, 256))  # never 0x00/0x01: no fake start codes
        total += n
        out[i] = bytes(v)
    return out, total


def write_m4v(path: Path, header: bytes, vops: list[bytes]) -> Path:
    path.write_bytes(header + b"".join(vops))
    return path


def mosh_bitstream(
    src: Path, work: Path, name: str, events: Events, *, steps: list[str], fps: float,
    intensity: float | np.ndarray, rng: np.random.Generator, encoded: bool = False,
) -> tuple[Path, list[str] | None, dict]:
    """Apply a prepared event plan to a clean MPEG-4 stream."""
    has_mosh, has_bytes = "datamosh" in steps, "bytes" in steps
    if not (has_mosh or has_bytes):
        return src, None, {}
    keyframes = events.keyframes if has_mosh else []
    clean = src if encoded else encode_m4v(src, work / f"{name}_clean.m4v", fps=fps, keyframes=keyframes)
    header, vops = split_vops(clean.read_bytes())
    if not vops:
        raise ValueError("Datamosh could not encode any video frames.")
    report: dict = {"vops": {"count": len(vops), "i_frames": sum(vop_type(v) == I_VOP for v in vops)}}
    if has_mosh:
        vops, report["datamosh"] = datamosh(vops, events)
    if has_bytes:
        vops, report["bytes_corrupted"] = corrupt_bytes(vops, events.load, intensity, rng)
    output = write_m4v(work / f"{name}_glitched.m4v", header, vops)
    return output, ["-f", "m4v", "-r", str(fps)], report


def chroma_abuse(frame: np.ndarray, amount: float) -> np.ndarray:
    """Reinterpret the I420 buffer with misaligned chroma planes. `amount` 0..1."""
    if amount <= 0:
        return frame
    h, w = frame.shape[:2]
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).ravel()
    ys, cs = w * h, (w // 2) * (h // 2)
    shift = int(amount * w * 6)  # bytes: wraps across rows → diagonal drift
    u, v = yuv[ys : ys + cs], yuv[ys + cs : ys + 2 * cs]
    yuv[ys : ys + cs] = np.roll(u, shift)
    yuv[ys + cs : ys + 2 * cs] = np.roll(v, -shift // 2)
    if amount > 0.85:  # plane swap at saturation
        yuv[ys : ys + cs], yuv[ys + cs : ys + 2 * cs] = yuv[ys + cs : ys + 2 * cs].copy(), yuv[ys : ys + cs].copy()
    return cv2.cvtColor(yuv.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)


def chroma_offset(frame: np.ndarray, x: float, y: float, border: str, swap: bool) -> np.ndarray:
    """Shift both chroma planes by fractions of the frame dimensions, keeping luma in place."""
    if not (x or y or swap):
        return frame
    h, w = frame.shape[:2]
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).ravel()
    width, height = w // 2, h // 2
    chroma = yuv[w * h:].reshape(2, height, width)
    if x or y:
        transform = np.float32([[1, 0, x * width], [0, 1, y * height]])
        border_mode = cv2.BORDER_WRAP if border == "wrap" else cv2.BORDER_REPLICATE
        for plane in chroma:
            plane[:] = cv2.warpAffine(plane, transform, (width, height), borderMode=border_mode)
    if swap:
        chroma[:] = chroma[::-1].copy()
    return cv2.cvtColor(yuv.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)
