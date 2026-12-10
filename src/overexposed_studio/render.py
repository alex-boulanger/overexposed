"""Offline video jobs for the desktop graph."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Iterator
from contextlib import closing, nullcontext
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from autophagia import look as wake_look
from autophagia.wake import Wake
from hyperopsia import feedback
from hyperopsia.analyze.base import FrameCtx
from hyperopsia.analyze.classic import Flow, Stats
from hyperopsia.glitch import Events, HUD_LOSSLESS, Signals
from hyperopsia.glitch import video as codec
from hyperopsia.glitch.audio import glitch_audio, read_wav
from hyperopsia.glitch.plan import plan as glitch_plan
from hyperopsia.render.hud import Renderer, composite
from hyperopsia.render.layout import Layout, draw_layout
from shared.media import VideoInfo, VideoWriter, ffmpeg, probe, read_frames, require_ffmpeg

from overexposed_studio.graph import CATALOG, Job, Node, Setting

Progress = Callable[[str, float | None], None]
NodeTiming = Callable[[str | None, float | None], None]


@dataclass(frozen=True)
class Window:
    width: int
    height: int
    fps: float
    start: float
    duration: float

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def frames(self) -> int:
        return max(1, round(self.duration * self.fps))

    def read(self, path: Path, *, packed: bool = False, input_args: list[str] | None = None) -> Iterator[np.ndarray]:
        return read_frames(
            path, width=self.width * (2 if packed else 1), height=self.height,
            fps=self.fps, duration=self.duration + 1,
            input_args=input_args,
            tolerant=input_args is not None,
        )

    def writer(self, path: Path, *, packed: bool = False) -> VideoWriter:
        return VideoWriter(
            path, width=self.width * (2 if packed else 1), height=self.height,
            fps=self.fps, codec_args=HUD_LOSSLESS,
        )


def source_info(path: Path) -> VideoInfo:
    require_ffmpeg()
    if not path.is_file():
        raise ValueError(f"Relink the missing source: {path.name}")
    info = probe(path)
    if info.duration > 60.05:
        raise ValueError("Choose a clip that is 60 seconds or shorter.")
    return info


def normalize(path: Path, video: Path, audio: Path | None, window: Window) -> None:
    src = ("-ss", str(window.start), "-i", str(path))
    w, h = window.size
    filters = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase:force_divisible_by=2,"
        f"crop={w}:{h},setsar=1,tpad=stop_mode=clone:stop=-1,fps={window.fps}"
    )
    ffmpeg(
        "-abort_on", "empty_output", *src, "-map", "0:v:0", "-an", "-vf", filters,
        "-frames:v", str(window.frames), *HUD_LOSSLESS, str(video),
    )
    if audio is not None:
        ffmpeg(
            *src, "-map", "0:a:0", "-vn", "-af", "aresample=44100:async=1:first_pts=0,apad",
            "-t", str(window.frames / window.fps), "-ac", "2", "-c:a", "pcm_s16le", str(audio),
        )


def hud_layout(mode: str, palette: str, rng: np.random.Generator, overrides: dict[str, Setting]) -> Layout:
    corners = {"stats": "tl", "histogram": "br", "ticker": "bl"}
    if mode == "seeded":
        layout = draw_layout(rng)
        slots = {name: corner for name, corner in layout.slots.items() if name in corners}
        layout = replace(layout, slots=slots or {"stats": "tl"}, chrome=layout.chrome - {"centroid"})
    else:
        slots = {} if mode == "motion" else {"stats": "tl", "histogram": "br"}
        layout = Layout(slots=slots, scheme="terminal")
    slots = {
        name: layout.slots.get(name, corner)
        for name, corner in corners.items()
        if overrides.get(name, name in layout.slots)
    }
    motion_arrows = bool(overrides.get("motion_arrows", True))
    chrome = layout.chrome if slots or motion_arrows else set()
    layout = replace(layout, slots=slots, motion_arrows=motion_arrows, chrome=chrome)
    return layout if palette == "auto" else replace(layout, scheme=palette, hue=0.0)


def measure(
    source: Path, window: Window, rng: np.random.Generator, overlay: Path | None = None,
    *, layout: Layout | None = None, density: float = 1.0, opacity: float = 1.0,
) -> Signals:
    renderer = Renderer(window.size, layout=layout, rng=rng) if overlay is not None else None
    flow = Flow({})
    stats = Stats({}) if layout and ("stats" in layout.slots or "histogram" in layout.slots) else None
    signals = Signals()
    analysis_size = window.width // 3, window.height // 3
    with (
        closing(window.read(source)) as frames,
        (window.writer(overlay, packed=True) if overlay is not None else nullcontext()) as writer,
    ):
        for i in range(window.frames):
            frame = cv2.resize(next(frames), analysis_size, interpolation=cv2.INTER_AREA)
            ctx = FrameCtx(i, i / window.fps, window.fps, window.frames, window.size, 3.0, density, 0.0, rng)
            motion = flow(frame, ctx)
            signals.add(motion[0].data["mean_px"] if motion else 0.0, 1 + len(motion), 0)
            if renderer is not None and writer is not None:
                ctx.results["flow"] = motion
                if stats is not None:
                    ctx.results["stats"] = stats(frame, ctx)
                color, alpha = renderer.hud(ctx.results, ctx, {}, {})
                if opacity < 1:
                    color = cv2.convertScaleAbs(color, alpha=opacity)
                    alpha = cv2.convertScaleAbs(alpha, alpha=opacity)
                writer.write(np.hstack((color, cv2.merge((alpha, alpha, alpha)))))
    return signals


def filter_video(
    source: Path, output: Path, window: Window, apply: Callable[[np.ndarray], np.ndarray],
) -> Path:
    with closing(window.read(source)) as frames, window.writer(output) as writer:
        for _ in range(window.frames):
            writer.write(apply(next(frames)))
    return output


def frame_feedback(source: Path, output: Path, window: Window, amount: float, mode: str) -> Path:
    if amount == 0:
        return source
    previous = None

    def apply(frame: np.ndarray) -> np.ndarray:
        nonlocal previous
        if previous is not None:
            frame = feedback.mix(frame, feedback.transform(previous, mode), amount)
        previous = frame
        return frame

    return filter_video(source, output, window, apply)


def wake_trails(source: Path, output: Path, window: Window, rng: np.random.Generator, burn: float, trail: float) -> Path:
    look = wake_look.draw(rng)
    wake = Wake(window.size, window.fps, look, rng, burn, trail)
    return filter_video(source, output, window, lambda frame: wake.step(frame, wake_look.seen(frame, look)))


def mix_video(source: Path, blend: Path, output: Path, window: Window, amount: float) -> Path:
    if amount == 0:
        return source
    if amount == 1:
        return blend
    with closing(window.read(blend)) as frames:
        return filter_video(source, output, window, lambda frame: feedback.mix(frame, next(frames), amount))


def datamosh(
    source: Path, output: Path, work: Path, window: Window, events: Events,
    intensity: float, rng: np.random.Generator,
) -> Path:
    m4v, input_args, _ = codec.mosh_bitstream(
        source, work, "mosh", events, steps=["datamosh"], fps=window.fps, intensity=intensity, rng=rng,
    )
    with closing(window.read(m4v, input_args=input_args)) as frames:
        last = next(frames, None)
        if last is None:
            raise ValueError("Datamosh could not decode any video frames.")
        with window.writer(output) as writer:
            writer.write(last)
            for _ in range(1, window.frames):
                last = next(frames, last)
                writer.write(last)
    return output


def lay_over(source: Path, overlay: Path, output: Path, window: Window) -> None:
    with (
        closing(window.read(source)) as frames,
        closing(window.read(overlay, packed=True)) as layers,
        window.writer(output) as writer,
    ):
        for _ in range(window.frames):
            frame, layer = next(frames), next(layers)
            writer.write(composite(frame, layer[:, :window.width], layer[:, window.width:, 1]))


def encode(source: Path, audio: Path | None, output: Path) -> None:
    audio_args = ("-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k") if audio else ("-an",)
    ffmpeg(
        "-i", str(source), *audio_args, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    )


def preview_frame(source: Path, window: Window, *, packed: bool = False) -> np.ndarray:
    with closing(window.read(source, packed=packed)) as frames:
        frame = next(islice(frames, window.frames - 1, None), None)
    if frame is None:
        raise ValueError("The node did not produce a frame for the selected range.")
    return frame


def trace_image(values: np.ndarray, title: str, *, waveform: bool = False) -> np.ndarray:
    image = np.full((220, 540, 3), (24, 23, 21), np.uint8)
    cv2.putText(image, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (224, 224, 224), 1, cv2.LINE_AA)
    baseline = 130 if waveform else 200
    cv2.line(image, (20, baseline), (520, baseline), (86, 85, 79), 1)
    color = (117, 245, 199)
    if waveform:
        for x, value in zip(np.linspace(20, 520, len(values), dtype=int), values):
            height = round(value * 69)
            cv2.line(image, (x, baseline - height), (x, baseline + height), color, 1)
    elif len(values):
        x = np.linspace(20, 520, len(values))
        y = baseline - values * (140 / max(1.0, float(values.max())))
        points = np.column_stack((x, y)).round().astype(np.int32)
        cv2.polylines(image, [points], False, color, 2, cv2.LINE_AA)
        cv2.circle(image, tuple(points[-1]), 2, color, -1, cv2.LINE_AA)
    return image


def audio_still(audio: Path | None) -> np.ndarray:
    if audio is not None:
        samples, _ = read_wav(audio)
        if len(samples):
            peaks = np.abs(samples.astype(np.float32)).max(axis=1) / 32768
            blocks = np.array_split(peaks, min(500, len(peaks)))
            return trace_image(np.array([block.max() for block in blocks]), "Audio waveform", waveform=True)
    return trace_image(np.empty(0), "No audio", waveform=True)


def events_still(events: Events) -> np.ndarray:
    timing = np.zeros(len(events.load))
    for frame, length in events.blooms:
        timing[frame:frame + length + 1] = 1
    timing[events.drops] = 2
    return trace_image(timing, f"Drops {len(events.drops)}   Blooms {len(events.blooms)}")


def render(
    job: Job, progress: Progress = lambda _stage, _fraction: None,
    timing: NodeTiming = lambda _node, _ms: None,
) -> None:
    """Runs the plan. `timing(id, None)` marks a node as started and `timing(id, ms)` reports its wall time."""
    order, ports = job.project.plan(job.node_id)
    source = next(node for node in order if node.kind == "source")
    if source.path is None:
        raise ValueError("Choose a source clip before rendering.")
    info = source_info(source.path)
    preview = job.mode != "export"
    start = job.start if preview else 0.0
    duration = min(job.duration, info.duration - start) if preview else info.duration
    if duration <= 0:
        raise ValueError("Choose a preview start inside the source clip.")
    window = Window(
        540 if preview else 1080, 960 if preview else 1920,
        min(info.fps, 12.0 if preview else 30.0), start, duration,
    )
    values: dict[tuple[str, str], Path | Signals | Events | None] = {}

    def input_value(node: Node, port: str):
        return values.get(ports.get((node.id, port)))

    for index, node in enumerate(order):
        label = {"source": "Preparing source", "export": "Encoding MP4"}.get(node.kind, CATALOG[node.kind]["label"])
        if node.kind == "export" and job.mode == "still":
            label = "Preparing export frame"
        timing(node.id, None)
        progress(label, index / len(order))
        started = time.perf_counter()
        work = job.work / str(index)
        work.mkdir(parents=True)
        output = work / "video.mkv"
        node_seed = int.from_bytes(hashlib.blake2s(node.id.encode(), digest_size=4).digest(), "big")
        rng = np.random.default_rng([job.project.seed, node_seed])
        settings = node.settings()
        video = input_value(node, "video")
        audio = input_value(node, "audio")
        signals = input_value(node, "signals")
        events = input_value(node, "events")

        match node.kind:
            case "source":
                audio = work / "audio.wav" if info.has_audio and (node.id, "audio") in ports.values() else None
                normalize(source.path, output, audio, window)
                values[node.id, "video"], values[node.id, "audio"] = output, audio
            case "hud":
                layout = hud_layout(settings["layout"], settings["palette"], rng, node.params)
                values[node.id, "signals"] = measure(
                    video, window, rng, output, layout=layout,
                    density=settings["density"], opacity=settings["opacity"],
                )
                values[node.id, "overlay"] = output
            case "motion":
                values[node.id, "signals"] = measure(video, window, rng)
            case "glitch_events":
                intensity = settings["intensity"]
                values[node.id, "events"] = (
                    glitch_plan(signals, window.fps, intensity, rng) if intensity
                    else Events([], [], [], np.zeros(window.frames), {})
                )
            case "datamosh":
                intensity = settings["intensity"]
                if events is None and intensity:
                    events = glitch_plan(signals, window.fps, intensity, rng)
                elif events is not None and not (events.drops or events.blooms):
                    events = None
                if events is not None:
                    video = datamosh(video, output, work, window, events, intensity, rng)
                values[node.id, "video"] = video
            case "chroma":
                if settings["mode"] == "offset":
                    x, y, swap = settings["offset_x"], settings["offset_y"], settings["swap"]
                    if x or y or swap:
                        video = filter_video(
                            video, output, window, lambda frame: codec.chroma_offset(frame, x, y, settings["border"], swap)
                        )
                elif intensity := settings["intensity"]:
                    video = filter_video(video, output, window, lambda frame: codec.chroma_abuse(frame, intensity))
                values[node.id, "video"] = video
            case "genloss":
                values[node.id, "video"] = codec.genloss(video, work, passes=settings["passes"], size=window.size)
            case "feedback":
                values[node.id, "video"] = frame_feedback(video, output, window, settings["amount"], settings["mode"])
            case "wake":
                values[node.id, "video"] = wake_trails(video, output, window, rng, settings["burn"], settings["trail"])
            case "mix":
                values[node.id, "video"] = mix_video(video, input_value(node, "blend"), output, window, settings["amount"])
            case "audio_glitch":
                intensity = settings["intensity"]
                if audio is not None and intensity:
                    if events is None:
                        events = glitch_plan(signals, window.fps, intensity, rng)
                    if events.drops or events.blooms or events.load.any():
                        audio, _ = glitch_audio(audio, work, events, fps=window.fps, intensity=intensity, rng=rng, corrupt=False)
                values[node.id, "audio"] = audio
            case "composite":
                lay_over(video, input_value(node, "overlay"), output, window)
                values[node.id, "video"] = output
            case "export":
                if job.mode == "still":
                    values[node.id, "video"] = video
                else:
                    encode(video, audio, job.output)
            case _:
                raise ValueError(f"No renderer for {node.kind}.")
        timing(node.id, (time.perf_counter() - started) * 1000)

    if job.mode == "still":
        target = order[-1]
        if target.kind == "motion":
            flow = np.asarray(values[target.id, "signals"].flow)
            image = trace_image(flow, f"Motion   Peak {flow.max():.1f} px/frame")
        elif target.kind == "glitch_events":
            image = events_still(values[target.id, "events"])
        elif target.kind == "audio_glitch":
            image = audio_still(values[target.id, "audio"])
        elif target.kind == "hud":
            base = preview_frame(input_value(target, "video"), window)
            layer = preview_frame(values[target.id, "overlay"], window, packed=True)
            image = composite(base, layer[:, :window.width], layer[:, window.width:, 1])
        else:
            image = preview_frame(values[target.id, "video"], window)
        if not cv2.imwrite(str(job.output), image):
            raise ValueError("Could not write the node preview.")

    timing(None, None)
    progress("Done", 1.0)
