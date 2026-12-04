"""teleopsia CLI: the video as a cloud of splats in grey, seen from a camera that isn't quite where it was filmed."""

from __future__ import annotations

import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Annotated, Optional

import cv2
import numpy as np
import typer
from rich.console import Console
from rich.progress import track

from autophagia.mark import COLOURS, bgr
from hyperopsia.glitch import Signals
from paraphasia.cli import _global_glitch, _preset, _targets, _values
from shared.media import MediaError, VideoWriter, extract_audio, probe, read_frames, require_ffmpeg
from shared.reframe import Format, Reframer, ReframeMode, output_size
from teleopsia import blocks
from teleopsia.camera import Camera, motion
from teleopsia import splat
from teleopsia.cloud import Cloud
from teleopsia import look
from teleopsia.depth import NEAR, Depth
from teleopsia.look import Look
from teleopsia.things import Things

FPS = 24
DEPTH_EVERY = 2  # frames between two depth estimates (the colours are new every frame)
STEP = 2  # px between two points (at 1080)
LUMA = np.array([0.114, 0.587, 0.299], np.float32)
REMEMBER = 2  # frames between two ghosts kept
PAST = 2 ** 0.5  # the colour starts half a stop past white (between, it is white)
CUT = 35.0
PRESET_DIR = Path(__file__).parent / "presets"
DEFAULTS = {"angle": 10.0, "trail": 2.0, "exposure": 0.5, "key": 0.8, "colour": None, "glitch_overlay": 0.15,
            "data": True, "lag": 0, "words": False, "wild": False}

app = typer.Typer(add_completion=False, help="The video as a cloud of splats in grey, seen from a camera that isn't quite where it was filmed.")
console = Console()


@app.command()
def run(
    name: Annotated[str, typer.Argument(help="Video or folder in input/ (or a path). A folder: every video in it.")],
    seed: Annotated[Optional[int], typer.Option("--seed", help="Seed: the camera's drift, the blocks (a folder: N, N+1, …).")] = None,
    preset: Annotated[Optional[str], typer.Option("--preset", help="A preset (name in src/teleopsia/presets, or a YAML path); your options win.")] = None,
    angle: Annotated[Optional[float], typer.Option("--angle", min=0, max=45, help="How far the camera turns when much moves (degrees, 10).")] = None,
    trail: Annotated[Optional[float], typer.Option("--trail", min=0, help="Seconds the splats of the past stay, fading (0 = none; 2).")] = None,
    exposure: Annotated[Optional[float], typer.Option("--exposure", min=0, help="Stops of light a thing still for the whole trail gains (0.5).")] = None,
    key: Annotated[Optional[float], typer.Option("--key", min=0, max=0.9, help="Share of the scene, the farthest, keyed out into the grey; the things the model outlines stay (0 = none; 0.8).")] = None,
    lag: Annotated[Optional[int], typer.Option("--lag", min=0, max=48, help="Frames the shape lags behind the colours: new picture on old geometry (0).")] = None,
    data: Annotated[Optional[bool], typer.Option("--data/--no-data", help="Ghosts of what has gone as blocks coloured by distance, filled with signs (on).")] = None,
    wild: Annotated[Optional[bool], typer.Option("--wild/--no-wild", help="The seed draws the look from every range, every mode as likely (off: moderate).")] = None,
    words: Annotated[Optional[bool], typer.Option("--words/--no-words", help="A few things the machine is sure of, written at their place in the cloud (off).")] = None,
    colour: Annotated[Optional[str], typer.Option("--colour", help=f"Half a stop past white, this colour: {', '.join(COLOURS)} or RRGGBB (default: none, it stays white).")] = None,
    glitch_overlay: Annotated[Optional[float], typer.Option("--glitch-overlay", min=0, max=1, help="Light global glitch over the finished picture (datamosh, bytes), 0 = none (0.15).")] = None,
    seconds: Annotated[Optional[float], typer.Option("--seconds", help="Only the first N seconds.", min=0.5)] = None,
    format: Annotated[Format, typer.Option("--format", help="reel (9:16) or post (4:5).")] = Format.reel,
    ratio: Annotated[Optional[str], typer.Option("--ratio", help="Any W:H, e.g. 1:1, 16:9 (overrides --format).")] = None,
) -> None:
    """Each frame becomes soft splats at their distance, floating in grey (the farthest keyed out); the camera turns
    the way things move, and what the lens never saw opens. The splats of the last seconds stay and add up: what
    stays still overexposes, what moves leaves a trail."""
    given = {"angle": angle, "trail": trail, "exposure": exposure, "key": key, "colour": colour,
             "glitch_overlay": glitch_overlay, "data": data, "lag": lag, "words": words, "wild": wild}
    try:
        require_ffmpeg()
        spec = _preset(preset, PRESET_DIR, DEFAULTS) if preset else {}
        sources, out_dir = _targets(name)
        size = output_size(format, ratio=ratio)
        if colour:
            bgr(colour)
    except (MediaError, ValueError) as err:
        console.print(f"[bold red]ERROR[/] {err}")
        raise typer.Exit(1)
    failed = 0
    for i, src in enumerate(sources):
        s = seed + i if seed is not None else int(np.random.default_rng().integers(1_000_000))
        if len(sources) > 1:
            console.rule(f"{i + 1}/{len(sources)}  {src.name}")
        try:
            v = _values(spec, s, given, DEFAULTS)
            if preset:
                console.print(f"preset [bold]{preset}[/]  " + "  ".join(f"{k} {v[k]}" for k in spec))
            lk = look.draw(np.random.default_rng([s, 2]), wild=bool(v.pop("wild")))  # its own stream
            free = lambda k: given[k] is None and k not in spec  # noqa: E731  (what you set wins)
            if free("data"):
                v["data"] = lk.ghosts in ("blocks", "both")
            if free("trail") and lk.ghosts == "none":
                v["trail"] = 0.0
            if free("colour"):
                v["colour"] = lk.past
            _render(src, s, out_dir, size, seconds, look=lk, fog=lk.ghosts in ("fog", "both"), **v)
        except (MediaError, ValueError) as err:
            console.print(f"[bold red]ERROR[/] {src.name}: {err}")
            failed += 1
    if failed:
        raise typer.Exit(1)


def _whole(moved: np.ndarray, things: np.ndarray) -> np.ndarray:
    """What moved (small) → grown a little, and a thing the model outlines counts whole when any of it moved."""
    h, w = moved.shape
    m = cv2.dilate(moved.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    t = cv2.resize(things, (w, h), interpolation=cv2.INTER_AREA) > 0.5
    n, label = cv2.connectedComponents(t.astype(np.uint8))
    if n > 1:
        hit = np.unique(label[m & t])
        m |= np.isin(label, hit[hit > 0])
    return m


def _expose(light: np.ndarray, hot: tuple[int, int, int] | None = None) -> tuple[np.ndarray, float]:
    """Summed light → the picture: up to white as it is, then white (blown out); with a colour, half a stop on, that
    colour. → (picture, share blown out)."""
    out = np.minimum(light, 255).astype(np.uint8)
    y = light @ LUMA
    if hot is None:
        return out, float((y >= 255).mean())
    over = y > 255 * PAST
    out[over] = hot
    return out, float(over.mean())


def _render(src: Path, seed: int, out_dir: Path, size: tuple[int, int], seconds: float | None, angle: float = 10.0,
            trail: float = 2.0, exposure: float = 0.5, key: float = 0.8, colour: str | None = None,
            glitch_overlay: float = 0.15, data: bool = True, lag: int = 0, words: bool = False,
            look: Look | None = None, fog: bool = True) -> None:
    t0 = time.perf_counter()
    look = look or Look()
    lag = int(round(lag))  # (a preset draws it as a number)
    info = probe(src)
    duration = min(info.duration, seconds or info.duration)
    n = int(duration * FPS)
    hot = bgr(colour) if colour else None
    bl = blocks.draw(np.random.default_rng([seed, 1]))  # its own stream: the camera's drift doesn't move
    console.print(f"{src.name}  seed [bold]{seed}[/]  {angle:.0f}° at most  ·  trail {trail:.1f} s, {exposure:.1f} stops"
                  + (f", lag {lag} frames" if lag else "") + (f", the farthest {key:.0%} keyed out" if key else "")
                  + (f", past white #{''.join(f'{c:02X}' for c in hot[::-1])}" if hot else ""))
    console.print(f"[dim]{look.describe()}[/]")
    if data and trail > 0:
        console.print(f"[dim]{bl.describe()}[/]")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"tele_{src.stem}_s{seed}.mp4"
    with tempfile.TemporaryDirectory(prefix="tele_") as tmp:
        work = Path(tmp)
        audio = extract_audio(src, work / "audio.wav", duration=duration) if info.has_audio else None
        cam = Camera(angle, FPS, np.random.default_rng(seed))
        step = max(1, round(STEP * min(size) / 1080))
        cloud, depth = Cloud(size, step, back=look.back, mesh=look.mesh, grey=look.grey), Depth()
        cloud.style(look.pixel, look.colour, look.hue, bl.colours, look.outline)
        keyer = splat.Key(key, look.mask, look.slice)
        seen = Things(size)
        past = blocks.Ghosts(size, bl, 1.0, 1 + (1 / NEAR - 1) * look.depth) if data and trail > 0 else None
        said = None
        if words:
            from teleopsia.words import Words

            said = Words(size, cloud.f)
        frame_r = Reframer((info.width, info.height), size, ReframeMode.crop, smoothing=0.0)
        frames = read_frames(src, width=info.width, height=info.height, fps=FPS, duration=duration)
        z, prev, last_grey = None, None, None
        shapes: deque[np.ndarray] = deque(maxlen=lag + 1)  # the shapes of the last frames: the oldest is used
        void, blown, ghosted, turned = [], [], [], []
        layers = max(1, int(trail * FPS / REMEMBER))
        # a thing still for the whole trail: each ghost adds its share, all together `exposure` stops
        gain = (2 ** exposure - 1) / max(1, sum(1 - k / layers for k in range(layers)))
        raw = work / "grid.mp4" if glitch_overlay > 0 else out
        signals = Signals()
        with VideoWriter(raw, width=size[0], height=size[1], fps=FPS, audio=None if glitch_overlay > 0 else audio,
                         **({"crf": 10} if glitch_overlay > 0 else {})) as w:
            for i, frame in enumerate(track(frames, total=n, description="scanning", console=console, transient=True)):
                img = frame_r(frame)
                g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size[0] // 4, size[1] // 4), interpolation=cv2.INTER_AREA)
                cut = last_grey is not None and float(np.abs(g.astype(np.float32) - last_grey).mean()) >= CUT
                small_moved, flow = (motion(last_grey, g, FPS) if last_grey is not None and not cut else (None, None))
                last_grey = g
                moved = (cv2.resize(_whole(small_moved, seen.mask).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
                         if small_moved is not None else np.zeros((size[1], size[0]), bool))
                if z is None or cut or i % DEPTH_EVERY == 0:
                    z = depth(img, cut)
                    seen(img, cut)
                if cut:
                    shapes.clear()
                shapes.append(1 + (z - 1) * look.depth)  # the relief, deeper or shallower
                shape = shapes[0]  # with a lag, the shape of a few frames ago under today's colours
                yaw, pitch = cam.step(small_moved, flow)
                turned.append(abs(yaw))
                keyer.update(shape, cut)
                keep, near, dist = keyer.maps(shape, seen.mask)
                kept = shape[keep >= 0.5]
                pivot = float(np.median(kept if kept.size else shape))  # the cloud turns round the middle of what is left
                pic = cloud.surface(img, shape, keep, near, yaw, pitch, pivot, dist)  # now: the video itself, sharp
                pts = cloud.points(img, shape, moved) if trail > 0 else None  # the past: soft splats
                pts = keyer(pts, seen.at(pts, cloud.f)) if pts is not None else None
                if trail > 0:
                    cloud.age(1 / FPS)
                    if fog:
                        light = pic.astype(np.float32) + 255 * cloud.ghosts(yaw, pitch, pivot, trail, gain)
                        pic, over = _expose(light, hot)
                        blown.append(over)
                    if past is not None:  # seen from where it was filmed: the blocks don't turn with the cloud
                        cloud.ghosts(0.0, 0.0, pivot, trail, gain)
                        pic = past.draw(pic, cloud.data, np.where(keep >= 0.5, shape, np.inf))  # what is there now: what is kept
                        ghosted.append(float(past.shown.mean()))
                    if i % REMEMBER == 0:
                        cloud.remember(pts, trail, layers)
                if said is not None:
                    said.see(img, shape, FPS)
                    pic = said.draw(pic, yaw, pitch, pivot)
                w.write(pic)
                void.append(float(cloud.void.mean()))
                # what the global glitch feeds on: motion, how much of the past is data, cuts
                signals.add(flow=10 * float(small_moved.mean() if small_moved is not None else 0), info=int(100 * (past.shown.mean() if past is not None else 0)), new_tracks=int(cut))
        if glitch_overlay > 0:
            _global_glitch(raw, out, work, size, audio, signals, seed, glitch_overlay)
    console.print(f"camera: {np.mean(turned):.1f}° on average, {np.max(turned):.1f}° at most  ·  void: {np.mean(void):.0%} of the picture on average"
                  + (f"  ·  blown out: {np.mean(blown):.0%} on average" if blown else "")
                  + (f"  ·  ghost blocks: {np.mean(ghosted):.0%} on average, {np.max(ghosted):.0%} at most" if ghosted else ""))
    console.print(f"[green]done[/] {out}  [dim]({time.perf_counter() - t0:.1f}s)[/]")
