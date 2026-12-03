"""End-to-end run: ingest → reframe → (anchor, feedback) → analyze (echo) → render → glitch → encode, × generations."""

from __future__ import annotations

import json
import platform
import secrets
import tempfile
import time
import traceback
from contextlib import ExitStack
from functools import cache as memo
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from hyperopsia import __version__, analyze, cache, feedback, glitch
from hyperopsia.analyze import FrameCtx, Obs
from hyperopsia.config import MAX_DURATION, Config, resolve
from hyperopsia.ffmpeg import (
    HyperopsiaError,
    VideoInfo,
    VideoWriter,
    extract_audio,
    probe,
    read_frames,
    require_ffmpeg,
)
from hyperopsia.reframe import Reframer, output_size
from hyperopsia.render.hud import Minimap, Renderer, composite
from hyperopsia.render.layout import draw_layout, fixed, keep

DRAFT_FPS = 12.0
ANALYSIS_SEED = 0
DRAFT_SCALE = 0.5


@dataclass(frozen=True)
class Plan:
    duration: float
    fps: float
    out_size: tuple[int, int]
    analysis_size: tuple[int, int]
    n_frames: int


def plan(info: VideoInfo, cfg: Config) -> Plan:
    duration = info.duration
    if duration > MAX_DURATION + 0.05:
        if not cfg.trim:
            raise HyperopsiaError(
                f"input is {duration:.1f}s, max is {MAX_DURATION:.0f}s (use --trim to cut it)"
            )
        duration = MAX_DURATION
    fps = cfg.fps or min(info.fps, 30.0)
    if cfg.draft:
        fps = min(fps, DRAFT_FPS)
    ow, oh = output_size(cfg.format, DRAFT_SCALE if cfg.draft else 1.0, cfg.ratio)
    k = min(1.0, cfg.analysis_size / max(ow, oh))
    return Plan(duration=duration, fps=fps, out_size=(ow, oh),
                analysis_size=(round(ow * k), round(oh * k)), n_frames=round(duration * fps))


def _focus(objs: list[Obs]) -> tuple[float, float] | None:
    """Center of the biggest person, else of the biggest object."""
    if not objs:
        return None
    area = lambda o: (o.box[2] - o.box[0]) * (o.box[3] - o.box[1])  # noqa: E731
    people = [o for o in objs if o.label == "person"]
    b = max(people or objs, key=area).box
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def run(input_path: Path, output_path: Path, cfg: Config, console: Console | None = None) -> Path:
    """Generation 0 processes the input; each next one processes the previous glitched output."""
    console = console or Console()
    require_ffmpeg()
    if cfg.seed is None:
        cfg = cfg.model_copy(update={"seed": secrets.randbelow(1_000_000)})
    cfg, drawn = resolve(cfg)
    console.print(f"[dim]seed[/] {cfg.seed}" + "".join(f"  {k} {v}" for k, v in drawn.items()))

    @memo
    def analyzers() -> list[analyze.Analyzer]:  # loaded on first need (a cache hit needs none)
        with console.status("loading models"):
            built = analyze.build(cfg.modules)
        console.print(f"[dim]modules[/] {' '.join(a.name for a in built) or '-'}")
        return built

    if cfg.generations == 1:
        return _run(input_path, output_path, cfg, console, analyzers)
    with ExitStack() as stack:
        if cfg.keep_intermediates:
            gdir = Path("runs") / (time.strftime("%Y%m%d-%H%M%S") + "-generations")
            gdir.mkdir(parents=True, exist_ok=True)
        else:
            gdir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="hyperopsia-gen-")))
        anchor = gdir / "anchor.mkv"  # generation 0's reframed clean source
        cur = input_path
        for g in range(cfg.generations):
            console.print(f"[bold]generation {g + 1}/{cfg.generations}[/]")
            out = output_path if g == cfg.generations - 1 else gdir / f"gen{g + 1}.mp4"
            last = g == cfg.generations - 1  # another tool's HUD goes on once, over the final pass only
            _run(cur, out, cfg.model_copy(update={"seed": cfg.seed + g, "overlay": cfg.overlay if last else None}),
                 console, analyzers,
                 generation=g, anchor=anchor)
            cur = out
    return output_path


def _run(input_path: Path, output_path: Path, cfg: Config, console: Console,
         analyzers: Callable[[], list[analyze.Analyzer]], generation: int = 0, anchor: Path | None = None) -> Path:
    info = probe(input_path)
    p = plan(info, cfg)
    console.print(
        f"[dim]in[/] {info.width}x{info.height} {info.fps:.2f}fps {info.duration:.2f}s"
        f"{' +audio' if info.has_audio else ''}  "
        f"[dim]→ out[/] {p.out_size[0]}x{p.out_size[1]} {p.fps:.2f}fps {p.duration:.2f}s"
    )

    render_seed, glitch_seed = np.random.SeedSequence(cfg.seed).spawn(2)
    # its own stream: drawing a layout doesn't change an existing seed's glitch
    layout = fixed(cfg.palette) if cfg.layout == "fixed" else draw_layout(
        np.random.default_rng(np.random.SeedSequence([cfg.seed, 1])), cfg.palette)
    if cfg.reserve is not None:  # another HUD shares the frame (xenolalia): two panels of ours, no more
        layout = keep(layout, 2, np.random.default_rng(np.random.SeedSequence([cfg.seed, 3])))
    console.print(f"[dim]layout[/] {layout.describe()}")
    renderer = Renderer(p.out_size, rng=np.random.default_rng(render_seed), layout=layout,
                        reserve=cfg.reserve)
    rng = np.random.default_rng(ANALYSIS_SEED)  # fixed: the analysis is a measurement, the seed varies the look
    fb = min(cfg.feedback, 1 - cfg.anchor)  # the source share never drops under the anchor

    # analysis cache: only when the analyzers see the plain source (no echo / feedback / later generation)
    replay, recorder = None, None
    if cfg.cache and generation == 0 and fb == 0 and cfg.echo == 0:
        k = cache.key(input_path, {
            "plan": asdict(p), "reframe": cfg.reframe, "modules": cfg.modules, "density": cfg.density,
            "hallucination": cfg.hallucination,
        })
        if cache.path(k).exists():
            replay = cache.read(k)
            console.print(f"[dim]analysis[/] cached ({k})")
        else:
            recorder = cache.Writer(k)
    mods = [] if replay else analyzers()

    with ExitStack() as stack:
        if cfg.keep_intermediates:
            work = Path("runs") / (time.strftime("%Y%m%d-%H%M%S") + (f"-g{generation + 1}" if cfg.generations > 1 else ""))
            work.mkdir(parents=True, exist_ok=True)
        else:
            work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="hyperopsia-")))
        stack.callback(lambda: recorder is not None and recorder.abort())  # incomplete run: never published
        obs_log = stack.enter_context((work / "observations.jsonl").open("w")) if cfg.keep_intermediates else None

        audio = extract_audio(input_path, work / "audio.wav", duration=p.duration) if info.has_audio else None
        reframer = Reframer((info.width, info.height), p.out_size, mode=cfg.reframe)
        frames = read_frames(input_path, width=info.width, height=info.height, fps=p.fps, duration=p.duration)
        w, h = p.out_size
        # anchor: generation 0 records its reframed source, later generations mix it back in
        anchor_in = anchor_out = None
        if anchor is not None and generation == 0:
            anchor_out = stack.enter_context(VideoWriter(anchor, width=w, height=h, fps=p.fps, codec_args=glitch.HUD_LOSSLESS))
        elif anchor is not None:
            anchor_in = read_frames(anchor, width=w, height=h, fps=p.fps, duration=p.duration + 1)
        prev: np.ndarray | None = None  # previous flat composite (image + HUD)
        thumb_w = 320
        thumb_size = (thumb_w, max(1, round(thumb_w * info.height / info.width)))

        progress = stack.enter_context(
            Progress(
                TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeRemainingColumn(),
                console=console, transient=True,
            )
        )
        task = progress.add_task("analyze+render", total=p.n_frames)
        results: dict[str, list[Obs]] = {}
        totals: dict[str, float] = {a.name: 0.0 for a in mods}
        focus: tuple[float, float] | None = None
        written = 0
        signals = glitch.Signals()
        seen_tracks: set[int] = set()
        render_path, hud_path = work / "render.mp4", work / "hud.mkv"

        # base: near-lossless, glitched afterwards. hud: lossless [premultiplied color | alpha], laid on top.
        with (
            VideoWriter(render_path, width=w, height=h, fps=p.fps, crf=10, preset="veryfast") as writer,
            VideoWriter(hud_path, width=2 * w, height=h, fps=p.fps, codec_args=glitch.HUD_LOSSLESS) as hud_writer,
        ):
            for idx, src in enumerate(frames):
                out = reframer(src, focus=focus)
                if anchor_out is not None:
                    anchor_out.write(out)
                elif anchor_in is not None and (a_frame := next(anchor_in, None)) is not None:
                    out = feedback.mix(out, a_frame, cfg.anchor)
                if prev is not None:
                    out = feedback.mix(out, feedback.transform(prev, cfg.feedback_mode, results.get("flow")), fb)
                seen = feedback.mix(out, prev, cfg.echo) if prev is not None else out
                small = cv2.resize(seen, p.analysis_size, interpolation=cv2.INTER_AREA)
                ctx = FrameCtx(
                    idx=idx, t=idx / p.fps, fps=p.fps, n_frames=p.n_frames, out_size=p.out_size,
                    scale=p.out_size[0] / p.analysis_size[0], density=cfg.density,
                    hallucination=cfg.hallucination, rng=rng, results=results,
                    generation=generation, generations=cfg.generations,
                )
                timings: dict[str, float] = {}
                errors: dict[str, str] = {}
                if replay is not None:
                    cached, timings, errors = next(replay)
                    results.clear()
                    results.update(cached)
                    for name, ms in timings.items():
                        totals[name] = totals.get(name, 0.0) + ms
                for a in mods:
                    if idx % a.stride:
                        continue
                    t0 = time.perf_counter()
                    try:
                        results[a.name] = a(small, ctx)
                    except Exception as err:  # NFR-5: a broken module becomes part of the image
                        results[a.name] = []
                        errors[a.name] = f"{type(err).__name__}: {err}"
                        if idx == 0 or cfg.keep_intermediates:
                            console.print(f"[red]{a.name}[/] {traceback.format_exc(limit=2)}")
                    timings[a.name] = (time.perf_counter() - t0) * 1000
                    totals[a.name] += timings[a.name]
                if recorder is not None:
                    recorder.write((dict(results), timings, errors))

                minimap = Minimap(cv2.resize(src, thumb_size, interpolation=cv2.INTER_AREA),
                                  (info.width, info.height), reframer.last_crop)
                color, alpha = renderer.hud(results, ctx, timings, errors, minimap)
                base = renderer.base(out, results, ctx)
                writer.write(base)
                if fb > 0 or cfg.echo > 0:
                    prev = composite(base, color, alpha)
                hud_writer.write(np.hstack([color, cv2.merge([alpha] * 3)]))

                tracks = {o.track_id for o in results.get("yolo", []) if o.track_id is not None}
                flow = results.get("flow")
                signals.add(
                    flow=flow[0].data["mean_px"] if flow else 0.0,
                    info=sum(len(o.points) if o.points is not None else 1 for v in results.values() for o in v),
                    new_tracks=len(tracks - seen_tracks),
                )
                seen_tracks |= tracks

                f = _focus(results.get("yolo", []))
                focus = reframer.out_to_src(*f) if f else None
                if obs_log:
                    obs_log.write(json.dumps({"frame": idx, "t": ctx.t, "errors": errors,
                                              "obs": {k: [o.to_json() for o in v] for k, v in results.items()}}) + "\n")
                written += 1
                progress.advance(task)

        if recorder is not None:
            recorder.commit()
            recorder = None
        if anchor_out is not None:
            anchor_out.close()
        if anchor_in is not None:
            anchor_in.close()
        if written == 0:
            raise HyperopsiaError("decoded 0 frames")

        progress.update(task, description="glitch", total=None)
        report = glitch.apply(
            render_path, hud_path, output_path, work, steps=cfg.glitch_step, top_glitch=cfg.glitch_overlay, audio_glitch=cfg.glitch_audio, signals=signals, audio=audio,
            fps=p.fps, size=p.out_size, intensity=cfg.glitch_intensity, crf=cfg.crf,
            rng=np.random.default_rng(glitch_seed),
            # its own stream: an existing seed glitches the same without it
            chaos_rng=np.random.default_rng(np.random.SeedSequence([cfg.seed, 2])) if cfg.glitch_chaos else None,
            overlay=Path(cfg.overlay) if cfg.overlay else None,
            status=lambda msg: progress.update(task, description=f"glitch: {msg}"),
        )
        _write_metadata(work / "metadata.json", input_path, output_path, info, p, cfg, written, report)

    per_frame = "  ".join(f"{k} {v / written:.1f}" for k, v in totals.items())
    console.print(f"[dim]ms/frame[/] {per_frame}")
    def mosh(r: dict) -> str:
        d = r.get("datamosh", {})
        return f"drops={len(d.get('dropped', []))} blooms={len(d.get('bloomed', []))} bytes={r.get('bytes_corrupted', 0)}"

    console.print(
        f"[dim]glitch[/] {','.join(cfg.glitch_step) or 'none'} @ {cfg.glitch_intensity:.2f}{' chaos' if cfg.glitch_chaos else ''}  "
        f"keyframes={len(report['events']['keyframes'])}  base: {mosh(report.get('base', {}))}"
        + (f"  overlay@{cfg.glitch_overlay:.2f}: {mosh(report['top'])}" if "top" in report else "")
    )
    console.print("[dim]seconds[/] " + "  ".join(f"{k} {v}" for k, v in report["seconds"].items()))
    if cfg.keep_intermediates:
        console.print(f"[dim]intermediates →[/] {work}")
    return output_path


def _write_metadata(path: Path, inp: Path, out: Path, info: VideoInfo, p: Plan, cfg: Config, frames: int, glitch_report: dict) -> None:
    meta = {
        "hyperopsia": __version__,
        "python": platform.python_version(),
        "input": {**asdict(info), "path": str(inp)},
        "output": {"path": str(out), "width": p.out_size[0], "height": p.out_size[1], "fps": p.fps, "frames": frames},
        "config": cfg.model_dump(mode="json"),
        "glitch": glitch_report,
    }
    path.write_text(json.dumps(meta, indent=2, default=str))
