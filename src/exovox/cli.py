"""exovox: a non-human choir. One seed → a 30 s looping vertical video."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Optional

import numpy as np
import soundfile as sf
import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from exovox import mix, render, synth
from exovox.compose import CHOIR, VOICES, compose
from overexposed.reframe import Format, output_size

OUTPUT_DIR = Path("output")
INPUT_DIR = Path("input")  # pivision's input: --to-input drops the result there for datamoshing
FPS = 30

app = typer.Typer(add_completion=False, no_args_is_help=False)
console = Console()


@app.command()
def main(
    seed: Annotated[Optional[int], typer.Option("--seed", "-s", help="Everything derives from it (default: random).")] = None,
    duration: Annotated[float, typer.Option("--duration", help="Loop length in seconds (4-120).", min=4, max=120)] = 30.0,
    scale: Annotated[str, typer.Option("--scale", help="random, major, minor, diatonic, microtonal.")] = "random",
    format: Annotated[Format, typer.Option("--format", help="post (4:5) or reel (9:16).")] = Format.post,
    ratio: Annotated[Optional[str], typer.Option("-r", "--ratio", help="Any W:H, e.g. 1:1 (overrides --format).")] = None,
    draft: Annotated[bool, typer.Option("--draft", help="Half resolution, for quick looks.")] = False,
    to_input: Annotated[bool, typer.Option("--to-input", help="Also copy the result to input/ for pivision.")] = False,
    keep: Annotated[bool, typer.Option("--keep", help="Keep stems, scores and the mix in runs/.")] = False,
    name: Annotated[Optional[str], typer.Option("--name", help="Output file stem.")] = None,
) -> None:
    """Compose, sing (Chimera), mix, render (GLSL) and encode one piece."""
    from overexposed.media import VideoWriter, require_ffmpeg

    t_start = time.perf_counter()
    try:
        size = output_size(format, 0.5 if draft else 1.0, ratio)
    except ValueError as err:
        console.print(f"[bold red]ERROR[/] {err}")
        raise typer.Exit(1)
    if seed is None:
        seed = secrets.randbelow(1_000_000)  # printed below and in the file name: any piece can be re-made
    require_ffmpeg()
    try:
        synth.ensure_binaries()
    except synth.SynthError as err:
        console.print(f"[bold red]ERROR[/] {err}")
        raise typer.Exit(1)
    rng_mix, rng_render, rng_synth = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    try:
        piece = compose(seed, duration, scale)
    except ValueError as err:
        console.print(f"[bold red]ERROR[/] {err}")
        raise typer.Exit(1)
    console.print(f"[dim]piece[/] {piece.describe()}")

    out = OUTPUT_DIR / f"{name or f'exovox_s{seed}'}.mp4"
    work_ctx = tempfile.TemporaryDirectory(prefix="exovox-")
    work = Path("runs") / f"exovox_s{seed}_{time.strftime('%Y%m%d-%H%M%S')}" if keep else Path(work_ctx.name)
    work.mkdir(parents=True, exist_ok=True)
    try:
        n = int(round(duration * synth.FS))
        tail = int(6 * synth.FS)  # notes / calls crossing the loop point, wrapped later
        frames_n = int(round(duration * FPS))
        stems: dict[str, np.ndarray] = {}
        # every voice is its own process: sing them all at once (seeded choices drawn first → deterministic)
        jobs: dict[tuple[str, int], tuple] = {}
        lags: dict[tuple[str, int], int] = {}
        for v in ("human", *CHOIR):
            for i, who in enumerate(piece.singers[v]):
                jobs[(v, i)] = (synth.human, f"{v}_{i}", piece.parts[v], piece, work, n + tail, who, FPS if v == "human" else None)
                lags[(v, i)] = int(rng_synth.uniform(0, 0.03) * synth.FS) if i else 0  # nobody enters exactly together
        creature_roles = [v for v in ("songbird", "seal", "bass", "guest") if v in piece.cast]
        for v in creature_roles:
            cid = piece.cast[v]
            params = {"seal": {"bright": float(rng_synth.uniform(0.2, 0.45))},
                      "alligator": {"mouth": float(rng_synth.uniform(0.03, 0.12)), "nostrils": 0.5},
                      "elephant": {"mode": 1.0, "trunk": float(rng_synth.uniform(0.2, 1.0))}}.get(cid, {})
            jobs[(v, 0)] = (synth.creature, v, cid, piece.parts[v], work, n + tail, params, FPS,
                            int(rng_synth.integers(1, 2**62)), 0.35)
        results = {}
        with console.status(f"singing (chimera): {len(jobs)} voices in parallel"), \
                ThreadPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 4)) as pool:
            futures = {k: pool.submit(fn, *args) for k, (fn, *args) in jobs.items()}
            for k, f in futures.items():
                results[k] = f.result()
        stems: dict[str, np.ndarray] = {}
        tele: dict[str, dict | None] = {}
        for v in ("human", *CHOIR):
            section = [np.pad(results[(v, i)][0], (lags[(v, i)], 0))[: n + tail] for i in range(len(piece.singers[v]))]
            stems[v] = np.sum(section, axis=0) / np.sqrt(len(section))
        artic = results[("human", 0)][1]
        for v in creature_roles:
            stems[v], tele[v] = results[(v, 0)]

        with console.status("mixing"):
            # each voice gets a loudness target (LUFS, gated: rests don't count) relative to the lead,
            # then its place on the stage. The lead leads; the bass sits under it, felt more than heard.
            side = float(rng_mix.choice([-1, 1]))
            spread = float(rng_mix.uniform(0.45, 0.75))
            presence = ((3000.0, 2.5, 1.0),)  # intelligible "voice" band
            stage = {  # voice: (LUFS target, channel)
                "human": (-19.0, mix.Channel(pan=float(rng_mix.uniform(-0.05, 0.05)), gain=1, send=0.15, hp=110,
                                             bands=((350.0, -2.5, 1.0), (3000.0, 3.5, 1.0)))),  # up front, clear
                "choir_low": (-28.0, mix.Channel(pan=-side * 0.2, gain=1, send=0.45, hp=90, duck=1.5, ensemble=2,
                                                 bands=((300.0, -2.5, 0.9),))),
                "choir_mid": (-28.5, mix.Channel(pan=side * spread, gain=1, send=0.45, hp=160, duck=1.5, ensemble=2,
                                                 bands=(*presence,))),
                "choir_high": (-29.0, mix.Channel(pan=-side * spread, gain=1, send=0.5, hp=240, duck=1.5, ensemble=2)),
                "songbird": (-26.5, mix.Channel(pan=side * float(rng_mix.uniform(0.3, 0.6)), gain=1, send=0.35,
                                                hp=400, lp=7500, bands=((2500.0, -2.0, 1.2),))),
                "seal": (-26.0, mix.Channel(pan=-side * float(rng_mix.uniform(0.25, 0.55)), gain=1, send=0.6, hp=100,
                                            bands=((250.0, -2.0, 1.0), *presence))),
                "guest": (-25.0, mix.Channel(pan=float(rng_mix.uniform(-0.6, 0.6)), gain=1, send=0.55, hp=40)),
                "bass": (-27.0, mix.Channel(pan=0.0, gain=1, send=0.05, hp=35, lp=1200, duck=5.0,
                                            bands=((180.0, -2.0, 1.2),))),
            }
            channels = {v: mix.Channel(**{**c.__dict__, "gain": mix.match(stems[v], synth.FS, c, target)})
                        for v, (target, c) in stage.items() if v in stems}
            rt60 = float(rng_mix.uniform(2.4, 4.2))
            # the room follows the story: close and dry for a solo, a cathedral for the chorale; creatures move
            ROOM = {"solo": 0.45, "dialogue": 0.9, "canon": 1.1, "tutti": 1.35, "chorale": 1.6, "creatures": 1.2,
                    "breath": 2.0}
            length = n + tail
            space = mix.automation(piece.form, [ROOM[x] * float(rng_mix.uniform(0.8, 1.25)) for *_, x in piece.form],
                                   duration, synth.FS, length)
            pans = {v: mix.automation(piece.form, [float(rng_mix.uniform(-0.85, 0.85)) for _ in piece.form],
                                      duration, synth.FS, length, glide=3.0) for v in ("songbird", "seal")}
            stereo, mix_report = mix.mixdown(stems, channels, lead="human", n=n, fs=synth.FS, rt60=rt60, rng=rng_mix,
                                             space=space, pans=pans)
            audio = work / "mix.wav"
            sf.write(audio, stereo, synth.FS, subtype="PCM_24")
            console.print("[dim]mix[/] " + "  ".join(f"{k} {v}" for k, v in mix_report.items()))
            looped = {v: mix.wrap(x, n) for v, x in stems.items()}
            env = {v: mix.envelope(looped[v], synth.FS, FPS, frames_n) for v in VOICES}
            data = render.FrameData(
                amp=np.stack([env[v] for v in ("human", "songbird", "seal", "bass")], axis=1),
                choir=np.stack([env[v] for v in CHOIR], axis=1),
                mouth=render.articulators(artic, frames_n),
                creatures=render.creature_state(tele, frames_n, piece.cast),
                arc=piece.arc(np.arange(frames_n) / FPS),
            )

        with (
            Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeRemainingColumn(),
                     console=console, transient=True) as progress,
            VideoWriter(out, width=size[0], height=size[1], fps=FPS, audio=audio, crf=16) as writer,
        ):
            task = progress.add_task("render", total=frames_n)
            for frame in render.frames(size, data, rng_render, on_frame=lambda i: progress.advance(task)):
                writer.write(frame)

        (work / "piece.json").write_text(json.dumps({
            "seed": seed, "duration": duration, "waves": piece.waves, "bpm": piece.bpm, "tonic": piece.tonic, "mode": piece.mode, "edo": piece.edo,
            "singers": {v: [s.__dict__ for s in ss] for v, ss in piece.singers.items()}, "scale": piece.scale, "lexicon": piece.lexicon,
            "lead": piece.body, "rt60": rt60, "mix": mix_report, "turns": piece.turns, "chords": piece.chords,
            "channels": {v: c.__dict__ for v, c in channels.items()},
        }, indent=2, default=float))
        if to_input:
            INPUT_DIR.mkdir(exist_ok=True)
            shutil.copy2(out, INPUT_DIR / out.name)
        console.print(f"[green]done[/] {out}  [dim]({time.perf_counter() - t_start:.1f}s)[/]"
                      + (f"  [dim]+ {INPUT_DIR / out.name}[/]" if to_input else "")
                      + (f"  [dim]work → {work}[/]" if keep else ""))
    finally:
        work_ctx.cleanup()


if __name__ == "__main__":
    app()
