"""xenolalia CLI: webcam clip in, the same clip spoken by Chimera in an unknown language out."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Annotated, Optional

import cv2
import numpy as np
import soundfile as sf
import typer
from rich.console import Console

from shared import chimera, ipa
from shared.hud import ChimeraHud, HudData
from shared.media import MediaError, VideoWriter, ffmpeg, probe, read_frames, require_ffmpeg
from shared.reframe import Format, Reframer, output_size
from xenolalia import choir, listen, presets, speech, transcribe

INPUT_DIR, OUTPUT_DIR, RUNS_DIR = Path("input"), Path("output"), Path("runs")
FACE_MODEL = Path("models/face_detection_yunet_2023mar.onnx")
VOICES = ("random", *chimera.BODIES)
MODES = ("auto", "solo", "choir")
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
DEFAULTS = {"strangeness": 0.4, "voice": "random", "sing": 0.3, "mode": "auto", "hud": False, "hyperopsia": False}

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="Your voice, re-spoken by Chimera in a language nobody learned.")
console = Console()


def _fail(err: Exception) -> None:
    console.print(f"[bold red]ERROR[/] {err}")
    raise typer.Exit(1)


def _resolve(name: str) -> Path:
    for p in (Path(name), INPUT_DIR / name):
        if p.is_file():
            return p
    raise MediaError(f"not found: {name} (nor {INPUT_DIR / name})")


class _Face:
    """Where the face is (YuNet, every few frames), for a crop that follows it."""

    def __init__(self, size: tuple[int, int]) -> None:
        import cv2

        self.det = cv2.FaceDetectorYN.create(str(FACE_MODEL), "", size, 0.7) if FACE_MODEL.exists() else None
        self.at: tuple[float, float] | None = None
        self.i = 0

    def __call__(self, frame: np.ndarray) -> tuple[float, float] | None:
        if self.det is not None and self.i % 5 == 0:
            _, faces = self.det.detect(frame)
            if faces is not None and len(faces):
                x, y, w, h = faces[0][:4]
                self.at = (float(x + w / 2), float(y + h / 2))
        self.i += 1
        return self.at


@app.command()
def run(
    name: Annotated[str, typer.Argument(help="Video or folder in input/ (or a path). A folder: every video in it.")] = "webcam.mp4",
    seed: Annotated[Optional[int], typer.Option("--seed", help="Seed: voice, cipher, choices.")] = None,
    preset: Annotated[Optional[str], typer.Option("--preset", help="A render preset (name in src/xenolalia/presets, or a YAML path); your options win.")] = None,
    strangeness: Annotated[Optional[float], typer.Option("--strangeness", min=0, max=1,
                                                         help="0 your phones … 0.5 lip-safe cipher … 1 free invention (0.4).")] = None,
    voice: Annotated[Optional[str], typer.Option("--voice", help="random, male, female, child (random).")] = None,
    sing: Annotated[Optional[float], typer.Option("--sing", min=0, max=1,
                                                  help="0 speech … 1 chant: vowels pulled to notes of a seeded scale, vibrato (0.3).")] = None,
    mode: Annotated[Optional[str], typer.Option("--mode", help="auto, solo (one voice tracked), choir (several: every line re-sung) (auto).")] = None,
    hud: Annotated[Optional[bool], typer.Option("--hud", help="Draw the Chimera HUD (reframes to --format/--ratio).")] = None,
    format: Annotated[Format, typer.Option("--format", help="With --hud: reel (9:16) or post (4:5).")] = Format.reel,
    ratio: Annotated[Optional[str], typer.Option("--ratio", help="With --hud: any W:H.")] = None,
    hyperopsia: Annotated[Optional[bool], typer.Option("--hyperopsia", help="Then run hyperopsia on the result.")] = None,
    pv: Annotated[str, typer.Option("--hyperopsia-options", help="hyperopsia options, quoted, e.g. \"--glitch-intensity 0.1 --glitch-audio 0\" (implies --hyperopsia).")] = "",
    keep: Annotated[bool, typer.Option("--keep", help="Keep the score, stems and analysis in runs/.")] = False,
) -> None:
    """Re-speak a clip (or every clip of a folder): same timing, intonation and loudness; other sounds; another body."""
    try:
        require_ffmpeg()
        sources, out_dir = _targets(name)
        chimera.ensure_binaries()
    except (MediaError, chimera.SynthError) as err:
        _fail(err)
    given = {"strangeness": strangeness, "voice": voice, "sing": sing, "mode": mode, "hud": hud, "hyperopsia": hyperopsia}
    failed = 0
    for i, src in enumerate(sources):
        # each clip its own seed (and so its own voice, language and preset draw); --seed N → N, N+1, …
        s = seed + i if seed is not None else int(np.random.default_rng().integers(1_000_000))
        if len(sources) > 1:
            console.rule(f"{i + 1}/{len(sources)}  {src.name}")
        try:
            _render(src, s, out_dir, preset, given, format, ratio, pv, keep)
        except (MediaError, chimera.SynthError, ValueError) as err:
            console.print(f"[bold red]ERROR[/] {src.name}: {err}")
            failed += 1
    if failed:
        raise typer.Exit(1)


def _targets(name: str) -> tuple[list[Path], Path]:
    """A video → [it], output/. A folder (a path, or in input/) → its videos, output/<folder>/."""
    for p in (Path(name), INPUT_DIR / name):
        if p.is_dir():
            files = sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTS)
            if not files:
                raise MediaError(f"no videos in {p}/")
            return files, OUTPUT_DIR / p.name
    return [_resolve(name)], OUTPUT_DIR


def _render(src: Path, seed: int, out_dir: Path, preset: str | None, given: dict, format: Format,
            ratio: str | None, pv: str, keep: bool) -> None:
    info = probe(src)
    if not info.has_audio:
        raise MediaError(f"{src.name} has no audio")
    px, pp = presets.resolve(preset, seed) if preset else ({}, {})
    unknown = set(px) - set(DEFAULTS)
    if unknown:
        raise MediaError(f"preset {preset}: unknown xenolalia options {', '.join(sorted(unknown))}")
    v = {k: given[k] if given[k] is not None else px.get(k, d) for k, d in DEFAULTS.items()}
    strangeness, voice, sing, hud, hyperopsia = v["strangeness"], v["voice"], v["sing"], v["hud"], v["hyperopsia"]
    if voice not in VOICES:
        raise MediaError(f"--voice must be one of {', '.join(VOICES)}")
    mode = v["mode"]
    if mode not in MODES:
        raise MediaError(f"--mode must be one of {', '.join(MODES)}")
    pv_args = presets.hyperopsia_args(pp) + shlex.split(pv)  # yours last: they win
    if preset:
        console.print(f"preset [bold]{preset}[/]  {presets.describe(px, pp)}")
    rng = np.random.default_rng(seed)
    stem = f"xeno_{src.stem}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{stem}.mp4"
    chain = bool(hyperopsia) or bool(pv_args)
    work = RUNS_DIR / stem if keep else Path(tempfile.mkdtemp(prefix="xeno_"))
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"{stem}.mp4" if chain else final  # with hyperopsia, only its result lands in output/
    t_start = time.perf_counter()
    try:
        with console.status("listening"):
            wav16 = work / "voice16k.wav"
            ffmpeg("-i", str(src), "-t", f"{info.duration:.3f}", "-vn", "-ac", "1", "-ar", "16000", str(wav16))
            wav22 = work / "voice22k.wav"
            ffmpeg("-i", str(src), "-t", f"{info.duration:.3f}", "-vn", "-ac", "1", "-ar", str(transcribe.FS), str(wav22))
            score = transcribe.transcribe(wav22) if mode != "solo" else None
            many = mode == "choir" or (score is not None and score.polyphony() >= choir.POLYPHONIC)
        if many:
            lang = ipa.language(rng)
            with console.status("listening"):
                _, loud = listen.prosody(wav16, info.duration)
            with console.status("singing (Chimera)"):
                sung = choir.sing(score, loud, lang, rng, sing, work, artic=hud)
                stereo = choir.mix(sung, chimera.FS, rng)
            lead = sung.lines[sung.lead]
            who, phrases, artic, stem_y = lead.who, sung.phrases, sung.artic, sung.stems[sung.lead]
            perf = listen.Performance([], sung.f0, loud, info.duration)
            console.print(f"seed [bold]{seed}[/]  choir: {len(sung.lines)} lines, {sum(len(x.notes) for x in sung.lines)} notes "
                          f"({len(score.notes)} heard clearly, the rest followed), polyphony {score.polyphony():.2f}  ·  language: {lang.describe()}")
        else:
            with console.status("listening"):
                perf = listen.listen(wav16, info.duration)
            body = str(rng.choice(chimera.BODIES)) if voice == "random" else voice
            who = chimera.speaker(rng, body)
            lang = ipa.language(rng)
            phrases = speech.respell(perf, rng, strangeness, lang)
            f0, k = speech.voice_f0(perf, who, rng)
            f0, vibrato, tune = speech.sing(phrases, f0, sing, who, rng)
            kinds = [s.kind for ph in phrases for s in ph]
            console.print(f"seed [bold]{seed}[/]  voice {body} (female {who.female:.2f}, child {who.child:.2f})  "
                          f"expressivity ×{k:.2f}" + (f"  sung {sing:.2f} in {tune}" if tune else ""))
            console.print(f"language: {lang.describe()}  ·  {len(kinds)} phones: {kinds.count('kept')} kept, "
                          f"{kinds.count('cipher')} its own, {kinds.count('free')} invented")
            with console.status("speaking (Chimera)"):
                if tune:  # sung: a trial render, then in tune
                    f0 = speech.in_tune(perf, phrases, who, f0, work, vibrato)
                y, artic = speech.speak(perf, phrases, who, f0, work, artic=hud, vibrato=vibrato)
                y = speech.master(y, chimera.FS, rng)
            stereo, stem_y = np.stack([y, y], axis=1), y
        audio, voice_wav = work / "speech.wav", work / "lead.wav"  # lead: the voice the HUD shows
        sf.write(audio, stereo, chimera.FS, subtype="PCM_24")
        sf.write(voice_wav, stem_y, chimera.FS, subtype="PCM_24")
        if keep:
            (work / "phrases.json").write_text(json.dumps(
                [[s.__dict__ for s in ph] for ph in phrases], ensure_ascii=False, indent=1))
        box = None  # where the Chimera HUD sits (shares of the frame)
        if hud:
            size = output_size(format, ratio=ratio)
            with console.status("drawing the HUD"):
                layer = work / "chimera_hud.mkv" if chain else None  # chained: hyperopsia puts it over its own HUD
                box = _render_hud(src, info, audio, out, size, perf, phrases, artic, who, seed, strangeness, rng, layer, voice_wav)
        else:
            ffmpeg("-i", str(src), "-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                   "-b:a", "192k", "-shortest", str(out))
        if chain:
            console.print(f"[green]voice[/] done  [dim]({time.perf_counter() - t_start:.1f}s)[/] → hyperopsia")
            _hyperopsia(out, final, pv_args, box, format, ratio, work / "chimera_hud.mkv" if box else None)
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
    console.print(f"[green]done[/] {final}  [dim]({time.perf_counter() - t_start:.1f}s)[/]")


def _hyperopsia(src: Path, final: Path, pv: list[str], hud: tuple[float, float, float, float] | None, format: Format,
              ratio: str | None, layer: Path | None = None) -> None:
    """hyperopsia on the re-spoken clip; its result becomes `final` (hyperopsia names its outputs by time)."""
    args = list(pv)
    if hud is not None and not {"--ratio", "--format"} & set(args):  # keep the HUD inside hyperopsia's crop
        w, h = output_size(format, ratio=ratio)
        args += ["--ratio", f"{w}:{h}"]
    if hud is not None:  # hyperopsia keeps out of the Chimera HUD box (and shows two panels of its own)
        args += ["--reserve", ",".join(f"{v:.4f}" for v in hud)]
    if layer is not None:  # the Chimera HUD on top of hyperopsia's, under its light global glitch
        args += ["--overlay", str(layer)]
    before = set(OUTPUT_DIR.glob(f"{src.stem}_*.mp4"))
    exe = Path(sys.executable).parent / "hyperopsia"
    if subprocess.call([str(exe), str(src), *args]):
        raise MediaError("hyperopsia failed (see above)")
    made = sorted(set(OUTPUT_DIR.glob(f"{src.stem}_*.mp4")) - before, key=lambda p: p.stat().st_mtime)
    if not made:
        raise MediaError("hyperopsia wrote no output")
    made[-1].replace(final)


def _render_hud(src: Path, info, audio: Path, out: Path, size: tuple[int, int], perf: listen.Performance,
                phrases, artic: dict, who: chimera.Singer, seed: int, x: float,
                rng: np.random.Generator, layer: Path | None = None, voice_wav: Path | None = None) -> tuple[float, float, float, float]:
    """Reframe and draw one Chimera HUD panel (seeded: which one, which corner) → its box. With `layer`, the
    clip stays clean and the HUD goes to its own video (colour | alpha) for hyperopsia to put on top."""
    f0_voice, _ = listen.prosody(voice_wav or audio, info.duration, max(600.0, 1.5 * float(perf.f0.max())))
    phones = speech.phones_for_hud(phrases)
    planned = artic.get("segments", [])
    if len(planned) == len(phones):  # Chimera's own timing for what it says
        for p, (_, t0, t1) in zip(phones, planned):
            p.t0, p.t1 = t0, t1
    data = HudData(phones=phones, artic_keys=artic["keys"], artic=np.asarray(artic["frames"], float),
                   f0_you=perf.f0, f0_voice=f0_voice, rate=artic["rate"],
                   title=f"CHIMERA  female {who.female:.2f}  child {who.child:.2f}  seed {seed}  x {x:.2f}")
    hud = ChimeraHud(data, size, rng)
    fps = min(info.fps, 30.0)
    frame_r = Reframer((info.width, info.height), size)
    face = _Face((info.width, info.height))
    lw = VideoWriter(layer, width=2 * size[0], height=size[1], fps=fps,
                     codec_args=["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]) if layer else None
    with VideoWriter(out, width=size[0], height=size[1], fps=fps, audio=audio) as w:
        for i, frame in enumerate(read_frames(src, width=info.width, height=info.height, fps=fps,
                                              duration=info.duration)):
            img = frame_r(frame, focus=face(frame))
            if lw is None:
                w.write(hud.draw(img, i / fps))
                continue
            w.write(img)
            color, alpha = hud.layer(i / fps)
            lw.write(np.concatenate([color, cv2.merge([alpha] * 3)], axis=1))
    if lw is not None:
        lw.close()
    console.print(f"chimera HUD: {hud.part} @ {hud.corner}")
    return hud.rect


@app.command()
def record(
    seconds: Annotated[float, typer.Option("--seconds", help="Length (stop early with q).")] = 60,
    device: Annotated[str, typer.Option("--device", help="avfoundation video:audio indices (see --list).")] = "0:0",
    list_devices: Annotated[bool, typer.Option("--list", help="List cameras and microphones.")] = False,
) -> None:
    """Film yourself (macOS webcam + mic) → input/webcam.mp4 (replaces the previous take)."""
    if list_devices:
        subprocess.call(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""])
        return
    INPUT_DIR.mkdir(exist_ok=True)
    out = INPUT_DIR / "webcam.mp4"
    console.print(f"recording {seconds:.0f}s → {out}  [dim](q to stop)[/]")
    code = subprocess.call(["ffmpeg", "-y", "-hide_banner", "-v", "error", "-f", "avfoundation", "-framerate", "30",
                            "-pixel_format", "uyvy422", "-i", device, "-t", f"{seconds}", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac", "-b:a", "192k", str(out)])
    if code or not out.exists():
        _fail(MediaError("recording failed (camera/mic permission for the terminal? try --list)"))
    console.print(f"[green]done[/] {out}  → uv run xenolalia run")
