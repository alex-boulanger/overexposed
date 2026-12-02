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

import numpy as np
import soundfile as sf
import typer
from rich.console import Console

from overexposed import chimera
from overexposed.hud import HEIGHT as HUD_HEIGHT
from overexposed.hud import ChimeraHud, HudData
from overexposed.media import MediaError, VideoWriter, ffmpeg, probe, read_frames, require_ffmpeg
from overexposed.reframe import Format, Reframer, output_size
from xenolalia import listen, speech

INPUT_DIR, OUTPUT_DIR, RUNS_DIR = Path("input"), Path("output"), Path("runs")
FACE_MODEL = Path("models/face_detection_yunet_2023mar.onnx")
VOICES = ("random", *chimera.BODIES)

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
    name: Annotated[str, typer.Argument(help="Video in input/ (or a path).")] = "webcam.mp4",
    seed: Annotated[Optional[int], typer.Option("--seed", help="Seed: voice, cipher, choices.")] = None,
    strangeness: Annotated[float, typer.Option("--strangeness", min=0, max=1,
                                               help="0 your phones … 0.5 lip-safe cipher … 1 free invention.")] = 0.4,
    voice: Annotated[str, typer.Option("--voice", help="random, male, female, child.")] = "random",
    hud: Annotated[bool, typer.Option("--hud", help="Draw the Chimera HUD (reframes to --format/--ratio).")] = False,
    format: Annotated[Format, typer.Option("--format", help="With --hud: reel (9:16) or post (4:5).")] = Format.post,
    ratio: Annotated[Optional[str], typer.Option("--ratio", help="With --hud: any W:H.")] = None,
    pivision: Annotated[bool, typer.Option("--pivision", help="Then run pivision on the result.")] = False,
    pv: Annotated[str, typer.Option("--pivision-options", help="pivision options, quoted, e.g. \"--glitch-intensity 0.1 --glitch-audio 0\" (implies --pivision).")] = "",
    keep: Annotated[bool, typer.Option("--keep", help="Keep the score, stems and analysis in runs/.")] = False,
) -> None:
    """Re-speak a clip: same timing, intonation and loudness; other sounds; another body."""
    try:
        require_ffmpeg()
        src = _resolve(name)
        info = probe(src)
        if not info.has_audio:
            raise MediaError(f"{src.name} has no audio")
        if voice not in VOICES:
            raise MediaError(f"--voice must be one of {', '.join(VOICES)}")
        chimera.ensure_binaries()
    except (MediaError, chimera.SynthError) as err:
        _fail(err)
    seed = seed if seed is not None else int(np.random.default_rng().integers(1_000_000))
    rng = np.random.default_rng(seed)
    stem = f"xeno_{src.stem}_s{seed}"
    final = OUTPUT_DIR / f"{stem}.mp4"
    chain = pivision or bool(pv)
    work = RUNS_DIR / stem if keep else Path(tempfile.mkdtemp(prefix="xeno_"))
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"{stem}.mp4" if chain else final  # with pivision, only its result lands in output/
    t_start = time.perf_counter()
    try:
        with console.status("listening"):
            wav16 = work / "voice16k.wav"
            ffmpeg("-i", str(src), "-t", f"{info.duration:.3f}", "-vn", "-ac", "1", "-ar", "16000", str(wav16))
            perf = listen.listen(wav16, info.duration)
        preset = str(rng.choice(chimera.BODIES)) if voice == "random" else voice
        who = chimera.singer(rng, preset)
        phrases = speech.respell(perf, rng, strangeness)
        f0, k = speech.voice_f0(perf, who, rng)
        kinds = [s.kind for ph in phrases for s in ph]
        console.print(f"seed [bold]{seed}[/]  voice {preset} (female {who.female:.2f}, child {who.child:.2f})  "
                      f"{len(kinds)} phones: {kinds.count('kept')} kept, {kinds.count('cipher')} cipher, "
                      f"{kinds.count('free')} free  expressivity ×{k:.2f}")
        with console.status("speaking (Chimera)"):
            y, artic = speech.speak(perf, phrases, who, f0, work, artic=hud)
            y = speech.master(y, chimera.FS)
            audio = work / "speech.wav"
            sf.write(audio, np.stack([y, y], axis=1), chimera.FS, subtype="PCM_24")
        if keep:
            (work / "phrases.json").write_text(json.dumps(
                [[s.__dict__ for s in ph] for ph in phrases], ensure_ascii=False, indent=1))
        OUTPUT_DIR.mkdir(exist_ok=True)
        if hud:
            size = output_size(format, ratio=ratio)
            with console.status("drawing the HUD"):
                _render_hud(src, info, audio, out, size, perf, phrases, artic, who, seed, strangeness)
        else:
            ffmpeg("-i", str(src), "-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                   "-b:a", "192k", "-shortest", str(out))
        if chain:
            console.print(f"[green]voice[/] done  [dim]({time.perf_counter() - t_start:.1f}s)[/] → pivision")
            _pivision(out, final, pv, hud, format, ratio)
    except (MediaError, chimera.SynthError, ValueError) as err:
        _fail(err)
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
    console.print(f"[green]done[/] {final}  [dim]({time.perf_counter() - t_start:.1f}s)[/]")


def _pivision(src: Path, final: Path, pv: str, hud: bool, format: Format, ratio: str | None) -> None:
    """pivision on the re-spoken clip; its result becomes `final` (pivision names its outputs by time)."""
    args = shlex.split(pv)
    if hud and not {"--ratio", "--format"} & set(args):  # keep the HUD inside pivision's crop
        w, h = output_size(format, ratio=ratio)
        args += ["--ratio", f"{w}:{h}"]
    if hud:  # pivision's panels stay above the Chimera HUD strip
        args += ["--reserve-bottom", f"{HUD_HEIGHT + 0.01:.2f}"]
    before = set(OUTPUT_DIR.glob(f"{src.stem}_*.mp4"))
    exe = Path(sys.executable).parent / "pivision"
    if subprocess.call([str(exe), "run", str(src), *args]):
        raise MediaError("pivision failed (see above)")
    made = sorted(set(OUTPUT_DIR.glob(f"{src.stem}_*.mp4")) - before, key=lambda p: p.stat().st_mtime)
    if not made:
        raise MediaError("pivision wrote no output")
    made[-1].replace(final)


def _render_hud(src: Path, info, audio: Path, out: Path, size: tuple[int, int], perf: listen.Performance,
                phrases, artic: dict, who: chimera.Singer, seed: int, x: float) -> None:
    f0_voice, _ = listen.prosody(audio, info.duration)
    phones = speech.phones_for_hud(phrases)
    planned = artic.get("segments", [])
    if len(planned) == len(phones):  # Chimera's own timing for what it says
        for p, (_, t0, t1) in zip(phones, planned):
            p.t0, p.t1 = t0, t1
    data = HudData(phones=phones, artic_keys=artic["keys"], artic=np.asarray(artic["frames"], float),
                   f0_you=perf.f0, f0_voice=f0_voice, rate=artic["rate"],
                   title=f"CHIMERA  female {who.female:.2f}  child {who.child:.2f}  seed {seed}  x {x:.2f}")
    hud = ChimeraHud(data, size)
    fps = min(info.fps, 30.0)
    frame_r = Reframer((info.width, info.height), size)
    face = _Face((info.width, info.height))
    with VideoWriter(out, width=size[0], height=size[1], fps=fps, audio=audio) as w:
        for i, frame in enumerate(read_frames(src, width=info.width, height=info.height, fps=fps,
                                              duration=info.duration)):
            img = frame_r(frame, focus=face(frame))
            w.write(hud.draw(img, i / fps))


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
