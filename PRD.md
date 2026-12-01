# PRD — pivision

> *Computer vision maxxing.* A local Python pipeline that takes a short video and runs far too much computer vision on it. It annotates every frame until the image disappears under its own metadata, feeds the result back into itself, then breaks the codec.

---

## 1. Vision

pivision is an art project about **digital maximalism**: social media overexposure, constant tracking, and the excess of information about everything. Machines watch us and label, score, segment, measure and rank everything they see. pivision shows that gaze, scaled up until it becomes ridiculous.

The output should feel like a surveillance dashboard having a breakdown. Too many boxes, too many labels, too many confidence scores, too much telemetry. Then the overload damages the medium itself: compression artifacts, datamoshing, smeared motion vectors, error messages.

**Mood:** maximalism · digital glitch · bug / error · information overload · machine gaze · doomscroll.

## 2. Goals / Non-goals

### Goals
- Take any short video (≤ 30 s) and return an output video that is visually overloaded with CV annotations.
- Stack **many** CV models and layers at once. "Too much" is the point.
- **Feedback loops**: the output is fed back as input, at the frame level (temporal) and the whole-video level (generational).
- **Codec-level glitching**: corrupt the real compressed bitstream, not only apply pixel effects that imitate a glitch.
- Run **100% locally**: no cloud APIs and no network calls at runtime (model weights are downloaded once and cached).
- Reproducible: the same input, config and seed give the same output.
- Easy to tweak through presets and config, so it works as an artist's tool.

### Non-goals
- Real-time or live performance (possible in v2, see §10).
- Accurate or useful CV results. Wrong detections are welcome.
- GUI. CLI only for v1.
- Audio-reactive processing (v2). Audio is passed through or glitched only.
- Videos longer than 30 s.

## 3. Users

- **Primary:** the artist (me), running it locally on macOS / Apple Silicon to produce pieces for exhibition and social posts.
- **Secondary:** curious people cloning the repo, who should be able to run it with `uv run`.

## 4. Constraints

| Constraint | Value |
|---|---|
| Language | Python 3.12 |
| Env / deps | `uv` (`pyproject.toml`, `uv.lock`) |
| Execution | Fully local; offline after first model download |
| Target hardware | MacBook Pro M1 Pro, 32 GB unified memory (MPS), CPU fallback; CUDA if present |
| Input | Video file (mp4/mov/webm/…), **max 30 s**; longer input is rejected, or truncated with `--trim` |
| Output | **Vertical 9:16, 1080×1920**, H.264 + AAC mp4 that meets Instagram Reel specs (≤ 30 fps, yuv420p, faststart). Optional `--format post` → 4:5 1080×1350. Raw glitched streams (`.avi`, `.h264`) as intermediates. Non-vertical sources are reframed (crop around the most salient region / detections, or blurred-fill letterbox), and the reframe is itself rendered as a HUD element |
| External binary | `ffmpeg` (system install, checked at startup) |

## 5. Pipeline overview

```
input.mp4
   │
   ▼
[0] INGEST ─ validate (≤30s), probe, decode frames, extract audio, optional resize/fps normalize
   │
   ▼
[1] ANALYZE ─ run N CV models per frame → per-frame "observation" records (JSON)
   │
   ▼
[2] RENDER ─ draw every observation as layered overlays (HUD maximalism)
   │        ◄──────── temporal feedback (previous output frame blended in)
   ▼
[3] ENCODE + GLITCH ─ encode, corrupt bitstream, datamosh, generation loss
   │
   ▼
[4] FEEDBACK (generational) ─ decoded glitched output → back to [1], × G generations
   │
   ▼
output.mp4  (+ metadata.json, optional per-generation renders)
```

Each stage is a separate, cacheable step. Analysis results are cached on disk by frame hash, so you can iterate on rendering and glitching without re-running the models.

## 6. Functional requirements

### 6.1 Ingest (`[0]`)
- FR-1: Reject input > 30 s with a clear error, or truncate with `--trim`.
- FR-2: Decode with PyAV or ffmpeg into numpy frames; keep the original fps (or force it with `--fps`).
- FR-3: Optionally downscale for analysis (`--analysis-res`) while rendering at full resolution.
- FR-4: Extract the audio track for passthrough or glitching.

### 6.2 Analyze — the "absurdly too much" stack (`[1]`)
Every module is a plugin with the same interface: `analyze(frame, ctx) -> list[Observation]`. Modules can be turned on and off in config. **Default preset = all on.**

| Module | Purpose | Candidate local impl |
|---|---|---|
| Object detection | Boxes, class, confidence | YOLO (ultralytics) |
| Instance segmentation | Masks, contours | YOLO-seg / SAM 2 (small) |
| Pose estimation | Skeletons, keypoints | YOLO-pose / MediaPipe Pose |
| Face mesh | 468-point mesh, landmarks | MediaPipe Face Mesh |
| Hands | Hand landmarks | MediaPipe Hands |
| Monocular depth | Depth map → false-color / point grid | Depth Anything V2 (small) |
| Optical flow | Motion vectors, arrows field | OpenCV Farneback / RAFT (torchvision) |
| Tracking | Persistent IDs, trails | ByteTrack (ultralytics) |
| OCR | Detected text, even text that isn't there | EasyOCR / Tesseract |
| Zero-shot tagging | Absurd label lists per region | CLIP / SigLIP (open_clip) |
| Captioning | Over-verbose frame descriptions | Small local VLM (e.g. Florence-2 / Moondream) |
| Saliency / attention | Heatmaps | OpenCV saliency / CLIP gradcam |
| Classic CV | Edges, corners, Hough lines, contours, histograms, SIFT/ORB keypoints | OpenCV |
| Color analysis | Dominant palettes, hex codes | k-means (OpenCV) |
| Scene stats | Brightness, entropy, sharpness, FFT spectrum | numpy |

- FR-5: Each observation stores `module, frame_idx, type, geometry, label, confidence, extra`.
- FR-6: Results are cached to `cache/<video_hash>/<module>/<frame>.json|npz`.
- FR-7: Models load lazily and run on the best available device (MPS > CUDA > CPU).
- FR-7b: **Per-module stride:** each module runs every N frames (`stride`) and its results are held or interpolated in between. Fast modules run every frame; heavy ones (OCR, captioning, SAM) run every 5–30 frames.
- FR-8: A **"hallucination" knob** lowers confidence thresholds so models report more, and more wrongly (e.g. YOLO conf 0.01).

### 6.3 Render — HUD maximalism (`[2]`)
- FR-9: Layered compositor; every module has its own renderer and z-order, opacity and blend mode (add, screen, difference, xor).
- FR-10: Overlay vocabulary: bounding boxes, masks, skeletons, meshes, flow arrows, depth false-color, keypoint clouds, track trails, text labels with confidence, scrolling event logs, timestamps, frame counters, per-module timings, real module errors, histograms and sparklines.
- FR-10b: **Only real data.** Every overlay shows something a module actually measured or computed. No decorative chrome (crop marks, crosshairs, grids, REC badges), no invented values (random hex, fake metrics, fake popups). The excess comes from the amount of real data, not from ornament.
- FR-11: **Density control** (`--density 0..1+`, values above 1 allowed): at maximum, overlays cover almost 100% of the frame.
- FR-12: Monospace and system-UI fonts; color palettes as presets (terminal green, RGB debug, corporate-dashboard blue, error red).
- FR-13: Optional split-screen or tiling mode: original | depth | seg | flow | … as a grid that keeps growing.

### 6.4 Feedback loops
Two loops, both configurable:

- **FR-14 Temporal (frame-to-frame):** `out[t] = render(in[t]) ⊕ α · transform(out[t-1])`, where `transform` can be zoom, rotate, shift, hue-rotate or displace-by-optical-flow. This gives video-feedback trails and recursive tunnels.
- **FR-15 Analysis feedback:** the analyzers see the *rendered* previous frame, not the clean input. Detectors start detecting their own overlays (boxes inside boxes, OCR reading its own labels, CLIP tagging the HUD). This is the conceptual core: the machine consuming its own output.
- **FR-16 Generational:** the full pipeline (analyze → render → glitch) runs `G` times on its own output (`--generations G`). Each generation is saved, so the piece can be shown as a sequence. This is the video version of "I Am Sitting in a Room".
- FR-17: **The source must never fully disappear.** Each generation re-injects a small amount of the original frame (`--anchor 0.05..0.3`, a floor applied after the feedback blend), so a ghost of the input always survives. Plus NaN/black-frame detection and `--max-generations`.

### 6.5 Codec glitch (`[3]`)
Real codec-level corruption, not only pixel shaders:

- FR-18 **Datamosh:** encode to a codec with I/P frames (e.g. Xvid/MPEG-4 Part 2 in AVI, or raw H.264). Then:
  - *I-frame removal*: drop keyframes after the first, so motion vectors smear over stale pixels.
  - *P-frame duplication*: repeat P-frames N times for "bloom" melts.
- FR-19 **Bitstream corruption:** flip or replace random bytes in frame payloads (keeping headers intact) with a configurable rate and seed.
- FR-20 **Generation loss:** chain re-encodes at very low bitrate or JPEG quality (macroblocking, ringing, color banding).
- FR-21 **Chroma / format abuse:** wrong pixel format reinterpretation, odd strides, YUV plane offsets, channel shifts.
- FR-22 **Pixel-level glitch fallback:** pixel sorting, scanline displacement, RGB split, block shuffle (cheap, deterministic, for when you want control).
- FR-23 Final pass transcodes the corrupted stream to a playable H.264 mp4, so the glitch is "baked in" and the file plays anywhere.
- FR-24 **Audio is glitched by default:** bitcrush, sample-rate decimation, stutter/repeat synced to duplicated P-frames, byte corruption of the encoded audio stream, low-bitrate re-encode generation loss. Audio glitch intensity follows the video glitch intensity of the same section.

### 6.6 CLI & config
```
uv run pivision input.mp4 -o out.mp4 \
    --preset maximal \
    --generations 3 \
    --density 1.5 \
    --glitch datamosh,bytes,genloss \
    --feedback 0.6 \
    --seed 42
```
- FR-25: CLI via `typer`; every option can also be set in a YAML preset (`presets/*.yaml`).
- FR-26: Built-in presets: `subtle` (relatively), `maximal`, `surveillance`, `meltdown` (all loops + datamosh).
- FR-27: `--keep-intermediates` writes each stage and generation to `runs/<timestamp>/`.
- FR-28: `pivision models download` pre-fetches all weights, so later runs are fully offline.
- FR-29: Writes `metadata.json` (all observations, config, seed, versions). The data is part of the artwork ("too much information").

## 7. Non-functional requirements

- **NFR-1 Local/offline:** no network calls after models are downloaded. Telemetry is disabled in all libraries (e.g. ultralytics settings).
- **NFR-2 Performance (M1 Pro 32 GB):** analysis runs at ~640 px on the long side, rendering at 1080×1920. A 30 s clip at the `maximal` preset with 1 generation should finish in **≤ 15 min**. A `--draft` mode (half resolution, 12 fps, light modules) should finish in **≤ 2 min** for fast iteration. Slow is acceptable; failing silently is not.
- **NFR-2b MPS:** set `PYTORCH_ENABLE_MPS_FALLBACK=1`; every module must have a working CPU path.
- **NFR-3 Memory:** stream frames, never hold the full decoded video in RAM; target < 8 GB.
- **NFR-4 Determinism:** a global seed controls all RNG (glitch positions, sampling).
- **NFR-5 Robustness:** a crashing module logs the error (rendered on screen as an "ERROR" overlay, of course) and the pipeline keeps going.
- **NFR-6 Progress:** rich progress bars per stage, module and generation.

## 8. Architecture (proposed)

```
pivision/
├── pyproject.toml
├── presets/                 # YAML presets
├── src/pivision/
│   ├── cli.py               # typer entrypoint
│   ├── config.py            # pydantic config + preset loading
│   ├── io/                  # ingest, decode, encode (PyAV/ffmpeg)
│   ├── analyze/             # one file per CV module + registry
│   │   ├── base.py          # Analyzer protocol, Observation dataclass
│   │   ├── yolo.py, depth.py, flow.py, mediapipe_.py, ocr.py, clip_.py, caption.py, classic.py …
│   ├── render/              # compositor, layers, fonts, palettes
│   ├── feedback/            # temporal + generational loops
│   ├── glitch/              # datamosh, bytecorrupt, genloss, pixel glitches
│   ├── cache.py
│   └── device.py            # MPS/CUDA/CPU selection
└── tests/
```

**Key deps:** `opencv-python`, `numpy`, `av` (PyAV), `torch` + `torchvision`, `ultralytics`, `mediapipe`, `transformers`, `open_clip_torch`, `easyocr`, `typer`, `pydantic`, `pyyaml`, `rich`. System: `ffmpeg`.

Optional dependency groups (`uv sync --extra heavy`) for the large models (VLM captioning, SAM 2), so a light install still works.

## 9. Milestones

1. **M0 — Skeleton:** uv project, CLI, ingest/encode round-trip, 30 s check, ffmpeg check.
2. **M1 — First overload:** YOLO + classic OpenCV + optical flow + HUD renderer. First "too much" output.
3. **M2 — Codec glitch:** datamosh (I-frame removal, P-frame dup), byte corruption, generation loss.
4. **M3 — Feedback loops:** temporal, analysis feedback, generational. ✅
5. **M4 — Full stack:** depth, pose, face mesh, OCR, CLIP, captioning, caching.
6. **M5 — Presets & polish:** presets, metadata export, intermediates, docs, sample outputs.

## 10. Future (v2+)
- Real-time mode from webcam (lower-res, fewer modules).
- Audio-reactive glitch intensity; sonification of the metadata.
- Text-to-speech narration of the detections (local TTS), a machine voice reading everything it sees.
- Exporting metadata as a printable "data sheet" or poster.
- Installation mode: infinite generational loop on a screen.

## 11. Decisions
- **Output format:** forced vertical 9:16 (Instagram Reel); 4:5 post as an option.
- **Original image:** never fully disappears; a ghost of the source survives every generation (FR-17).
- **Audio:** glitched (FR-24).
- **Licensing:** ultralytics YOLO (AGPL-3.0) is accepted.
