# Journal

One line per change of direction, newest first. This is the "why is this here?" file. Code history lives in git. This file is for decisions and for ideas not yet built.

## Decisions

- **2026-12-17**: The project is called **Overexposed** (repo `overexposed`); "Artefact" was the June PRD's name. First release, 0.1.0, versioned like petri: `VERSION`, `CHANGELOG.md`, `make release` / `make publish`.
- **2026-12-17**: Core change: `core/lib/memo.py` remembers a model's answer per picture (keyed by its bytes) in cache/memo/. The eye (YOLOE), teleopsia's depth and palinopsia's Mirage go through it, so the next takes on a clip skip the analysis of its source frames: teleopsia 9.9 → 5.2 s, autophagia 14.3 → 10 s per 3 s draft after the first; renders are identical to the model's. paraphasia and palinopsia gain little (they mostly analyse pictures they made).
- **2026-12-17**: The worker renders **3 drafts at once** (finals one at a time): 4 looks took 83 s one after the other, 36 s side by side on the M1 Max. Cache entries are written through a per-process temporary name so parallel renders can make the same entry.
- **2026-12-17**: Core change: `core.lib.media.PEEK`, a hook every `read_frames` / `VideoWriter` frame goes through. The lab uses it to keep `<take>.peek.jpg` showing the frame being made (twice a second), so a render is visible while it builds.
- **2026-12-17**: App look: "œil machine" (Fira Code, detection labels, black, one red), chosen from three static mockups.
- **2026-12-17**: **No node editor.** The lab is the interface: give footage, the machine proposes chains, I keep, it varies around what I keep. A recipe is a chain (a straight-line DAG); closes CORE.md question 1.
- **2026-12-17**: **Migration from pivision done** for the visual work: core + packs `glitch`, `hud`, `autophagia`, `teleopsia`, `paraphasia`, `palinopsia`, `harvest`. Studio (React Flow) and the audio tools stay in pivision.
- **2026-12-17**: Everything I make lives in **`~/Documents/overexposed/`** (sources, clips, takes, renders, cache, models).
- **2026-12-17**: Core change: **`core/lib/`** holds helpers shared by packs (media I/O, reframe, preset ranges, models, fonts, the machine's eye YOLOE + memory). The looks lost their own `glitch_overlay`: it is a `glitch/datamosh` after them, in their presets.
- **2026-12-17**: Only the **`video`** type exists so far; the other wire types wait for a branch a piece needs.
- **2026-12-17**: The looks still read the **source's sound level** as a control signal (wakes, word certainty). No sound is written anywhere.
- **2026-12-17**: App = **Tauri + React** web view over a Python worker (`ovx serve`, HTTP on localhost). UX first; the look of the app gets its own pass later.

- **2026-12-16**: Start Artefact as one bigger app for all my video and photo experiments, built as a **small core plus deletable packs**, so it stays readable when I come back after months. Not a product: there's one user and one Mac.
- **2026-12-16**: **Audio is out of scope.** xenolalia, exovox and audio glitch stay in pivision.
- **2026-12-16**: **Nodes are atomic.** The old all-in-one CLI commands come back as **presets** (saved graphs). This replaces the June "recipes, no node graph" idea. To confirm: [CORE.md](../CORE.md), open question 1.
- **2026-12-16**: The splat direction is **splat photography**: stills and videos taken off the captured camera path, where the splat breaks down. Rendering speed on the M1 matters.
- **2026-12-10 → 15**: pivision became Overexposed Studio, a node editor (React Flow, Tauri, Python worker). This showed that the CLI commands are too monolithic for a graph.
- **2026-12-01 → 04**: pivision CLIs: hyperopsia (computer vision HUD + glitch), exovox, xenolalia, paraphasia, autophagia, teleopsia, then palinopsia.
- **2026-06-27 → 28**: gaussian-splatting-desktop-app: video → frames → COLMAP → msplat → `.ply` on the M1, as a Tauri app. The Artefact PRD (recipes, a creative lab) was written at the same time. Then six months without commits.

## Ideas (not built, nothing promised)

- A `signals` wire so a datamosh follows the clip's motion (or a splat's coverage) instead of its own input's.
- Smart crop at the source (around people, as the looks' own `_centre` did) instead of a centre crop.
- hyperopsia's generations / echo / anchor as nodes.
- COLMAP speed-ups: sequential matching for video (`--data_type video`), `--single_camera 1`, `--dense 0`, the global mapper (`--mapper GLOBAL`, COLMAP 4.x). Measure on test footage first.
- A quick-preview training setting (low resolution, ~2k iterations) before the full run.
- 2DGS training (MetalSplat) for a flatter, shard-like look.
- Spark dyno shaders on splats: stretch them, show their outlines, colour them by size or opacity.
- Splat coverage or density as a `mask` that drives datamosh where the splat thins out.
- Feed-forward reconstruction (VGGT, AnySplat) to skip COLMAP. Not ready on Apple Silicon as of 2026-12.
