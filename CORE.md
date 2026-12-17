# Overexposed: core and pack contract

> 2026-12-16, updated 2026-12-17 with what was built. The core is the part that should still make sense in a year. Change it rarely, and note each change in [docs/journal.md](docs/journal.md).

## Core vs packs

| Core (strict, small) | Packs (free, deletable) |
| --- | --- |
| Data types on wires | Nodes and their algorithms |
| Node contract and registry | Models and their download |
| Graph: save, load, validate | Presets |
| Chains (`core/chain.py`), cache, worker, cancel | `PACK.md` and example outputs |
| Lab: proposals, takes, renders (`core/lab.py`) | Splitters (e.g. harvest) |
| Shared helpers (`core/lib/`): media I/O, reframe, preset ranges, models, the machine's eye, fonts | Optional UI panels (e.g. splat viewfinder) |
| App shell (`app/`): sources, contact sheet, take inspector | |

Rules:

- **The core never imports a pack.** It discovers packs at startup.
- **Deleting a pack folder never breaks the app.** A graph that uses a missing pack still opens, with those nodes greyed out, their settings kept, and a note saying which pack is missing.
- **Packs don't import each other.** They talk only through typed wires. Shared helpers go into `core/lib/`, and only once two packs need the same helper. `core/lib/` stays generic: nothing in it knows about datamosh, a splat or a look. (The machine's eye, YOLOE plus its word memory, is there because three looks use it.)
- `tests/test_core.py` checks both rules.

## Data types

**Built so far: only `video`.** A recipe is a chain, the simplest DAG, so every node is `video` → `video`. The other types below come when a piece needs a branch (a mask from teleopsia's depth, the clip's motion driving a datamosh).

Every type belongs to the core, so packs can connect to each other. Adding a type is a core change, so it gets a journal line.

| Type | What it carries |
| --- | --- |
| `video` | Frames plus a timebase (rational fps, integer frame indices) |
| `image` | A single frame |
| `mask` | One channel in [0, 1]: black keeps the base, white applies the effect |
| `depth` | Relative depth per frame, plus optional confidence |
| `overlay` | Premultiplied RGBA drawn on transparent |
| `signals` | Per-frame numbers (motion, counts, detections…) |
| `events` | Timed glitch events (start, length, kind, strength) |
| `cameras` | Camera poses and intrinsics (e.g. a COLMAP reconstruction) |
| `splat` | A Gaussian splat (`.ply`) |
| `path` | A camera path over time |

No audio type: see [VISION.md](VISION.md).

## A node

A node declares:

- `id` and `pack`
- typed `inputs` and `outputs`
- `params`, each with a default, a range, and a group used in the inspector
- `seed`, if it uses randomness
- `version`, bumped whenever its output changes for the same inputs (this invalidates the cache)
- `kind`:
  - **frame**: works frame by frame, optionally keeping state (chroma, feedback, HUD drawing). Neighbouring frame nodes run together in one pass, in memory.
  - **clip**: needs the whole input at once (COLMAP, splat training, codec-based datamosh, generation loss). It reads and writes files.
  - **interactive**: produced in the UI by hand (splat viewfinder, mask drawing). Its output is saved as data (a `path`, a `mask`) so the graph can rerun without me.

As built (`core/node.py`):

```python
@node("glitch", "datamosh", kind="clip", version=1, params={
    "intensity": Param(0.6, 0, 1, random=(0.45, 0.95), help="how much breaks"),
})
def datamosh(ctx: Ctx, src: Path, out: Path, *, intensity: float) -> Path: ...

@node("glitch", "chroma", kind="frame", version=1, params={...})
def chroma(ctx: Ctx, *, intensity: float):  # returns frame → frame
    return lambda f: ...
```

`Param.random` is the range proposals draw from. `look=True` marks a whole look (a pack's full treatment) as opposed to an atom. `ctx` gives the canvas size, fps, frame count, a seeded rng, a scratch folder, and the source clip (to read its sound level as a signal).

## Running

- **Engine:** a Python worker (`ovx serve`, JSON over HTTP on 127.0.0.1:8765). Almost every existing algorithm is Python (OpenCV, PyTorch MPS, msplat, ONNX models). The Tauri/Rust host only launches and stops the worker; the web view talks to it directly. Each render runs in a child process (`ovx work` / `ovx final`): a cancel is a kill.
- **CLI:** `ovx` does everything the app does, one command per action (`get`, `nodes`, `presets`, `run`, `propose`, `takes`, `keep`, `more`, `vary`, `final`, `cache`).
- **In memory by default:** frames stay in memory between frame nodes. Files are written only by clip nodes, at cache points, and at export. (pivision's FFV1 handoffs between filters were its main cost.)
- **Draft vs export:** a draft runs at 540 px short side and at most 12 fps, and says so on screen. Export runs at 1080 px and up to 30 fps from the same recipe and seeds.
- **Cancel** within about 1 s, and never leave a half-written cache entry.

## Cache

- A node output's key is made from: node id, node version, its settings, its seed, its input keys, and the time range. For a source, the key is the file's content hash plus the trim.
- Canvas position and disconnected branches never count in the key.
- The cache lives in the experiment's `cache/` folder, can be deleted at any time, and shows its size in the UI.

## The working folder

Visible in Finder: `~/Documents/overexposed/` (`OVEREXPOSED_HOME` overrides it).

```
sources/   whole videos, downloaded or copied in once (the original is never touched)
clips/     clips/<source>/<source>_01.mp4: what chains run on
takes/     <id>.json (recipe, status, kept) and <id>.mp4 (the draft): the contact sheet
renders/   <date>_<clip>_<seed>.mp4 + .json: never overwritten
cache/     disposable
models/    weights, downloaded once
```

(The June idea of one experiment folder per idea is not built: takes and kept ★ do that job for now.)

## Packs

```
packs/<name>/
  PACK.md        what, why, status, date (template: packs/_template/PACK.md)
  nodes/         a Python package: __init__.py declares the nodes, the rest is the pack's own code (relative imports)
  presets/       saved chains (YAML: `chain:` list of node + params; a param may be a [low, high] range)
  examples/      a thumbnail or a 3-second clip per node or preset
  ui/            optional panels (e.g. viewfinder)
```

Status lifecycle: `sketch` → `works` → `used in a piece` → (`dead`).

- A new idea starts as a `sketch`.
- A pack becomes `used in a piece` only when a real render made with it exists in `examples/`.
- A `dead` pack moves to `packs/_graveyard/` with one line in `PACK.md` explaining why. Its examples are kept for memory.

## Open questions

1. ~~**Node graph vs recipes.**~~ Decided 2026-12-17: no node editor. A recipe is a chain of atomic nodes (a DAG underneath, a straight line for now), edited as a stack in the take inspector; the lab proposes chains and I choose.
2. **Where splat rendering runs.** The viewfinder has to be interactive (Spark in the webview). Do final renders also run in the webview (offscreen plus ffmpeg), or in the worker, so the graph can render without the UI open?
3. **Clip length and canvas.** Kept for now: a chain runs on at most 60 s, default canvas 9:16 (4:5, 1:1, 16:9 in the app).
4. ~~**Name.**~~ Decided 2026-12-17: **Overexposed** ("Artefact" came from the June PRD).
