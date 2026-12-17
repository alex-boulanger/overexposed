# Changelog

Notable changes to Overexposed. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). The current version is in [`VERSION`](VERSION). Why things are the way they are: [docs/journal.md](docs/journal.md).

## Unreleased

## [0.1.0] - 2026-12-17

The first version: the visual tools of pivision, cut into nodes you can chain, and a lab app around them. Recipes you keep now should keep rendering in later versions, but they may look a little different.

### Added

- The lab app (Tauri + React): import a YouTube link or a video (whole, in parts or its best extracts), choose clips, and **Proposer** draws random chains on them. Keep a take (K), ask for more like it (M), vary its settings (V), render it final in 1080p (F), forget it (⌫), or edit its chain by hand and render that version.
- Its look, "the machine's eye": Fira Code, takes labelled like detections, readouts as key=value, one red for what is selected or about to happen.
- Renders you can watch: drafts show the frame being made, twice a second, in their tile and in the player; source frames in grey while a look is still analysing.
- Three drafts render at once (finals one at a time): a batch of six looks takes about half as long.
- Models remember what they saw: the next takes on a clip skip the analysis of its frames (teleopsia about twice as fast, autophagia a third faster), with the same pictures.
- Ten nodes in seven packs ([packs/README.md](packs/README.md)): `glitch` (datamosh, genloss, chroma, feedback), `hud`, the whole looks `autophagia` (and `wake` alone), `teleopsia`, `paraphasia` and `palinopsia`, and `harvest`, which cuts long videos into their best extracts. The looks' and hyperopsia's presets are chains.
- `ovx`, the CLI that does everything the app does (`get`, `nodes`, `presets`, `run`, `propose`, `takes`, `keep`, `more`, `vary`, `final`, `cache`, `serve`).
- The engine ([CORE.md](CORE.md)): chains of frame and clip nodes, frame nodes fused into one pass, every step cached by content, drafts at 540p and 12 fps, finals at 1080p and up to 30 fps, silent H.264 out. Everything lives in `~/Documents/overexposed/`; renders are never overwritten.
- The MIT licence (Fira Code keeps its own, the SIL Open Font License).
- Tests for the rules that keep it legible: the core never imports a pack, packs never import each other, every pack loads and has a `PACK.md`, presets are valid chains, caching, versions.
- `make setup`, `make app`, `make test`, `make version`, `make release` and `make publish`; the version shows in the status line and in `ovx --version`, and every final render's recipe records it.
