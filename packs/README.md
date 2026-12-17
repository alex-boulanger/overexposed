# Packs: inventory

> 2026-12-17. Each pack has its own `PACK.md` with its nodes and presets. Mark `used in a piece` yourself, I can't know that.

| Pack | What it does to the picture | Comes from | Status |
| --- | --- | --- | --- |
| `glitch` | Datamosh, generation loss, chroma, video feedback | pivision `hyperopsia/glitch`, `feedback.py` | works |
| `hud` | What the machine sees, drawn over the picture (hyperopsia's presets live here as chains) | pivision `hyperopsia/analyze`, `render` | works |
| `autophagia` | What moves leaves a wake of pixels sorted along its motion (`autophagia`, and `wake` alone) | pivision `src/autophagia` | works |
| `teleopsia` | The video as depth surfaces in grey space, seen from a camera that isn't quite where it was filmed | pivision `src/teleopsia` | works |
| `paraphasia` | The picture as a grid of the words a machine has for it | pivision `src/paraphasia` | works |
| `palinopsia` | What the machine names becomes paper set with its words, then it reads that page | pivision `src/palinopsia` | works |
| `harvest` | Cuts a long video into the extracts worth keeping (a splitter, no nodes) | pivision `src/harvest` | works |
| `splat` | Video → COLMAP → splat, a viewfinder to walk off the captured path, render | gaussian-splatting-desktop-app | not started |

## Out of the app

| What | Why | Where it stays |
| --- | --- | --- |
| xenolalia, exovox, audio glitch, choir / clean-voice presets | Audio is out of scope | pivision |
| Overexposed Studio (React Flow node editor) | Replaced by the lab | pivision |

## Notes

- The four looks are **whole-look nodes**. Split them into atoms only when a chain needs one of their intermediates (e.g. teleopsia's depth as a `mask`).
- `teleopsia` and `splat` are related: both put a camera where nobody filmed. Keep them as separate packs.
