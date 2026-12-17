# hud

**What:** What the machine sees, drawn over the picture: boxes, masks, skeletons, faces, words, flow, panels of measured data.

**Why:** hyperopsia's analysis and HUD, without its glitch stage (chain glitch nodes before it instead).

**Status:** works
**Since:** 2026-12-17 · **Last touched:** 2026-12-17

![example](examples/hud.jpg)

## Nodes

| Node | In → Out | What it does to the picture |
| --- | --- | --- |
| `hud` | `video` → `video` (frame) | Runs the detectors chosen by `sees` (everything, objects, geometry, motion) and draws the HUD, with a layout, type and palette drawn from the seed. `hallucination` lowers every threshold. |

## Presets

| Preset | Gives you |
| --- | --- |
| `default` | hyperopsia's default: genloss → datamosh → chroma → HUD |
| `maximal` | feedback, heavy glitch, a HUD that sees too much |
| `soft` | a little glitch that comes and goes, a little feedback |

## Needs

YOLO26 seg, pose, cls, YOLOE prompt-free, YuNet faces, MobileCLIP (all in `~/Documents/overexposed/models`, downloaded once).

## Notes

- From pivision `hyperopsia/analyze` and `hyperopsia/render`. Not ported: generations, echo, anchor, the minimap, `--reserve` (xenolalia's HUD).
- In hyperopsia the glitch broke the picture *under* a clean HUD. Here order is the chain's: glitch nodes then `hud` gives that; `hud` then glitch breaks the HUD too.
- `geometry` and `motion` need no model: much faster for drafts.
