# Overexposed: vision

> Draft, 2026-12-16. Read this first when you come back after a break.

## What it is

Overexposed is my personal lab for making images and videos out of footage. It turns captured reality into material and then breaks that material on purpose: Gaussian splats seen from where nobody filmed, datamosh, machine vision drawn over the picture, pixels sorted by motion.

It is an instrument, not a product. There's one user (me), on one machine (MacBook M1 Max, 32 GB), offline.

## What I make with it

- **Splat photography**: stills and short videos shot inside a Gaussian splat, mostly off the captured camera path, where the splat falls apart (needles, floaters, holes, the back of things).
- **Video treatments**: short clips run through glitch and computer-vision effects (datamosh, generation loss, HUD overlays, depth surfaces, word grids).
- **Crossings between the two**: for example, a splat render whose coverage drives a datamosh.

The outputs are PNG, MP4 and image sequences. They're finished works, or raw material for another tool.

## How it works, in one picture

```
footage ──▶ graph of nodes ──▶ renders (never overwritten)
              ▲
         presets = saved graphs ("hyperopsia", "splat walk-out", …)
```

- **Nodes are atomic.** Each node is one artistic decision that I might want to swap, rewire or turn up or down.
- **Presets give an immediate result.** The old CLI commands come back as presets: open one, get a result, then open it up and rewire it.
- **Every idea lives in a pack** (see [CORE.md](CORE.md)). The core knows nothing about splats or datamosh.

## Principles

1. **Legible after six months.** Each pack says what it is, why it exists, its status, and shows an example output. When a direction changes, it gets a line in [docs/journal.md](docs/journal.md).
2. **The core stays small and strict. Packs can be messy.** Vibe coding is fine inside a pack, never in the core.
3. **Fast iteration on this Mac.** Draft previews first, full quality on export. Expensive steps (COLMAP, training, depth models) are cached and never rerun because I moved a slider downstream.
4. **Non-destructive.** Inputs are referenced, never modified. Renders are never overwritten.
5. **Seeded.** The same graph with the same seed gives the same result.
6. **Accidents are features.** Settings that make a splat or a clip "worse" are first-class looks.

## Out of scope

- **Audio.** There's no audio type and no audio nodes. Exports are silent, and sound gets added in another tool. (xenolalia, exovox and audio glitch stay in pivision.)
- **Anything product-shaped**: installers, signing, notarization, onboarding, managed runtimes, support for other Macs, users or personas.
- **Timeline editing beyond trimming a source.** Edit in Resolve.
- **Being Blender, TouchDesigner or Photoshop.** Overexposed makes the material they then use.

## Before adding something new

- Does it serve a piece I'm making now, or one I can name? If not, it goes in `docs/journal.md` under *Ideas* and nothing gets built.
- Is it a node in an existing pack, a new pack, or a change to the core? Core changes are rare and get a journal line.
