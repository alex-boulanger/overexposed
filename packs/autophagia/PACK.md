# autophagia

**What:** What moves leaves a wake of pixels sorted along its motion, burnt in past white into one colour.

**Why:** pivision's autophagia CLI (2026-12-03).

**Status:** works
**Since:** 2026-12-17 · **Last touched:** 2026-12-17

![example](examples/autophagia.jpg)

## Nodes

| Node | In → Out | What it does to the picture |
| --- | --- | --- |
| `autophagia` | `video` → `video` (clip, whole look) | Wakes, burn, the one colour, and the machine's marks (things named by what it sees in the picture it made). |
| `wake` | `video` → `video` (frame) | Only the wakes, no words or marks. |

## Presets

| Preset | Gives you |
| --- | --- |
| `drip` | long wakes that burn, few words |
| `soft` | short wakes, the video stays itself |

## Needs

YOLOE prompt-free (the shared eye, `core/lib/see.py`), only with `marks`.

## Notes

- The source's sound level still pushes the wakes (read as a signal, never exported).
- Its `glitch_overlay` is gone: chain `glitch/datamosh` after it.
- It no longer crops around people: the chain's source is a centre crop.
