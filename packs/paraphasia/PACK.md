# paraphasia

**What:** The picture replaced by a grid of the words a machine has for it; colour is motion, stillness burns out.

**Why:** pivision's paraphasia CLI (2026-12-02).

**Status:** works
**Since:** 2026-12-17 · **Last touched:** 2026-12-17

![example](examples/paraphasia.jpg)

## Nodes

| Node | In → Out | What it does to the picture |
| --- | --- | --- |
| `paraphasia` | `video` → `video` (clip, whole look) | A grid of YOLOE's words over the video, coloured by motion, burnt out where it is still; cells break when the machine changes its mind. |

## Presets

| Preset | Gives you |
| --- | --- |
| `soft` | little glitch, words mostly readable |
| `videoview` | little glitch, video mostly viewable |

## Needs

YOLOE prompt-free (the shared eye), Fira Code (in `core/lib/fonts`).

## Notes

- Loudness still decides how sure a word must be (read from the source, never exported).
- Its `glitch_overlay` is now a `glitch/datamosh bytes=true` after it in its presets. Cells tick at 12 Hz whatever the frame rate.
