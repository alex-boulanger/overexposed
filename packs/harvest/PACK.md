# harvest

**What:** Cuts a long video into the extracts worth keeping.

**Why:** pivision's harvest CLI: footage from YouTube is long, the lab wants 8–15 s clips.

**Status:** works
**Since:** 2026-12-17 · **Last touched:** 2026-12-17

## Nodes

No nodes: it registers the `harvest` splitter used by `ovx get --cut harvest` and the app's « meilleurs extraits ».

| Splitter | In → Out | What it does |
| --- | --- | --- |
| `harvest` | a source → clips | Scene cuts, motion, faces, sharpness and the sound (pauses in speech, onsets in music) pick up to `count` extracts of 0.6–1× `length` s. |

## Needs

YuNet faces (optional), parselmouth for pitch.

## Notes

- Listening to the sound to choose cuts is fine: no sound is ever exported.
