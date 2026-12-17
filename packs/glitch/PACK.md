# glitch

**What:** Codec-level breakage: datamosh where things move, generation loss, colour planes misread, video feedback.

**Why:** hyperopsia's glitch stage, cut into atoms so each break can go anywhere in a chain.

**Status:** works
**Since:** 2026-12-17 · **Last touched:** 2026-12-17

![example](examples/datamosh.jpg)

## Nodes

| Node | In → Out | What it does to the picture |
| --- | --- | --- |
| `datamosh` | `video` → `video` (clip) | Keyframes dropped where the motion spikes, P-frames held: the picture melts into what comes next. `bytes` also corrupts the bitstream, `chaos` makes it come and go. |
| `genloss` | `video` → `video` (clip) | Re-encoded again and again, a little smaller each time, until the codec shows. |
| `chroma` | `video` → `video` (frame) | The colour planes read wrong (`intensity`) or slid off the light (`offset`). |
| `feedback` | `video` → `video` (frame) | A ghost of the last frame, zoomed or turned: trails and tunnels. |

## Presets

None of its own: hud's presets (hyperopsia) and the looks' presets use these nodes.

## Needs

ffmpeg (mpeg4 and libx264 encoders).

## Notes

- From pivision `hyperopsia/glitch` (plan.py, video.py) and `hyperopsia/feedback.py`. The audio glitch stayed behind (no audio).
- `motion.py` measures flow in px of a 1080 px short side, so a draft and a final break at the same frames.
- Datamosh reads the motion of its own input. A `signals` wire ("driven by the clip's motion") is the next step once chains become DAGs.
