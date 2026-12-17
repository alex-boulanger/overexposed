# teleopsia

**What:** The video as depth surfaces in grey space, seen from a camera that isn't quite where it was filmed.

**Why:** pivision's teleopsia CLI (2026-12-04). Related to splat photography, kept as its own pack.

**Status:** works
**Since:** 2026-12-17 · **Last touched:** 2026-12-17

![example](examples/teleopsia.jpg)

## Nodes

| Node | In → Out | What it does to the picture |
| --- | --- | --- |
| `teleopsia` | `video` → `video` (clip, whole look) | Each frame as splats at their depth; the camera turns the way things move; ghosts of the last seconds as fog, blocks or both; the farthest keyed into the grey. |

## Presets

| Preset | Gives you |
| --- | --- |
| `calm` | a small turn, short ghosts, no blocks |
| `data` | long ghosts, many blocks, the shape lagging behind |
| `roulette` | nothing decided: the seed draws it all |

## Needs

Depth Anything V2 small (ONNX), YOLO26 seg, moderngl (offscreen OpenGL 4.1).

## Notes

- `ghosts` and `colour` have `auto`: the seed decides, as the CLI did when nothing was given.
- A good candidate for a `depth` wire later (its depth as a mask for other nodes).
