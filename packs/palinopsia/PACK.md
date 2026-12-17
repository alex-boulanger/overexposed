# palinopsia

**What:** What the machine names becomes paper set with its words; then it reads that page, again and again.

**Why:** pivision's palinopsia CLI.

**Status:** works
**Since:** 2026-12-17 · **Last touched:** 2026-12-17

![example](examples/palinopsia.jpg)

## Nodes

| Node | In → Out | What it does to the picture |
| --- | --- | --- |
| `palinopsia` | `video` → `video` (clip, whole look) | Mirage reads the picture, its words are set on paper over it, it reads its own page `generations` times; what is said again burns toward white; misregistration where it changes its mind. |

## Presets

| Preset | Gives you |
| --- | --- |
| `abyss` | many readings of its own page, what is said again fades fast |
| `roulette` | nothing decided |
| `soft` | one or two generations, slight misregistration, slow fade |

## Needs

Mirage (Cactus Compute, 51M parameters) in `~/Documents/overexposed/models/mirage`.

## Notes

- The slowest look per frame: keep `rate` low for drafts.
