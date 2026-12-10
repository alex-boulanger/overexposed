# Original Overexposed experiments

Archived research notes. The commands below document the original prototypes. For current usage, see [Overexposed Studio](../README.md).

Video treatments about digital overexposure. Results land in `output/`, as Instagram reels (1080×1920) unless `--format post` or `--ratio` says otherwise. Shared blocks (Chimera voices, IPA, HUD, ffmpeg, reframing) live in `src/shared/`; the Chimera renderers in `crates/chimera-tools/`.

Requires `uv`, `ffmpeg`, Rust (`cargo`).

```sh
uv sync                                                                       # install
git clone https://github.com/jamesondh/chimera-vocal-synth vendor/chimera     # Chimera, for exovox + xenolalia
uv run pytest                                                                 # tests
```

Folders (git-ignored):

```text
raw/       long originals (ingest downloads here) → harvest cuts them into input/ (then moves them to raw/done/)
input/     clips to process (≤ 60 s): hyperopsia, xenolalia read here; xenolalia record writes here
output/    results
runs/      intermediates kept with --keep
```

## hyperopsia

Computer vision maxxing (formerly pivision). Drop videos (≤ 60s) in `input/` → `output/<name>_<time>.mp4`; a folder → `output/<folder>/`.

```sh
uv run hyperopsia                      # every video in input/
uv run hyperopsia clip.mp4             # input/clip.mp4 (or a path)
uv run hyperopsia takes                # every video in input/takes/ → output/takes/
uv run hyperopsia --probe [NAME]       # input info + 60s check
uv run hyperopsia --doctor             # check env
uv run hyperopsia --download-models    # weights to models/ (then offline)
```

Every run prints its seed and HUD layout; `--seed N` replays both. Panels sit in the corners and never reach the middle fifth of the frame (where the action is); a corner stack that would run into the opposite one leaves a panel out. Under xenolalia's HUD, two panels only.

Options (defaults from the `default` preset):

| option                     |                                                                                                                                | default        |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | -------------- |
| `--preset NAME\|FILE.yaml` | `default`, `draft`, `maximal`, `soft`; a value can be fixed, `[low, high]`, `{choice: [a, b]}` or `random`, drawn per seed (printed); your options win | `default`      |
| `--density N`              | how much is drawn (0–3)                                                                                                        | 1.0            |
| `--hallucination N`        | 0 sane → 1 detect everything                                                                                                   | 0.0            |
| `--layout seed\|fixed`     | HUD layout: `seed` draws a new one per run and per generation (panels, boxes, type, colours, data chrome); `fixed` the classic | `seed`         |
| `--palette NAME`           | `debug`, `terminal`, `corporate`, `error`                                                                                      | layout picks   |
| `--only a,b` / `--off a,b` | modules: `yolo yoloe pose faces cls clip flow edges corners orb lines palette stats`                                           | all            |
| `--glitch-step a,b\|none`  | glitch steps: `genloss datamosh bytes chroma audio`                                                                            | all            |
| `--glitch-intensity N`     | glitch strength (0–1)                                                                                                          | 0.5            |
| `--glitch-overlay N`       | light glitch over image + HUD, relative to `--glitch-intensity` (0 = clean HUD)                                                | 0.25           |
| `--glitch-audio N`         | audio glitch, relative to `--glitch-intensity` (0 = clean audio)                                                               | 1.0            |
| `--glitch-chaos`           | visual glitch jumps between 0 and `--glitch-intensity` (held 0.1–1.5 s each, seeded); audio keeps the intensity                | off            |
| `--feedback N`             | previous frame fed back into the image (0–0.95)                                                                                | 0              |
| `--feedback-mode M`        | `zoom`, `rotate`, `flow` (along measured motion), `none`                                                                       | `zoom`         |
| `--echo N`                 | detectors also see the previous frame + HUD (0–0.9)                                                                            | 0              |
| `--generations N`          | re-process the glitched output N times (1–8)                                                                                   | 1              |
| `--anchor N`               | source share always mixed back in (0.05–1)                                                                                     | 0.15           |
| `--format reel\|post`      | 9:16 1080×1920 / 4:5 1080×1350                                                                                                 | `reel`         |
| `--ratio W:H`              | any ratio, short side 1080 px, e.g. `1:1`, `16:9` (overrides `--format`)                                                       | -              |
| `--reframe crop\|blurfill` | fill-crop / fit over blurred copy                                                                                              | `crop`         |
| `--fps N`                  | output fps (≤ 30)                                                                                                              | source, max 30 |
| `--trim`                   | cut input to 60s instead of failing                                                                                            | off            |
| `--draft`                  | half res, 12 fps                                                                                                               | off            |
| `--seed N`                 | RNG seed for render + glitch + layout (printed each run)                                                                       | random         |
| `--keep`                   | keep intermediates in `runs/<time>/`                                                                                           | off            |
| `--no-cache`               | re-analyze instead of reusing `cache/` (auto-reused when only the look changes)                                                | cache on       |

## exovox

A generative choir: Chimera voices (a lead and a choir of generated singers in an invented language, songbird, seal, alligator bass) deform raymarched sculptures. Each seed draws its own scale, language, singers, creature cast, theme and form. One seed → a looping mp4 (30 s by default, up to 2 min; 1080×1920). The Rust tools build on first run.

```sh
uv run exovox                        # random seed → output/exovox_s<seed>.mp4
uv run exovox --seed 42              # → output/exovox_s42.mp4
uv run exovox --seed 7 --draft       # quick half-res look
uv run exovox --scale microtonal     # random seed, microtonal tuning
uv run exovox --seed 7 --to-input    # also copy to input/ …
uv run hyperopsia exovox_s7.mp4    # … then datamosh it
```

| option         |                                                       | default          |
| -------------- | ----------------------------------------------------- | ---------------- |
| `--seed N`     | seed                                                  | random           |
| `--scale S`    | `major`, `minor`, `diatonic` (any mode), `microtonal` | random           |
| `--duration N` | loop length in seconds (4–120)                        | 30               |
| `--format F`   | `reel` 1080×1920 / `post` 1080×1350                   | `reel`           |
| `--ratio W:H`  | any ratio, short side 1080 px                         | -                |
| `--draft`      | half resolution                                       | off              |
| `--to-input`   | also copy the result to `input/`                      | off              |
| `--name STEM`  | output file name                                      | `exovox_s<seed>` |
| `--keep`       | keep stems, scores and mix in `runs/`                 | off              |

## xenolalia

Chimera re-speaks it in a language nobody learned. Same timing, intonation and loudness, other sounds, another body (one per seed). By default each sound is swapped for one that looks the same on the lips (a seeded cipher: a word always becomes the same alien word), so lip sync holds. Voice is replaced, not mixed.

```sh
uv run xenolalia record                       # webcam + mic → input/webcam.mp4 (replaces the last take, q to stop)
uv run xenolalia run                          # input/webcam.mp4 → output/xeno_webcam_s<seed>.mp4
uv run xenolalia run clip.mp4                 # any other video in input/ (or a path)
uv run xenolalia run takes --preset clean-voice # every video in input/takes/ → output/takes/ (one seed each)
uv run xenolalia run acap                     # a cappella: several voices → a choir (auto)
uv run xenolalia run --hud                    # + Chimera HUD (vocal tract, heard/spoken IPA, pitch)
uv run xenolalia run --hud --hyperopsia        # … then hyperopsia, one command
```

| option                      |                                                                     | default  |
| --------------------------- | ------------------------------------------------------------------- | -------- |
| `--seed N`                  | seed (voice, cipher, choices); a folder: N, N+1, … per video       | random   |
| `--preset NAME\|FILE.yaml`  | a render preset (below); your own options win                       | -        |
| `--strangeness N`           | 0 your phones · 0.5 lip-safe cipher · 1 free invention              | 0.4      |
| `--voice V`                 | `random`, `male`, `female`, `child`                                 | `random` |
| `--sing N`                  | 0 speech … 1 chant: vowels held on notes of a seeded scale, vibrato | 0.3      |
| `--mode M`                  | `auto`, `solo` (one voice tracked), `choir` (several voices)        | `auto`   |
| `--hud`                     | draw a Chimera HUD panel (reframes to `--format` / `--ratio`)       | off      |
| `--format F`, `--ratio W:H` | with `--hud`: `reel` / `post` / any W:H                             | `reel`   |
| `--hyperopsia`                | then run hyperopsia on the result                                     | off      |
| `--hyperopsia-options "ARGS"` | hyperopsia options, quoted (implies `--hyperopsia`)                     | -        |
| `--keep`                    | keep score, speech and phrases in `runs/`                           | off      |

`record` options: `--seconds N` (default 60), `--device V:A` camera:mic (`--list` shows them). The first time, allow camera + microphone for your terminal (System Settings → Privacy & Security).

Presets (`src/xenolalia/presets/*.yaml`) describe a whole render, xenolalia and hyperopsia. A value is fixed, a `[low, high]` range, `{choice: [a, b]}`, or `random` (the option's whole range); every value is drawn from the run's seed (printed; `--seed` replays it). Options on the command line win (`--hyperopsia-options` are added after the preset's).

```yaml
# clean-voice: xenolalia → hyperopsia, the voice never glitched, the look different every run
xenolalia:
  hud: true
  sing: random
hyperopsia:
  glitch_audio: 0
  glitch_intensity: [0, 0.5]
  glitch_step: random   # a random set of glitch steps
  off: random           # a random set of modules off (at least 4 stay on)
```

| preset        |                                                                                              |
| ------------- | -------------------------------------------------------------------------------------------- |
| `clean-voice` | voice never glitched, Chimera HUD, random look                                               |
| `choir`       | a cappella: choir mode, whole group in frame (blurred fill, no Chimera HUD), clean voices    |
| `roulette`    | nothing decided: HUD, strangeness, singing and almost all of hyperopsia drawn at random        |

`random` works for: `sing`, `strangeness`, `voice`, `hud`, `glitch_intensity`, `glitch_overlay`, `glitch_audio`, `glitch_chaos`, `glitch_step`, `off`, `density`, `hallucination`, `layout`, `palette`.

How it works: your audio → phones (allosaurus, any language), pitch, loudness and syllables (Praat) → one vowel on each of your syllables (the one heard, or an invented one if none was), the consonants between share the gaps → each sound kept, or replaced by a sound of the seed's language (`--strangeness`): a sound system drawn like real ones (common sounds more often), with its own syllable rules (how many consonants may start or end a syllable) → `chimera-speaker` says them at your rhythm, with your intonation moved to the new body's register (with `--sing`, pulled to a tune: a trial render is measured and the pitch corrected) → a webcam mic's colour and a small room. Each run prints the voice, the language and the tune. The phone recogniser downloads its model on first run (then offline).

Several singers (`--mode choir`; `auto` picks it when notes overlap at least 30 % of the sounding time): the notes are transcribed (basic-pitch's model, downloaded to `models/` on first run), holes (loud in the recording, no note found: lo-fi or gliding voices) filled by following the strongest pitch, cut into syllables at the loudness dips; the notes are split into up to 6 lines, and each line is re-sung in tune by its own Chimera voice (body by register), on syllables of the seed's language shared by the voices that enter together. Pitch, rhythm and harmony follow the recording; words and lip sync don't. `--sing` holds each note steadier and adds vibrato; `--voice` and `--strangeness` don't apply. The HUD shows the line that sings most (heard = its note).

HUD: one boxed panel in a random corner, like hyperopsia's, picked per seed: MOUTH (Chimera's vocal tract: jaw, tongue, lips, velum, and the articulator values) or VOICE (heard / spoken IPA: white kept, cyan the language's, orange invented; your pitch in grey vs Chimera's in cyan). All real data. With `--hyperopsia`, three HUDs in all: the Chimera panel plus two of hyperopsia's (picked at random), none in the middle. The Chimera panel is drawn on top of hyperopsia's HUD, after the glitch: only the light global glitch (`--glitch-overlay`) touches it.

One file per run, `output/xeno_<name>_s<seed>.mp4`: with `--hyperopsia` it is the hyperopsia result (the voice-only clip stays temporary; `--keep` keeps it in `runs/`). hyperopsia's 60 s limit applies (add `--trim` to `--hyperopsia-options`). `--glitch-audio 0` keeps the new voice unglitched.

## paraphasia

A video as a grid of cells, one background and one character each, in the words a machine has for it (YOLOE, 4585 words). Brightness is cut into a few steps. Words are whole or absent, dots where there are none. A region the machine is torn about is written in up to 3 words, row by row, by share of its votes; one it is sure of (≥ 60 %) in letters of 2×2 cells. Stray cells = sensor noise. Overexposure = stillness: what stays still and named burns out until its words vanish, loudness speeds it, motion refreshes it. Glitch, in cells: when the machine changes its mind (or on a cut) blocks stop refreshing, slide with the measured motion, then heal; a light global glitch (hyperopsia's datamosh and byte corruption) over the finished picture. Before it starts, the seed draws a look, printed: a ground (how brightness is coloured: grey, duo, tri, flat, tinted, one hue per named thing), an accent (which few cells are coloured: motion, its direction, doubt, contours; motion excludes the camera's; 6–28 % of the cells at most), which cells are windows onto the video (people, motion, the sure things, what has no name) and how much its fine light shades the rest (the accents stay in front of the windows), what stillness burns to (a pure colour such as `FFFF00`, the one that clashes most, spreading cell by cell; or paper), how many steps, and the weights of the type (the surer, the heavier). The crop is placed once per clip (on the people in it) and never moves.

```sh
uv run paraphasia clip.mp4                    # input/clip.mp4 → output/para_clip_s<seed>.mp4
uv run paraphasia takes                       # every video in input/takes/ → output/takes/ (one seed each)
uv run paraphasia takes --preset soft         # little glitch, words mostly readable
uv run paraphasia takes --preset soft --temperament random   # each render pushed to its own extremes
uv run paraphasia clip.mp4 --seconds 10       # only the first 10 s
uv run paraphasia clip.mp4 --palette riso --invert --glitch-intensity 0.9
```

| option                     |                                                                      | default        |
| -------------------------- | -------------------------------------------------------------------- | -------------- |
| `--seed N`                 | palette, inversion, look, grid (72 columns mostly, 60 or 90), glitch; a folder: N, N+1, … | random |
| `--preset NAME\|FILE.yaml` | values drawn per seed from `src/paraphasia/presets/*.yaml` (fixed, `[low, high]` or `{choice: [a, b]}`); your options win. `soft`: glitch intensity 0–0.3, overlay 0.1–0.3, burn 1–3, words 0.15–0.9, video 0.1–0.9 (many painted cells … few) | - |
| `--palette NAME`           | `rose tangerine ultramarine signal riso lichen orchid kiln acid petrol blood sodium cobalt moss cerise mint` | the seed picks |
| `--invert` / `--no-invert` | the palette's colour negative (yellow ↔ blue)                        | the seed picks |
| `--font FILE`              | your own font (`.ttf` `.otf` `.ttc`): a path, or a name in `fonts/`, e.g. `FiraCode-Bold` | Fira Code, weights drawn |
| `--burn N`                 | seconds for a sure word, loud and still, to burn out                 | 2.4            |
| `--glitch-intensity N`     | cell glitch (0 = none)                                               | 0.5            |
| `--words N`                | share of the possible words written (0 = none; a named thing keeps at least one) | 0.5 |
| `--video N`                | share of the grid that shows the video (0 = none, 1 = all but the accents), in whole areas, opening first where things move; the most burnt cells keep the rest | the seed picks |
| `--temperament NAME`       | push the look to extremes: `random` (one or two, by seed) or `video` / `text`, `huge` / `fine` cells, `flood` / `bare` colour; one per pair, several with a comma; wins over a preset's words and video, not over yours | none |
| `--glitch-overlay N`       | light global glitch over the finished picture (0 = none)             | 0.25           |
| `--seconds N`              | only the first N seconds                                             | whole clip     |
| `--format F`, `--ratio W:H` | `reel` 9:16 / `post` 4:5 / any ratio                                | `reel`         |

## autophagia

What moves leaves its wake, and only what moves writes. Only the fastest write (6 % of the picture at most at once). Where a thing has been and is no longer, its last pixels stay, nearly all of them sorted: sorted by brightness along the line it moved on (pixel sorting in its direction, streaks as long as it was fast, the bright end ahead or behind by seed), pushed on by the motion around them while it lasts (datamosh), exposed more the longer they stay until they are the one colour (flat, folded back or wrapped past white, by seed), then gone, the oldest end first. Nothing moves, nothing happens; the camera's own motion is taken out; loud sound lets slower things write; a cut leaves the old wakes over the new scene. On top, in that colour, up to 3 things the machine (YOLOE) finds in the video, at their measured place (x, y in pixels), only the ones it is sure of (≥ 0.5), each named by what it sees there in the picture made when it is at least as sure of that (a person may turn into a witch; never by a whole scene), with that confidence, on two axes or a box, by seed; a word follows its thing and goes 0.8 s after it is lost. One video + one seed = one render.

```sh
uv run autophagia clip.mp4                    # input/clip.mp4 → output/auto_clip_s<seed>.mp4
uv run autophagia takes                       # every video in input/takes/ → output/takes/ (one seed each)
uv run autophagia takes --preset drip         # long wakes that burn, few words
```

| option                     |                                                                      | default |
| -------------------------- | -------------------------------------------------------------------- | ------- |
| `--seed N`                 | colour, overflow, streaks (bright end, brightness band), words; a folder: N, N+1, … | random |
| `--preset NAME\|FILE.yaml` | values drawn per seed from `src/autophagia/presets/*.yaml` (as paraphasia's); your options win. `soft`: trail 1.5–3, burn 3–6; `drip`: trail 5–9, burn 1.5–3, words or none | - |
| `--trail N`                | seconds a wake stays                                                 | 2.5     |
| `--burn N`                 | seconds a wake stays for one stop of light                           | 2       |
| `--glitch-overlay N`       | light global glitch over the finished picture (0 = none)             | 0       |
| `--colour NAME`            | `orange blue red yellow green magenta` or `RRGGBB`                   | the seed picks |
| `--black-and-white`        | everything but the one colour in black and white                     | off     |
| `--marks` / `--no-marks`   | the words and x/y                                                    | on      |
| `--seconds N`              | only the first N seconds                                             | whole clip |
| `--format F`, `--ratio W:H` | `reel` 9:16 / `post` 4:5 / any ratio                                | `reel`  |

## teleopsia

The video in 3D, floating in a light grey, seen from a camera that isn't quite where it was filmed. Each frame becomes a surface at the distance a depth model gives it (Depth Anything V2 Small, 99 MB, downloaded once into `models/`), the video on it at full sharpness, cut with hard edges along what the data gives: the things the machine outlines (YOLO instance segmentation, as hyperopsia's: people, cars, bikes, traffic lights …) kept whole however far, and of the rest only the nearest (a depth key, following the scene). What is kept is coloured by how near it is: the nearest and the things vivid, toward the key dull. Where the depth jumps the surface stretches from near to far: as the camera turns, the video is extruded. The camera stands a little back, so the frame is an object in the grey; it is driven by the picture: it turns the way things move in the video (the camera's own motion taken out), as far as there is motion, jolts when a motion starts, and drifts slowly otherwise. What the lens never saw opens into grey. The past is soft: the last seconds stay as Gaussian splats (big where the picture is flat, small on detail, floaters across depth jumps), fading, and their light adds up: what stays still piles up on itself until it is blown out, white; what moves leaves a trail in depth. Beside the trail a thing that moved leaves (the camera's own motion taken out; a thing the machine outlines counts whole when any of it moved), never on it and only on the grey, a thin band of data (never more than 8 % of the picture), the movement's outline inverted: big pixels coloured by the trail's distance in a few hard bands (near → far), each band filled with its own sign (× / · : + or none); palette, block size (24–48 px) and signs drawn by the seed; seen from where the video was filmed (they don't turn with the cloud), changing a few times a second, a block keeping its colour while it lasts. With `--words`, a few things the machine (YOLOE) is sure of are written at their place and distance, turning with it (x, y in px, z relative). With `--lag N`, the shape lags N frames behind the colours: new picture on old geometry.

Each seed draws its own look (printed; the same seed gives the same one): what is kept (`things+near`, `things` only, a `slice` of depth, `inverted`: the things cut out, grey holes walking), the colour (`vivid` by nearness, `chroma`: one hue, `bands`: hard colours by distance, `true`), the pixel size (1–24 px, the cut stays sharp), the surface's grid (smooth → faceted), the grey, the relief's depth, how far back the camera stands, the past (fog, blocks, both, none), an outline in the hue, a colour past white. Your options win over the look. `--wild` (and `--preset roulette`) draws every range, every mode as likely, except the past: glyph blocks in about 85 % of renders, as without it.

```sh
uv run teleopsia clip.mp4                     # input/clip.mp4 → output/tele_clip_s<seed>.mp4
uv run teleopsia takes                        # every video in input/takes/ → output/takes/ (one seed each)
uv run teleopsia takes --preset data          # long ghosts, many blocks, the shape lagging
uv run teleopsia takes --preset roulette      # nothing decided: every look, every range
uv run teleopsia clip.mp4 --wild              # the look from every range
uv run teleopsia clip.mp4 --key 0             # nothing keyed out: the whole scene floats in grey
uv run teleopsia clip.mp4 --key 0.4           # more of the scene: the nearest 60 %, and the things
```

| option                     |                                                                      | default |
| -------------------------- | -------------------------------------------------------------------- | ------- |
| `--seed N`                 | the camera's drift, the blocks; a folder: N, N+1, …                  | random  |
| `--preset NAME\|FILE.yaml` | values drawn per seed from `src/teleopsia/presets/*.yaml` (as paraphasia's); your options win. `calm`: angle 4–8, trail 1–2, no blocks, glitch 0–0.1; `data`: angle 10–18, trail 3–5, exposure 0.4–0.8, lag 4–10, glitch 0.1–0.25; `roulette`: wild look, angle 4–22, trail 1–6, exposure 0.2–1.2, lag 0–12, key 0.4–0.9, glitch 0–0.3 | - |
| `--angle N`                | how far the camera turns when much moves (degrees)                   | 10      |
| `--lag N`                  | frames the shape lags behind the colours (0 = none)                  | 0       |
| `--words`                  | words in 3D at their things' place, with x, y, z                     | off     |
| `--trail N`                | seconds the splats of the past stay, fading (0 = none)               | 2       |
| `--exposure N`             | stops of light a thing still for the whole trail gains               | 0.5     |
| `--colour NAME`            | half a stop past white, this colour: `orange blue red yellow green magenta` or `RRGGBB` | the look's (mostly white) |
| `--key N`                  | with the `things+near` look: share of the scene, the farthest, keyed out into the grey; the things the model outlines stay (0 = none) | 0.8 |
| `--wild`                   | the seed draws the look from every range, every mode as likely      | off (moderate) |
| `--glitch-overlay N`       | light global glitch over the finished picture (hyperopsia's datamosh and byte corruption; the sound stays clean), 0 = none | 0.15 |
| `--data` / `--no-data`     | the ghosts of what has gone as coloured blocks of signs              | the look's |
| `--seconds N`              | only the first N seconds                                             | whole clip |
| `--format F`, `--ratio W:H` | `reel` 9:16 / `post` 4:5 / any ratio                                | `reel`  |

## palinopsia

What the machine names becomes paper, set with its words; then it reads that page. A few times a second Mirage (Cactus Compute, 51M parameters, 22 MB, on this machine; weights downloaded once into `models/mirage/`, usage telemetry off) reads the picture. Each thing it names (at least 0.4 sure, not a background over 60 % of the frame) turns to paper in the shape of its mask, set in the largest type that fits with all it said of it: name and score, what it does, what it relates to (`holding book`, `hand on it`). Each string it reads is set in quotes with its score where it read it. Its scene is the header, its reasoning the footer. Where it names nothing, the video stays (a little over, maybe black and white). Then it reads the page it made, N generations: it names paper, text blocks, posters; it quotes its own words, misread (`“DuntuIns” 0.70`), marked `its own words`. Overexposure = being said again: a thing found again where it was (by the next look, or by its next reading of its own page) and its own words read back fade to white, type and all; what it stops saying comes back. Glitch = changing its mind: where a thing it was sure of (≥ 0.5) is gone or renamed, or a new one comes, what it said there before stays printed in a second ink, off register, then lifts; a new setting misregisters the whole page. Each seed draws the paper, the ink, the second ink, the type weight, the alignment, capitals or not, the video in colour or black and white. Each run prints what it said most, its own words read back (and as what), the share of the picture said again, the misregistrations.

```sh
uv run palinopsia clip.mp4                    # input/clip.mp4 → output/pali_clip_s<seed>.mp4
uv run palinopsia takes                       # every video in input/takes/ → output/takes/ (one seed each)
uv run palinopsia clip.mp4 --seconds 6        # a quick look
uv run palinopsia takes --preset abyss        # 4–6 readings of its own page, fast fade
uv run palinopsia clip.mp4 --generations 1    # it reads the video only
```

| option                     |                                                                      | default |
| -------------------------- | -------------------------------------------------------------------- | ------- |
| `--seed N`                 | paper, ink, second ink, type, alignment, capitals, black and white, misregistration; a folder: N, N+1, … | random |
| `--preset NAME\|FILE.yaml` | values drawn per seed from `src/palinopsia/presets/*.yaml` (as paraphasia's); your options win. `soft`, `abyss`, `roulette` | - |
| `--generations N`          | readings of its own page per look (1–6)                              | 3       |
| `--rate N`                 | looks per second                                                     | 4       |
| `--burn N`                 | seconds of being said again for one stop toward white                | 2       |
| `--trail N`                | seconds for what is no longer said to come back                      | 3       |
| `--glitch-intensity N`     | misregistration where it changes its mind: how far, how long, how many (0 = none) | 0.3 |
| `--glitch-overlay N`       | light global pixel glitch over everything, type included (0 = none)  | 0       |
| `--second-ink NAME`        | the misregistered ink: `red blue magenta orange green` or `RRGGBB`   | the seed picks |
| `--font FILE`              | your own font: a path, or a name in `fonts/`                         | Fira Code, weight drawn |
| `--black-and-white`        | the video in black and white                                         | the seed picks |
| `--seconds N`              | only the first N seconds                                             | whole clip |
| `--format F`, `--ratio W:H` | `reel` 9:16 / `post` 4:5 / any ratio                                | `reel`  |

About 0.3 s per output frame on a Mac CPU (Mirage ~0.15 s per reading): a 60 s clip in ~7 min.

## harvest

Long videos → up to 5 extracts of 30–60 s, cut where nothing gets chopped (pauses, scene changes, beats) and chosen for what happens in them (motion, sound, voice, faces; no dark, blurry or silent stretches), each looking different from the others.

```sh
uv run harvest                 # every video in raw/ → input/<name>/<name>_01.mp4 … (original → raw/done/)
uv run harvest long.mp4        # one video in raw/ (or a path)
uv run hyperopsia long        # … then process its extracts → output/long/
```

| option                        |                                                                                       | default |
| ----------------------------- | ------------------------------------------------------------------------------------- | ------- |
| `--count N`                   | max extracts per video                                                                | 5       |
| `--min-length / --max-length` | extract length (s)                                                                    | 30 / 60 |
| `--cut-at C`                  | where cuts snap: `auto` (from the audio), `scene`, `speech` (pauses), `music` (beats) | `auto`  |
| `--seed N`                    | picks among near-equal candidates (another seed, another selection)                   | random  |

A video shorter than `--max-length` becomes one extract. Each run prints the cuts and why they were chosen.

## ingest

YouTube links → `raw/<title>.mp4` (best quality up to 1080p), split in equal parts if asked, harvested if asked.

```sh
uv run ingest URL                          # → raw/<title>.mp4
uv run ingest URL URL2                     # several links
uv run ingest URL --name lyon              # → raw/lyon.mp4 (several links: lyon_1, lyon_2 …)
uv run ingest URL --parts 4                # → raw/<title>_1.mp4 … _4.mp4 (the whole → raw/done/)
uv run ingest URL --parts 4 --harvest      # … then all parts → input/<title>/<title>_1_01.mp4 …
uv run ingest URL --harvest --count 3 --cut-at speech
```

| option                        |                                                       | default |
| ----------------------------- | ----------------------------------------------------- | ------- |
| `--parts N`                   | split each video in N parts of equal length (no re-encoding: instant, cuts on keyframes, a few seconds off) | 1 (whole) |
| `--name N`                    | output name instead of the title                      | title   |
| `--max-height N`              | best quality up to this height (px)                   | 1080    |
| `--harvest`                   | then harvest each video (or part) into `input/`       | off     |
| `--count`, `--min-length`, `--max-length`, `--cut-at`, `--seed` | passed to harvest (see above) | 5, 30, 60, `auto`, random |

`brew install deno` lets yt-dlp see every YouTube format (without it, it warns and some qualities may be missing).

---

## Recipes

Glitch steps for `--glitch-step` (comma list, `none` for none): `genloss` (blur/blocking from re-encodes), `datamosh` (melts, smears), `bytes` (corrupted blocks), `chroma` (colour drift), `audio`.

### xenolalia → hyperopsia

```sh
# a preset: clean voice, random look (glitch, steps, modules, sung-ness drawn per run)
uv run xenolalia run --preset clean-voice
# a cappella clips, harmony kept, whole group in frame
uv run xenolalia run acap --preset choir
# nothing decided
uv run xenolalia run --preset roulette
# hyperopsia HUD, almost no glitch
uv run xenolalia run --hud --hyperopsia-options "--glitch-intensity 0 --glitch-audio 0"
# soft: only melts, clean voice, sharp image
uv run xenolalia run --hud --hyperopsia-options "--glitch-intensity 0.3 --glitch-step datamosh --glitch-audio 0"
# melts + colour drift, both HUDs stay clean
uv run xenolalia run --hud --hyperopsia-options "--glitch-intensity 0.4 --glitch-step datamosh,chroma --glitch-overlay 0 --glitch-audio 0"
# bursts of heavy glitch, voice barely touched
uv run xenolalia run --hud --hyperopsia-options "--glitch-intensity 0.8 --glitch-chaos --glitch-audio 0.3"
# degraded tape look, no motion colours
uv run xenolalia run --hud --hyperopsia-options "--glitch-intensity 0.6 --glitch-step genloss,bytes --off flow"
# almost your words, a child's voice
uv run xenolalia run --strangeness 0.1 --voice child --hyperopsia-options "--glitch-intensity 0.2 --glitch-audio 0"
# chanted: held notes and vibrato, a clean glitch-free voice
uv run xenolalia run --sing 0.9 --hud --hyperopsia-options "--glitch-intensity 0.3 --glitch-audio 0"
# plain speech, no tune
uv run xenolalia run --sing 0
# pure invention, glitched twice
uv run xenolalia run --strangeness 1 --hud --hyperopsia-options "--glitch-intensity 0.7 --generations 2"
```

### harvest → hyperopsia

```sh
# a long video, cut and glitched in bursts
uv run harvest long.mp4 && uv run hyperopsia long --glitch-intensity 0.4 --glitch-chaos
# an interview: 3 extracts cut on pauses, clean voice
uv run harvest interview.mov --cut-at speech --count 3 && uv run hyperopsia interview --glitch-intensity 0.2 --glitch-audio 0
```

### hyperopsia

```sh
uv run hyperopsia clip.mp4 --glitch-step none                                            # HUD only, no glitch
uv run hyperopsia clip.mp4 --layout fixed --palette terminal                        # the classic HUD, green
uv run hyperopsia clip.mp4 --density 0.5 --only yolo,faces,pose --glitch-intensity 0.3   # minimal: people only
uv run hyperopsia clip.mp4 --hallucination 1 --density 2 --glitch-intensity 0.7     # hallucinating, everything drawn
uv run hyperopsia clip.mp4 --feedback 0.6 --feedback-mode flow --echo 0.4           # feedback trails along the motion
uv run hyperopsia clip.mp4 --preset maximal --glitch-chaos                          # everything, in bursts
uv run hyperopsia clip.mp4 --seed 42                                                # replay a run you liked (seed is printed)
uv run hyperopsia clip.mp4 --draft                                                  # quick look before the full render
```

### exovox → hyperopsia

```sh
uv run exovox --seed 7 --to-input && uv run hyperopsia exovox_s7.mp4 --glitch-intensity 0.4 --glitch-step datamosh,chroma
uv run exovox --scale microtonal --duration 60 --to-input                             # a 1-min microtonal loop, ready for hyperopsia
```
