# overexposed

Video treatments about digital overexposure. Results land in `output/`. Shared blocks (Chimera voices, IPA, HUD, ffmpeg, reframing) live in `src/overexposed/`; the Chimera renderers in `crates/chimera-tools/`.

Requires `uv`, `ffmpeg`, Rust (`cargo`).

```sh
uv sync                                                                       # install
git clone https://github.com/jamesondh/chimera-vocal-synth vendor/chimera     # Chimera, for exovox + xenolalia
uv run pytest                                                                 # tests
```

Folders (git-ignored):

```text
raw/       long originals → harvest cuts them into input/ (then moves them to raw/done/)
input/     clips to process (≤ 60 s): pivision, xenolalia read here; xenolalia record writes here
output/    results
runs/      intermediates kept with --keep
```

## pivision

Computer vision maxxing. Drop videos (≤ 60s) in `input/` → `output/<name>_<time>.mp4`.

```sh
uv run pivision doctor         # check env
uv run pivision models         # download weights to models/ (then offline)
uv run pivision probe [NAME]   # input info + 60s check
uv run pivision run            # process all of input/
uv run pivision run clip.mp4   # process input/clip.mp4
```

Every run prints its seed and HUD layout; `--seed N` replays both. Panels sit in the corners and never reach the middle fifth of the frame (where the action is); a corner stack that would run into the opposite one leaves a panel out. Under xenolalia's HUD, one panel fewer.

`run` options (defaults from the `default` preset):

| option                        |                                                                                                                       | default        |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------- | -------------- |
| `--preset NAME\|FILE.yaml`    | `default`, `draft`, `maximal`                                                                                         | `default`      |
| `--density N`                 | how much is drawn (0–3)                                                                                               | 1.0            |
| `--hallucination N`           | 0 sane → 1 detect everything                                                                                          | 0.0            |
| `--layout seed\|fixed`        | HUD layout: `seed` draws a new one per run and per generation (panels, boxes, type, colours, data chrome); `fixed` the classic | `seed` |
| `--palette NAME`              | `debug`, `terminal`, `corporate`, `error`                                                                             | layout picks   |
| `--only a,b` / `--off a,b`    | modules: `yolo yoloe pose faces cls clip flow edges corners orb lines palette stats`                                  | all            |
| `--glitch-step a,b\|none`     | glitch steps: `genloss datamosh bytes chroma audio`                                                                   | all            |
| `--glitch-intensity N`        | glitch strength (0–1)                                                                                                 | 0.5            |
| `--glitch-overlay N`          | light glitch over image + HUD, relative to `--glitch-intensity` (0 = clean HUD)                                       | 0.25           |
| `--glitch-audio N`            | audio glitch, relative to `--glitch-intensity` (0 = clean audio)                                                      | 1.0            |
| `--glitch-chaos`              | visual glitch jumps between 0 and `--glitch-intensity` (held 0.1–1.5 s each, seeded); audio keeps the intensity       | off            |
| `--feedback N`                | previous frame fed back into the image (0–0.95)                                                                       | 0              |
| `--feedback-mode M`           | `zoom`, `rotate`, `flow` (along measured motion), `none`                                                              | `zoom`         |
| `--echo N`                    | detectors also see the previous frame + HUD (0–0.9)                                                                   | 0              |
| `--generations N`             | re-process the glitched output N times (1–8)                                                                          | 1              |
| `--anchor N`                  | source share always mixed back in (0.05–1)                                                                            | 0.15           |
| `--format reel\|post`         | 9:16 1080×1920 / 4:5 1080×1350                                                                                        | `post`         |
| `--ratio W:H`                 | any ratio, short side 1080 px, e.g. `1:1`, `16:9` (overrides `--format`)                                              | -              |
| `--reframe crop\|blurfill`    | fill-crop / fit over blurred copy                                                                                     | `crop`         |
| `--fps N`                     | output fps (≤ 30)                                                                                                     | source, max 30 |
| `--trim`                      | cut input to 60s instead of failing                                                                                   | off            |
| `--draft`                     | half res, 12 fps                                                                                                      | off            |
| `--seed N`                    | RNG seed for render + glitch + layout (printed each run)                                                              | random         |
| `--keep`                      | keep intermediates in `runs/<time>/`                                                                                  | off            |
| `--no-cache`                  | re-analyze instead of reusing `cache/` (auto-reused when only the look changes)                                       | cache on       |

## exovox

A generative choir: Chimera voices (a lead and a choir of generated singers in an invented language, songbird, seal, alligator bass) deform raymarched sculptures. Each seed draws its own scale, language, singers, creature cast, theme and form. One seed → a looping mp4 (30 s by default, up to 2 min; 1080×1350). The Rust tools build on first run.

```sh
uv run exovox                        # random seed → output/exovox_s<seed>.mp4
uv run exovox --seed 42              # → output/exovox_s42.mp4
uv run exovox --seed 7 --draft       # quick half-res look
uv run exovox --scale microtonal     # random seed, microtonal tuning
uv run exovox --seed 7 --to-input    # also copy to input/ …
uv run pivision run exovox_s7.mp4    # … then datamosh it
```

| option         |                                                       | default          |
| -------------- | ----------------------------------------------------- | ---------------- |
| `--seed N`     | seed                                                  | random           |
| `--scale S`    | `major`, `minor`, `diatonic` (any mode), `microtonal` | random           |
| `--duration N` | loop length in seconds (4–120)                        | 30               |
| `--format F`   | `post` 1080×1350 / `reel` 1080×1920                   | `post`           |
| `--ratio W:H`  | any ratio, short side 1080 px                         | -                |
| `--draft`      | half resolution                                       | off              |
| `--to-input`   | also copy the result to `input/`                      | off              |
| `--name STEM`  | output file name                                      | `exovox_s<seed>` |
| `--keep`       | keep stems, scores and mix in `runs/`                 | off              |

## xenolalia

Film yourself talking; Chimera re-speaks it in a language nobody learned. Same timing, intonation and loudness, other sounds, another body (one per seed). By default each sound is swapped for one that looks the same on the lips (a seeded cipher: a word always becomes the same alien word), so lip sync holds. Your voice is replaced, not mixed.

```sh
uv run xenolalia record                       # webcam + mic → input/webcam.mp4 (replaces the last take, q to stop)
uv run xenolalia run                          # input/webcam.mp4 → output/xeno_webcam_s<seed>.mp4
uv run xenolalia run clip.mp4                 # any other video in input/ (or a path)
uv run xenolalia run --hud                    # + Chimera HUD (vocal tract, heard/spoken IPA, pitch)
uv run xenolalia run --hud --pivision        # … then pivision, one command
```

| option                      |                                                                     | default  |
| --------------------------- | ------------------------------------------------------------------- | -------- |
| `--seed N`                  | seed (voice, cipher, choices)                                       | random   |
| `--strangeness N`           | 0 your phones · 0.5 lip-safe cipher · 1 free invention              | 0.4      |
| `--voice V`                 | `random`, `male`, `female`, `child`                                 | `random` |
| `--hud`                     | draw the Chimera HUD (reframes to `--format` / `--ratio`)           | off      |
| `--format F`, `--ratio W:H` | with `--hud`: `post` / `reel` / any W:H                             | `post`   |
| `--pivision`                | then run pivision on the result                                     | off      |
| `--pivision-options "ARGS"` | pivision options, quoted (implies `--pivision`)                     | -        |
| `--keep`                    | keep score, speech and phrases in `runs/`                           | off      |

`record` options: `--seconds N` (default 60), `--device V:A` camera:mic (`--list` shows them). The first time, allow camera + microphone for your terminal (System Settings → Privacy & Security).

How it works: your audio → phones (allosaurus, any language), pitch, loudness and syllables (Praat) → one vowel on each of your syllables (the one heard, or an invented one if none was), the consonants between share the gaps → each sound kept, ciphered or invented (`--strangeness`) → `chimera-speaker` says them at your rhythm, with your intonation moved to the new body's register. The phone recogniser downloads its model on first run (then offline).

HUD: a strip along the bottom (17 % of the height), all real data: Chimera's vocal tract (jaw, tongue, lips, velum), heard / spoken IPA (white kept, cyan ciphered, orange invented), your pitch (grey) vs Chimera's (cyan), articulator values. With `--pivision`, pivision keeps its HUD (panels, boxes, labels, motion colours) above the strip; the strip still gets pivision's glitch (lower `--glitch-intensity` to keep it readable).

One file per run, `output/xeno_<name>_s<seed>.mp4`: with `--pivision` it is the pivision result (the voice-only clip stays temporary; `--keep` keeps it in `runs/`). pivision's 60 s limit applies (add `--trim` to `--pivision-options`). `--glitch-audio 0` keeps the new voice unglitched.

## harvest

Long videos → up to 5 extracts of 30–60 s, cut where nothing gets chopped (pauses, scene changes, beats) and chosen for what happens in them (motion, sound, voice, faces; no dark, blurry or silent stretches), each looking different from the others.

```sh
uv run harvest                 # every video in raw/ → input/<name>_01.mp4 … (original → raw/done/)
uv run harvest long.mp4        # one video in raw/ (or a path)
uv run pivision run            # … then process all the extracts
```

| option                         |                                                                                       | default |
| ------------------------------ | ------------------------------------------------------------------------------------- | ------- |
| `--count N`                    | max extracts per video                                                                | 5       |
| `--min-length / --max-length`  | extract length (s)                                                                    | 30 / 60 |
| `--cut-at C`                   | where cuts snap: `auto` (from the audio), `scene`, `speech` (pauses), `music` (beats) | `auto`  |
| `--seed N`                     | picks among near-equal candidates (another seed, another selection)                   | random  |

A video shorter than `--max-length` becomes one extract. Each run prints the cuts and why they were chosen.

---

## Recipes

Glitch steps for `--glitch-step` (comma list, `none` for none): `genloss` (blur/blocking from re-encodes), `datamosh` (melts, smears), `bytes` (corrupted blocks), `chroma` (colour drift), `audio`.

### xenolalia → pivision

```sh
# pivision HUD, almost no glitch
uv run xenolalia run --hud --pivision-options "--glitch-intensity 0 --glitch-audio 0"
# soft: only melts, clean voice, sharp image
uv run xenolalia run --hud --pivision-options "--glitch-intensity 0.3 --glitch-step datamosh --glitch-audio 0"
# melts + colour drift, both HUDs stay clean
uv run xenolalia run --hud --pivision-options "--glitch-intensity 0.4 --glitch-step datamosh,chroma --glitch-overlay 0 --glitch-audio 0"
# bursts of heavy glitch, voice barely touched
uv run xenolalia run --hud --pivision-options "--glitch-intensity 0.8 --glitch-chaos --glitch-audio 0.3"
# degraded tape look, no motion colours
uv run xenolalia run --hud --pivision-options "--glitch-intensity 0.6 --glitch-step genloss,bytes --off flow"
# almost your words, a child's voice
uv run xenolalia run --strangeness 0.1 --voice child --pivision-options "--glitch-intensity 0.2 --glitch-audio 0"
# pure invention, glitched twice
uv run xenolalia run --strangeness 1 --hud --pivision-options "--glitch-intensity 0.7 --generations 2"
```

### harvest → pivision

```sh
# all of raw/, cut and glitched in bursts
uv run harvest && uv run pivision run --glitch-intensity 0.4 --glitch-chaos
# an interview: 3 extracts cut on pauses, clean voice
uv run harvest interview.mov --cut-at speech --count 3 && uv run pivision run --glitch-intensity 0.2 --glitch-audio 0
```

### pivision

```sh
uv run pivision run clip.mp4 --glitch-step none                                            # HUD only, no glitch
uv run pivision run clip.mp4 --layout fixed --palette terminal                        # the classic HUD, green
uv run pivision run clip.mp4 --density 0.5 --only yolo,faces,pose --glitch-intensity 0.3   # minimal: people only
uv run pivision run clip.mp4 --hallucination 1 --density 2 --glitch-intensity 0.7     # hallucinating, everything drawn
uv run pivision run clip.mp4 --feedback 0.6 --feedback-mode flow --echo 0.4           # feedback trails along the motion
uv run pivision run clip.mp4 --preset maximal --glitch-chaos                          # everything, in bursts
uv run pivision run clip.mp4 --seed 42                                                # replay a run you liked (seed is printed)
uv run pivision run clip.mp4 --draft                                                  # quick look before the full render
```

### exovox → pivision

```sh
uv run exovox --seed 7 --to-input && uv run pivision run exovox_s7.mp4 --glitch-intensity 0.4 --glitch-step datamosh,chroma
uv run exovox --scale microtonal --duration 60 --to-input                             # a 1-min microtonal loop, ready for pivision
```
