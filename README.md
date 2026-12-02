# overexposed

Video treatments about digital overexposure. Results land in `output/`. Shared blocks (Chimera voices, IPA, HUD, ffmpeg, reframing) live in `src/overexposed/`; the Chimera renderers in `crates/chimera-tools/`.

Requires `uv`, `ffmpeg`, Rust (`cargo`).

```sh
uv sync                                                                       # install
git clone https://github.com/jamesondh/chimera-vocal-synth vendor/chimera     # Chimera, for exovox + xenolalia
uv run pytest                                                                 # tests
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

Every run prints its seed and HUD layout; `--seed N` replays both.

`run` options (defaults from the `default` preset):

| option                     |                                                                                                                                | default        |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | -------------- |
| `-p NAME\|FILE.yaml`       | preset (`default`, `draft`, `maximal`)                                                                                         | `default`      |
| `-d N`                     | density, how much is drawn (0–3)                                                                                               | 1.0            |
| `-H N`                     | hallucination, 0 sane → 1 detect everything                                                                                    | 0.0            |
| `-L seed\|fixed`           | HUD layout: `seed` draws a new one per run and per generation (panels, boxes, type, colours, data chrome); `fixed` the classic | `seed`         |
| `--palette NAME`           | `debug`, `terminal`, `corporate`, `error`                                                                                      | layout picks   |
| `--only a,b` / `--off a,b` | modules: `yolo yoloe pose faces cls clip flow edges corners orb lines palette stats`                                           | all            |
| `--glitch a,b\|none`       | steps: `genloss datamosh bytes chroma audio`                                                                                   | all            |
| `-i N`                     | glitch intensity (0–1)                                                                                                         | 0.5            |
| `-t N`                     | light glitch over image + HUD, relative to `-i` (0 = clean HUD)                                                                | 0.25           |
| `-A N`                     | audio glitch, relative to `-i` (0 = clean audio)                                                                               | 1.0            |
| `--chaos-visual`           | visual glitch jumps between 0 and `-i` (held 0.1–1.5 s each, seeded); audio keeps `-i`                                         | off            |
| `-f N`                     | feedback: previous frame fed back into the image (0–0.95)                                                                      | 0              |
| `--feedback-mode M`        | `zoom`, `rotate`, `flow` (along measured motion), `none`                                                                       | `zoom`         |
| `-e N`                     | echo: detectors also see the previous frame + HUD (0–0.9)                                                                      | 0              |
| `-g N`                     | generations: re-process the glitched output N times (1–8)                                                                      | 1              |
| `-a N`                     | anchor: source share always mixed back in (0.05–1)                                                                             | 0.15           |
| `--format reel\|post`      | 9:16 1080×1920 / 4:5 1080×1350                                                                                                 | `post`         |
| `-r W:H`                   | any ratio, short side 1080 px, e.g. `1:1`, `16:9` (overrides `--format`)                                                       | -              |
| `--reframe crop\|blurfill` | fill-crop / fit over blurred copy                                                                                              | `crop`         |
| `--fps N`                  | output fps (≤ 30)                                                                                                              | source, max 30 |
| `--trim`                   | cut input to 60s instead of failing                                                                                            | off            |
| `--draft`                  | half res, 12 fps                                                                                                               | off            |
| `--seed N`                 | RNG seed for render + glitch (printed each run)                                                                                | random         |
| `--keep`                   | keep intermediates in `runs/<time>/`                                                                                           | off            |
| `--no-cache`               | re-analyze instead of reusing `cache/` (auto-reused when only the look changes)                                                | cache on       |

## exovox

A generative choir: Chimera voices (a lead and a choir of generated singers in an invented language, songbird, seal, alligator bass) deform raymarched sculptures. Each seed draws its own scale, language, singers, creature cast, theme and form. One seed → a looping mp4 (30 s by default, up to 2 min; 1080×1350). The Rust tools build on first run.

```sh
uv run exovox                        # random seed → output/exovox_s<seed>.mp4
uv run exovox --seed 42              # → output/exovox_s42.mp4
uv run exovox -s 7 --draft           # quick half-res look
uv run exovox --scale microtonal     # random seed, microtonal tuning
uv run exovox -s 7 --to-input        # also copy to input/ …
uv run pivision run exovox_s7.mp4    # … then datamosh it
```

| option         |                                                       | default          |
| -------------- | ----------------------------------------------------- | ---------------- |
| `-s N`         | seed                                                  | random           |
| `--scale S`    | `major`, `minor`, `diatonic` (any mode), `microtonal` | random           |
| `--duration N` | loop length in seconds (4–120)                        | 30               |
| `--format F`   | `post` 1080×1350 / `reel` 1080×1920                   | `post`           |
| `-r W:H`       | any ratio, short side 1080 px                         | -                |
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
uv run xenolalia run --hud --pv "-i 0.1 -A 0" # … then pivision, one command
```

| option             |                                                                     | default  |
| ------------------ | ------------------------------------------------------------------- | -------- |
| `-s N`             | seed (voice, cipher, choices)                                       | random   |
| `-x N`             | strangeness: 0 your phones · 0.5 lip-safe cipher · 1 free invention | 0.4      |
| `--voice V`        | `random`, `male`, `female`, `child`                                 | `random` |
| `--hud`            | draw the Chimera HUD (reframes to `--format` / `-r`)                | off      |
| `--format F`, `-r` | with `--hud`: `post` / `reel` / any W:H                             | `post`   |
| `--pivision`       | then run pivision on the result                                     | off      |
| `--pv "ARGS"`      | pivision options (implies `--pivision`)                             | -        |
| `--keep`           | keep score, speech and phrases in `runs/`                           | off      |

`record` options: `-t N` seconds (default 60), `--device V:A` camera:mic (`--list` shows them). The first time, allow camera + microphone for your terminal (System Settings → Privacy & Security).

How it works: your audio → phones (allosaurus, any language), pitch, loudness and syllables (Praat) → one vowel on each of your syllables (the one heard, or an invented one if none was), the consonants between share the gaps → each sound kept, ciphered or invented (`-x`) → `chimera-speaker` says them at your rhythm, with your intonation moved to the new body's register. The phone recogniser downloads its model on first run (then offline).

HUD, all real data: Chimera's vocal tract (jaw, tongue, lips, velum), heard / spoken IPA (white kept, cyan ciphered, orange invented), your pitch (grey) vs Chimera's (cyan), articulator values.

One file per run, `output/xeno_<name>_s<seed>.mp4`: with `--pv` it is the pivision result (the voice-only clip stays temporary; `--keep` keeps it in `runs/`). pivision's 60 s limit applies (add `--trim` in `--pv`). `-A 0` keeps the new voice unglitched.

---

## Recipes

Glitch steps for `--glitch` (comma list, `none` for none): `genloss` (blur/blocking from re-encodes), `datamosh` (melts, smears), `bytes` (corrupted blocks), `chroma` (colour drift), `audio`.

### xenolalia → pivision

```sh
uv run xenolalia run --hud --pv "-i 0 -A 0"                                   # pivision HUD, almost no glitch
uv run xenolalia run --hud --pv "-i 0.3 --glitch datamosh -A 0"               # soft: only melts, clean voice, sharp image
uv run xenolalia run --hud --pv "-i 0.4 --glitch datamosh,chroma -t 0 -A 0"   # melts + colour drift, both HUDs stay clean
uv run xenolalia run --hud --pv "-i 0.8 --chaos-visual -A 0.3"                # bursts of heavy glitch, voice barely touched
uv run xenolalia run --hud --pv "-i 0.6 --glitch genloss,bytes --off flow"    # degraded tape look, no motion colours
uv run xenolalia run -x 0.1 --voice child --pv "-i 0.2 -A 0"                  # almost your words, a child's voice
uv run xenolalia run -x 1 --hud --pv "-i 0.7 -g 2"                            # pure invention, glitched twice
```

### pivision

```sh
uv run pivision run clip.mp4 -i 0 --glitch none                     # HUD only, no glitch
uv run pivision run clip.mp4 -L fixed --palette terminal            # the classic HUD, green
uv run pivision run clip.mp4 -d 0.5 --only yolo,faces,pose -i 0.3   # minimal: people only, light glitch
uv run pivision run clip.mp4 -H 1 -d 2 -i 0.7                       # hallucinating, everything drawn
uv run pivision run clip.mp4 -f 0.6 --feedback-mode flow -e 0.4     # feedback trails along the motion
uv run pivision run clip.mp4 -p maximal --chaos-visual              # everything, in bursts
uv run pivision run clip.mp4 --seed 42                              # replay a run you liked (seed is printed)
uv run pivision run clip.mp4 --draft                                # quick look before the full render
```

### exovox → pivision

```sh
uv run exovox -s 7 --to-input && uv run pivision run exovox_s7.mp4 -i 0.4 --glitch datamosh,chroma
uv run exovox --scale microtonal --duration 60 --to-input           # a 1-min microtonal loop, ready for pivision
```
