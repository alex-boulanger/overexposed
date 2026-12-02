# overexposed

Video treatments about digital overexposure. Results land in `output/`.

Requires `uv`, `ffmpeg`, Rust (`cargo`).

```sh
uv sync                                                                       # install
git clone https://github.com/jamesondh/chimera-vocal-synth vendor/chimera     # Chimera, for exovox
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

`run` options (defaults from the `default` preset):

| option                     |                                                                                      | default        |
| -------------------------- | ------------------------------------------------------------------------------------ | -------------- |
| `-p NAME\|FILE.yaml`       | preset (`default`, `draft`, `maximal`)                                               | `default`      |
| `-d N`                     | density, how much is drawn (0–3)                                                     | 1.0            |
| `-H N`                     | hallucination, 0 sane → 1 detect everything                                          | 0.0            |
| `--palette NAME`           | `debug`, `terminal`, `corporate`, `error`                                            | `debug`        |
| `--only a,b` / `--off a,b` | modules: `yolo yoloe pose faces cls clip flow edges corners orb lines palette stats` | all            |
| `--glitch a,b\|none`       | steps: `genloss datamosh bytes chroma audio`                                         | all            |
| `-i N`                     | glitch intensity (0–1)                                                               | 0.5            |
| `-t N`                     | light glitch over image + HUD, relative to `-i` (0 = clean HUD)                      | 0.25           |
| `-A N`                     | audio glitch, relative to `-i` (0 = clean audio)                                     | 1.0            |
| `-f N`                     | feedback: previous frame fed back into the image (0–0.95)                            | 0              |
| `--feedback-mode M`        | `zoom`, `rotate`, `flow` (along measured motion), `none`                             | `zoom`         |
| `-e N`                     | echo: detectors also see the previous frame + HUD (0–0.9)                            | 0              |
| `-g N`                     | generations: re-process the glitched output N times (1–8)                            | 1              |
| `-a N`                     | anchor: source share always mixed back in (0.05–1)                                   | 0.15           |
| `--format reel\|post`      | 9:16 1080×1920 / 4:5 1080×1350                                                       | `post`         |
| `-r W:H`                   | any ratio, short side 1080 px, e.g. `1:1`, `16:9` (overrides `--format`)             | -              |
| `--reframe crop\|blurfill` | fill-crop / fit over blurred copy                                                    | `crop`         |
| `--fps N`                  | output fps (≤ 30)                                                                    | source, max 30 |
| `--trim`                   | cut input to 60s instead of failing                                                  | off            |
| `--draft`                  | half res, 12 fps                                                                     | off            |
| `--seed N`                 | RNG seed for render + glitch (printed each run)                                      | random         |
| `--keep`                   | keep intermediates in `runs/<time>/`                                                 | off            |
| `--no-cache`               | re-analyze instead of reusing `cache/` (auto-reused when only the look changes)      | cache on       |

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

| option         |                                                        | default          |
| -------------- | ------------------------------------------------------ | ---------------- |
| `-s N`         | seed                                                   | random           |
| `--scale S`    | `major`, `minor`, `diatonic` (any mode), `microtonal`  | random           |
| `--duration N` | loop length in seconds (4–120)                         | 30               |
| `--format F`   | `post` 1080×1350 / `reel` 1080×1920                    | `post`           |
| `-r W:H`       | any ratio, short side 1080 px                          | -                |
| `--draft`      | half resolution                                        | off              |
| `--to-input`   | also copy the result to `input/`                       | off              |
| `--name STEM`  | output file name                                       | `exovox_s<seed>` |
| `--keep`       | keep stems, scores and mix in `runs/`                  | off              |
