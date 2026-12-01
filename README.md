# overexposed

Computer vision maxxing.

Requires `uv` and `ffmpeg`. Drop videos (≤ 30s) in `input/`, results land in `output/<name>_<time>.mp4` (vertical).

```sh
uv sync                        # install

```

## pivision

```sh
uv run pivision doctor         # check env
uv run pivision models         # download weights to models/ (then offline)
uv run pivision probe [NAME]   # input info + 30s check
uv run pivision run            # process all of input/
uv run pivision run clip.mp4   # process input/clip.mp4
uv run pytest                  # tests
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
| `-f N`                     | feedback: previous frame fed back into the image (0–0.95)                            | 0              |
| `--feedback-mode M`        | `zoom`, `rotate`, `flow` (along measured motion), `none`                             | `zoom`         |
| `-e N`                     | echo: detectors also see the previous frame + HUD (0–0.9)                            | 0              |
| `-g N`                     | generations: re-process the glitched output N times (1–8)                            | 1              |
| `-a N`                     | anchor: source share always mixed back in (0.05–1)                                   | 0.15           |
| `--format reel\|post`      | 9:16 1080×1920 / 4:5 1080×1350                                                       | `post`         |
| `-r W:H`                   | any ratio, short side 1080 px, e.g. `1:1`, `16:9` (overrides `--format`)             | -              |
| `--reframe crop\|blurfill` | fill-crop / fit over blurred copy                                                    | `crop`         |
| `--fps N`                  | output fps (≤ 30)                                                                    | source, max 30 |
| `--trim`                   | cut input to 30s instead of failing                                                  | off            |
| `--draft`                  | half res, 12 fps                                                                     | off            |
| `--seed N`                 | RNG seed                                                                             | 42             |
| `--keep`                   | keep intermediates in `runs/<time>/`                                                 | off            |
| `--no-cache`               | re-analyze instead of reusing `cache/` (auto-reused when only the look changes)      | cache on       |
