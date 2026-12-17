# Overexposed

A personal lab for making images and videos out of footage: splat photography, glitch, machine vision. Just me, on my Mac.

Version in [`VERSION`](VERSION), changes in [CHANGELOG.md](CHANGELOG.md). Status: **lab works (2026-12-17)**: footage in, chains of nodes, proposals, takes, final renders.

```sh
make setup                                # once, and after pulling: Python env (uv), app packages (bun)
make app                                  # the app (it starts and stops the worker)
make test                                 # the core's rules, the engine, the app typechecks

.venv/bin/ovx get "https://youtube.com/…" --cut harvest     # or a file; clips land in ~/Documents/overexposed/clips
.venv/bin/ovx propose ~/Documents/overexposed/clips/<name>  # the machine proposes 6 drafts
.venv/bin/ovx run <clip> "genloss | datamosh intensity=0.8 | hud"   # one chain by hand
.venv/bin/ovx nodes                                          # every node and its settings
```

In the app: import on the left (link, file or drag-drop; whole, in parts or best extracts), choose clips, **Proposer**. On a take: K keep, M more like this, V vary, F final render, ⌫ forget; edit its chain on the right (drag to reorder, sliders, add an effect) and **Rendre cette version**.

Start here:

1. [VISION.md](VISION.md): what this is, what it isn't, and the rules for adding things
2. [CORE.md](CORE.md): the small core, the pack contract, data types, cache, open questions
3. [packs/README.md](packs/README.md): every pack, with its status (each has its own `PACK.md`)
4. [docs/journal.md](docs/journal.md): why things are the way they are, plus ideas not yet built
