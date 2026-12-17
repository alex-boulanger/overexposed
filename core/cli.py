"""ovx: the lab from the terminal. Every command does one thing; the app calls the same functions.

    ovx get "https://youtube.com/…" --cut harvest      a source → clips
    ovx nodes                                          what can go in a chain
    ovx run <clip> "genloss | hud density=1.4"         one chain → takes/ (draft) or renders/ (--final)
    ovx propose <clip>… --count 6                      the machine proposes, renders drafts
    ovx takes / keep / more / vary / final             the contact sheet
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from core import chain, lab, paths, sources
from core.packs import load, nodes

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Overexposed lab: footage in, broken pictures out.")


def _show_version(on: bool) -> None:
    if on:
        from core.version import build

        print(build())
        raise typer.Exit()


@app.callback()
def _root(version: Annotated[bool, typer.Option("--version", callback=_show_version, is_eager=True,
                                                help="Print the version and stop.")] = False) -> None:
    pass
console = Console()


def _fail(err: Exception) -> None:
    console.print(f"[bold red]ERROR[/] {err}")
    raise typer.Exit(1)


@app.command()
def get(
    source: Annotated[str, typer.Argument(help="A YouTube link or a video file.")],
    cut: Annotated[str, typer.Option("--cut", help="whole, parts, or harvest (the best extracts).")] = "harvest",
    parts: Annotated[int, typer.Option("--parts", min=1, max=100, help="With --cut parts: how many.")] = 4,
    count: Annotated[int, typer.Option("--count", min=1, max=20, help="With --cut harvest: at most this many clips.")] = 5,
    length: Annotated[float, typer.Option("--length", min=2, max=60, help="With --cut harvest: longest clip (s).")] = 15.0,
    seed: Annotated[int, typer.Option("--seed")] = 0,
) -> None:
    """Bring footage in: sources/ then clips/<name>/."""
    try:
        src = sources.fetch(source, report=lambda m: console.print(f"[dim]{m}[/]"))
        console.print(f"[green]source[/] {src}")
        clips = sources.cut(src, cut, parts=parts, count=count, length=length, seed=seed,
                            report=lambda m: console.print(f"[dim]{m}[/]"))
    except Exception as err:
        _fail(err)
    for c in clips:
        console.print(f"  {c}")


@app.command("sources")
def list_sources() -> None:
    """Every source and its clips."""
    for s in sources.sources():
        console.print(f"[bold]{s['name']}[/]  [dim]{len(s['clips'])} clips[/]")
        for c in s["clips"]:
            console.print(f"  {c}")


@app.command("nodes")
def list_nodes() -> None:
    """Every node, with its settings."""
    broken = {k: v for k, v in load().items() if v}
    for n in nodes():
        console.print(f"[bold]{n.key}[/]  [dim]{n.kind}{' · whole look' if n.look else ''} · v{n.version}[/]  {n.doc.splitlines()[0] if n.doc else ''}")
        for k, p in n.params.items():
            rng = f"{p.min:g}–{p.max:g}" if p.min is not None else "|".join(map(str, p.choices)) if p.choices else ""
            console.print(f"    {k}={p.default!s:<8} [dim]{rng}  {p.help}[/]")
    for k, v in broken.items():
        console.print(f"[red]pack {k} didn't load:[/] {v.splitlines()[0]}")


@app.command("presets")
def list_presets() -> None:
    """Saved chains."""
    from core.presets import presets

    load()
    for p in presets():
        console.print(f"[bold]{p.key}[/]  [dim]{p.about}[/]")
        console.print("    " + " | ".join(s["node"] for s in p.chain))


@app.command()
def run(
    clip: Annotated[str, typer.Argument(help="A clip (a path).")],
    steps: Annotated[str, typer.Argument(help='A chain, e.g. "genloss passes=2 | hud density=1.4", or preset:<name>.')],
    seed: Annotated[Optional[int], typer.Option("--seed", help="Seeds every step that doesn't set one.")] = None,
    ratio: Annotated[str, typer.Option("--ratio", help="Canvas W:H.")] = "9:16",
    start: Annotated[float, typer.Option("--start", min=0, help="From this second of the clip.")] = 0.0,
    length: Annotated[Optional[float], typer.Option("--length", min=0.5, max=60, help="Seconds (default: all).")] = None,
    final: Annotated[bool, typer.Option("--final", help="Full quality into renders/ (default: a draft take).")] = False,
) -> None:
    """Run one chain on one clip."""
    import numpy as np

    load()
    seed = seed if seed is not None else int(np.random.default_rng().integers(1_000_000))
    try:
        if steps.startswith("preset:"):
            from core.presets import find_preset

            parsed = find_preset(steps[7:]).steps(np.random.default_rng(seed))
        else:
            parsed = chain.parse(steps, seed)
        recipe = chain.Recipe(str(Path(clip).expanduser().resolve()), parsed, seed, ratio, start, length)
        recipe.check()
    except ValueError as err:
        _fail(err)
    console.print(f"[dim]chain[/] {recipe.text()}")
    t = lab.Take(lab.new_id(), recipe, "cli")
    t.save()
    with _progress() as report:
        t = _render(t.id, report, final=final)
    _done(t, final)


@app.command()
def propose(
    clips: Annotated[list[str], typer.Argument(help="Clips, or a clips/<name> folder.")],
    count: Annotated[int, typer.Option("--count", min=1, max=24)] = 6,
    family: Annotated[str, typer.Option("--family", help="all, glitch, vision or looks.")] = "all",
    seed: Annotated[Optional[int], typer.Option("--seed")] = None,
    ratio: Annotated[str, typer.Option("--ratio")] = "9:16",
    render: Annotated[bool, typer.Option("--render/--no-render", help="Render the drafts now.")] = True,
) -> None:
    """The machine proposes takes; drafts are rendered one by one."""
    files = []
    for c in clips:
        p = Path(c).expanduser()
        p = p if p.exists() else paths.CLIPS / c
        files += [str(f.resolve()) for f in paths.videos(p)] if p.is_dir() else [str(p.resolve())]
    try:
        made = lab.propose(files, count, family, seed, ratio)
    except ValueError as err:
        _fail(err)
    for t in made:
        console.print(f"[bold]{t.id}[/]  {Path(t.recipe.clip).name}  [dim]{t.recipe.text()}[/]")
    if render:
        work([t.id for t in made])


@app.command()
def work(ids: Annotated[Optional[list[str]], typer.Argument(help="Takes to render (default: every queued one).")] = None) -> None:
    """Render queued draft takes."""
    todo = ids or [t.id for t in reversed(lab.takes()) if t.status == "queued"]
    for i, take_id in enumerate(todo, 1):
        console.rule(f"{i}/{len(todo)}  {take_id}")
        with _progress() as report:
            t = _render(take_id, report)
        _done(t, False)


@app.command("takes")
def list_takes(kept: Annotated[bool, typer.Option("--kept", help="Only kept takes.")] = False) -> None:
    """The contact sheet, newest first."""
    table = Table(box=None)
    for col in ("", "take", "status", "clip", "chain"):
        table.add_column(col)
    for t in lab.takes():
        if kept and not t.kept:
            continue
        table.add_row("★" if t.kept else "", t.id, t.status, Path(t.recipe.clip).name, t.recipe.text())
    console.print(table)


@app.command()
def keep(take_id: str, off: Annotated[bool, typer.Option("--off", help="Unkeep.")] = False) -> None:
    """Keep a take (★)."""
    lab.keep(take_id, not off)


@app.command()
def more(take_id: str, count: Annotated[int, typer.Option("--count", min=1, max=12)] = 4,
         render: Annotated[bool, typer.Option("--render/--no-render")] = True) -> None:
    """More like this take: same chain, new seeds."""
    made = lab.more(take_id, count)
    if render:
        work([t.id for t in made])


@app.command()
def vary(take_id: str, step: Annotated[Optional[int], typer.Option("--step", help="Which step (from 0).")] = None,
         count: Annotated[int, typer.Option("--count", min=1, max=12)] = 4,
         render: Annotated[bool, typer.Option("--render/--no-render")] = True) -> None:
    """Same chain and seeds, the settings of one step drawn again."""
    made = lab.vary(take_id, step, count)
    if render:
        work([t.id for t in made])


@app.command()
def final(take_id: str) -> None:
    """Render a take at full quality into renders/ (it is kept)."""
    with _progress() as report:
        t = _render(take_id, report, final=True)
    _done(t, True)


@app.command()
def cache(clear: Annotated[bool, typer.Option("--clear", help="Delete it all (it is disposable).")] = False) -> None:
    """Size of the cache."""
    if clear:
        chain.clear_cache()
    console.print(f"cache: {chain.cache_size() / 1e9:.2f} GB in {paths.CACHE}")


@app.command()
def serve(port: Annotated[int, typer.Option("--port")] = 8765,
          follow_parent: Annotated[bool, typer.Option("--follow-parent", help="Stop when the process that started it is gone (the app).")] = False) -> None:
    """The worker the app talks to (JSON over HTTP on localhost)."""
    from core.server import serve as start

    start(port, follow_parent)


# ── progress ──────────────────────────────────────────────────────────────────────────────────────────────


class _progress:
    def __enter__(self):
        from rich.progress import BarColumn, Progress, TextColumn

        self.p = Progress(TextColumn("{task.description:<28}"), BarColumn(), TextColumn("{task.percentage:>3.0f}%"),
                          console=console, transient=True)
        self.p.start()
        self.task = self.p.add_task("", total=1.0)

        def report(step: int, fraction: float, label: str) -> None:
            self.p.update(self.task, description=f"{step + 1}. {label}" if step >= 0 else label, completed=fraction)

        return report

    def __exit__(self, *exc):
        self.p.stop()


def _render(take_id: str, report, final: bool = False) -> lab.Take:
    """Render in this thread (so a SIGTERM unwinds it cleanly); show the take's progress from another."""
    import threading

    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(0.3):
            try:
                pr = lab.get(take_id).progress
                if pr:
                    report(pr["step"], pr["fraction"], pr["label"])
            except (ValueError, KeyError, json.JSONDecodeError):
                pass

    threading.Thread(target=watch, daemon=True).start()
    try:
        return (lab.render_final if final else lab.render_draft)(take_id)
    finally:
        stop.set()


def _done(t: lab.Take, final: bool) -> None:
    status = t.final_status if final else t.status
    if status == "done":
        console.print(f"[green]done[/] {t.final if final else t.video}  [dim]{t.seconds or ''}s[/]")
    else:
        console.print(f"[red]{status}[/] {t.error or ''}")


def main() -> None:
    import signal
    import sys

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a cancel from the app: unwind, leave no half file
    app()


if __name__ == "__main__":
    main()
