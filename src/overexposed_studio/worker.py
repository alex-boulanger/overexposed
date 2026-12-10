"""JSON in, newline-delimited progress and result events out."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from shared.media import MediaError

from overexposed_studio.graph import Job
from overexposed_studio.render import render, source_info


def emit(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}, default=str), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["probe", "render"])
    parser.add_argument("path", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "probe":
            if args.path is None:
                raise ValueError("Choose a source clip.")
            emit("result", **asdict(source_info(args.path)))
        else:
            job = Job.model_validate_json(sys.stdin.buffer.read())
            running: dict[str, str | None] = {"node": None}
            timings: dict[str, float] = {}

            def timing(node: str | None, ms: float | None) -> None:
                if ms is None:
                    running["node"] = node
                else:
                    timings[node] = round(ms, 1)

            render(
                job,
                lambda stage, fraction: emit("progress", stage=stage, fraction=fraction, node=running["node"], timings=timings),
                timing,
            )
            emit("result", path=job.output)
        return 0
    except (MediaError, ValueError, OSError) as exc:
        emit("error", message=str(exc))
    except Exception as exc:
        traceback.print_exc()
        emit("error", message=f"Render failed: {exc or type(exc).__name__}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
