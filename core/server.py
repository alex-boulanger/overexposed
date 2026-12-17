"""The worker the app talks to: JSON over HTTP on 127.0.0.1, plus the media files (with byte ranges, for <video>).

One render at a time, in a child process (`ovx work` / `ovx final`), so a cancel is a kill and a crash in a model
never takes the worker down. Imports, cuts and proposals run in a thread.
"""

from __future__ import annotations

import json
import mimetypes
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from core import version, chain, lab, paths, sources
from core.packs import load, nodes
from core.presets import presets


DRAFTS = 3  # drafts rendered at once: 4 looks took 83 s one by one, 36 s four at a time (M1 Max)
FINALS = 1


VERSION = version.build()


class Worker:
    """Renders queued takes, drafts first, oldest first; several drafts at once, one final at a time."""

    def __init__(self) -> None:
        self.procs: dict[str, tuple[subprocess.Popen | None, bool]] = {}  # take id → (process, final)
        self.cancelling: set[str] = set()
        self.jobs: list[dict] = []  # imports: {id, source, status, message, clips}
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    @property
    def running(self) -> list[str]:
        with self.lock:
            return list(self.procs)

    def _next(self) -> tuple[str, bool] | None:
        with self.lock:
            busy = set(self.procs)
            drafts = sum(not f for _, f in self.procs.values())
            finals = sum(f for _, f in self.procs.values())
        ts = sorted(lab.takes(), key=lambda t: t.created)
        if drafts < DRAFTS:
            for t in ts:
                if t.status == "queued" and t.id not in busy:
                    return t.id, False
        if finals < FINALS:
            for t in ts:
                if t.final_status == "queued" and t.id not in busy:
                    return t.id, True
        return None

    def _loop(self) -> None:
        for t in lab.takes():  # a worker that died mid-render left these running
            if t.status == "running":
                t.status = "queued"
                t.save()
            if t.final_status == "running":
                t.final_status = "queued"
                t.save()
        while True:
            nxt = self._next()
            if nxt is None:
                time.sleep(0.4)
                continue
            take_id, final = nxt
            with self.lock:
                self.procs[take_id] = (None, final)
            threading.Thread(target=self._render, args=(take_id, final), daemon=True).start()

    def _render(self, take_id: str, final: bool) -> None:
        cmd = [sys.executable, "-m", "core.cli", "final" if final else "work", take_id]
        log = paths.TAKES / f"{take_id}.log"
        try:
            with log.open("a") as fh:
                with self.lock:
                    proc = subprocess.Popen(cmd, cwd=paths.ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                            start_new_session=True)
                    self.procs[take_id] = (proc, final)
                code = proc.wait()
        finally:
            with self.lock:
                self.procs.pop(take_id, None)
                cancelled = take_id in self.cancelling
                self.cancelling.discard(take_id)
        try:
            t = lab.get(take_id)
        except ValueError:  # forgotten meanwhile
            return
        (paths.TAKES / f"{take_id}.peek.jpg").unlink(missing_ok=True)
        if cancelled:  # its ffmpeg may have died first and called it a failure: it was a cancel
            if final:
                t.final_status = "cancelled"
            else:
                t.status = "cancelled"
            t.error, t.progress = None, {}
            t.save()
        elif code != 0:  # killed or crashed: say so on the take
            if final and t.final_status in ("queued", "running"):
                t.final_status = "cancelled" if code < 0 else "failed"
            elif not final and t.status in ("queued", "running"):
                t.status = "cancelled" if code < 0 else "failed"
            t.error = t.error or ("" if code < 0 else f"the render stopped (exit {code}), see {log.name}")
            t.progress = {}
            t.save()

    def cancel(self, take_id: str) -> None:
        with self.lock:
            proc = self.procs.get(take_id, (None, False))[0]
            if proc is not None:
                self.cancelling.add(take_id)
                os.killpg(proc.pid, signal.SIGTERM)
                return
        t = lab.get(take_id)
        if t.status == "queued":
            t.status = "cancelled"
        if t.final_status == "queued":
            t.final_status = "cancelled"
        t.save()

    def stop_all(self) -> None:
        with self.lock:
            for proc, _ in self.procs.values():
                if proc is not None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass

    def fetch(self, body: dict) -> dict:
        job = {"id": lab.new_id(), "source": body["source"], "status": "running", "message": "starting", "clips": []}
        self.jobs.insert(0, job)

        def go() -> None:
            try:
                src = sources.fetch(body["source"], report=lambda m: job.update(message=m))
                clips = sources.cut(src, body.get("cut", "harvest"), parts=int(body.get("parts", 4)),
                                    count=int(body.get("count", 5)), length=float(body.get("length", 15)),
                                    report=lambda m: job.update(message=m))
                job.update(status="done", message=f"{len(clips)} clips", clips=[str(c) for c in clips],
                           name=src.stem)
            except Exception as err:
                job.update(status="failed", message=f"{type(err).__name__}: {err}")

        threading.Thread(target=go, daemon=True).start()
        return job


WORKER: Worker | None = None


def state() -> dict:
    load()
    takes = lab.takes()
    return {
        "home": str(paths.HOME),
        "sources": sources.sources(),
        "takes": [t.to_json() for t in takes],
        "nodes": [n.to_json() for n in nodes()],
        "presets": [{"key": p.key, "about": p.about, "chain": [s["node"] for s in p.chain]} for p in presets()],
        "families": list(lab.FAMILIES),
        "packs": load(),
        "jobs": WORKER.jobs[:10] if WORKER else [],
        "running": WORKER.running if WORKER else [],
        "version": VERSION,
        "queued": sum(t.status == "queued" or t.final_status == "queued" for t in takes),
        "cache_bytes": chain.cache_size(),
        "renders": len([p for p in paths.RENDERS.glob("*.mp4")]),
    }


ROUTES = {
    "propose": lambda b: [t.to_json() for t in lab.propose(b["clips"], int(b.get("count", 6)), b.get("family", "all"),
                                                           b.get("seed"), b.get("ratio", "9:16"))],
    "more": lambda b: [t.to_json() for t in lab.more(b["id"], int(b.get("count", 4)))],
    "vary": lambda b: [t.to_json() for t in lab.vary(b["id"], b.get("step"), int(b.get("count", 4)))],
    "edit": lambda b: lab.edit(b["id"], b["recipe"]).to_json(),
    "keep": lambda b: lab.keep(b["id"], bool(b.get("kept", True))).to_json(),
    "forget": lambda b: lab.forget(b["id"]),
    "final": lambda b: _queue_final(b["id"]),
    "retry": lambda b: _retry(b["id"]),
    "cancel": lambda b: WORKER.cancel(b["id"]),
    "get": lambda b: WORKER.fetch(b),
    "clear-cache": lambda b: chain.clear_cache(),
    "reveal": lambda b: subprocess.run(["open", "-R", _inside(b["path"])], check=False) and None,
}


def _queue_final(take_id: str) -> dict:
    t = lab.get(take_id)
    t.final_status, t.kept = "queued", True
    t.save()
    return t.to_json()


def _retry(take_id: str) -> dict:
    t = lab.get(take_id)
    t.status, t.error = "queued", None
    t.save()
    return t.to_json()


def _inside(path: str) -> str:
    p = Path(path).resolve()
    if not p.is_relative_to(paths.HOME.resolve()):
        raise PermissionError("only files under the overexposed folder")
    return str(p)


def _thumb(video: Path) -> Path:
    """A small jpg of a video, a second in, made once (in the cache: disposable)."""
    from core.lib.media import ffmpeg

    st = video.stat()
    key = chain._key("thumb", str(video), st.st_mtime, st.st_size)
    out = paths.CACHE / "thumbs" / f"{key}.jpg"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(f".{out.name}.part.jpg")
        try:
            ffmpeg("-ss", "1", "-i", str(video), "-frames:v", "1", "-vf", "scale=240:-2", str(part))
        except Exception:
            ffmpeg("-i", str(video), "-frames:v", "1", "-vf", "scale=240:-2", str(part))
        part.rename(out)
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # quiet
        pass

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "content-type, range")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, data, code: int = 200) -> None:
        body = json.dumps(data, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path == "/api/state":
                return self._json(state())
            if url.path == "/thumb":
                return self._file(_thumb(Path(_inside(parse_qs(url.query)["path"][0]))))
            if url.path == "/media":
                return self._file(Path(_inside(parse_qs(url.query)["path"][0])))
            self._json({"error": "not found"}, 404)
        except Exception as err:
            self._json({"error": f"{type(err).__name__}: {err}"}, 400)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        name = url.path.removeprefix("/api/")
        if name not in ROUTES:
            return self._json({"error": f"unknown action {name}"}, 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            self._json({"ok": True, "result": ROUTES[name](body)})
        except Exception as err:
            traceback.print_exc()
            self._json({"error": f"{type(err).__name__}: {err}"}, 400)

    def _file(self, path: Path) -> None:
        """A file, with byte ranges (WebKit's <video> needs them to play and seek)."""
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].partition("-")
            start = int(a) if a else max(0, size - int(b))
            end = int(b) if a and b else end
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        self._cors()
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0 and (chunk := f.read(min(1 << 20, left))):
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass


def _follow(parent: int) -> None:
    """Started by the app: stop when the app is gone, even if it crashed (and take its renders along)."""
    while os.getppid() == parent:
        time.sleep(1)
    if WORKER:
        WORKER.stop_all()
    os._exit(0)


def serve(port: int = 8765, follow_parent: bool = False) -> None:
    global WORKER
    if follow_parent:
        threading.Thread(target=_follow, args=(os.getppid(),), daemon=True).start()
    paths.ensure()
    load()
    WORKER = Worker()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"overexposed worker on http://127.0.0.1:{port}  ·  {paths.HOME}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
