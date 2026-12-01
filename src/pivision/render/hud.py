"""HUD maximalism: draw every observation.

Two outputs per frame:
- base(): the image + additive colour layers (mask fill, edges, flow field). Gets the full glitch.
- hud():  vectors/text/panels as a premultiplied BGR + alpha layer. Rendered from clean data,
          composited on top of the glitched base (optionally lightly glitched itself).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import cv2
import numpy as np

from pivision.analyze.base import FrameCtx, Obs
from pivision.render import draw
from pivision.render.palette import SCHEMES, Scheme

# COCO-17 skeleton
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
            (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]


@dataclass
class Minimap:
    thumb: np.ndarray  # small BGR image of the source
    src_size: tuple[int, int]
    crop: tuple[int, int, int, int]  # x, y, w, h in source px


def timecode(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:06.3f}"


class Renderer:
    def __init__(self, out_size: tuple[int, int], scheme: str = "debug") -> None:
        self.w, self.h = out_size
        self.u = self.w / 1080  # ui scale
        self.pal: Scheme = SCHEMES[scheme]
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=40))
        self.last_seen: dict[int, int] = {}
        self.log: deque[tuple[str, tuple[int, int, int]]] = deque(maxlen=64)

    # sizes
    def fs(self, k: float = 1.0) -> float:
        return 1.15 * self.u * k

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.u)))

    def base(self, frame: np.ndarray, results: dict[str, list[Obs]], ctx: FrameCtx) -> np.ndarray:
        glow = np.zeros_like(frame)
        self._edges(glow, results.get("edges", []))
        self._flow_field(glow, results.get("flow", []), ctx)
        self._masks(glow, results.get("yolo", []))
        return cv2.add(frame, glow)

    def hud(
        self, results: dict[str, list[Obs]], ctx: FrameCtx,
        timings: dict[str, float], errors: dict[str, str], minimap: Minimap | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """→ (premultiplied BGR, alpha uint8). Drawn on black and on white; the difference is the matte."""
        self._update(results, ctx, errors)
        on_black = np.zeros((self.h, self.w, 3), np.uint8)
        on_white = np.full((self.h, self.w, 3), 255, np.uint8)
        for canvas in (on_black, on_white):
            self._draw_hud(canvas, results, ctx, timings, minimap)
        diff = (on_white.astype(np.int16) - on_black).mean(axis=2)
        alpha = np.clip(255 - diff, 0, 255).astype(np.uint8)
        return on_black, alpha

    def __call__(
        self, frame: np.ndarray, results: dict[str, list[Obs]], ctx: FrameCtx,
        timings: dict[str, float], errors: dict[str, str], minimap: Minimap | None = None,
    ) -> np.ndarray:
        """Flat render (base + HUD composited), no glitch in between."""
        color, alpha = self.hud(results, ctx, timings, errors, minimap)
        return composite(self.base(frame, results, ctx), color, alpha)

    def _update(self, results: dict[str, list[Obs]], ctx: FrameCtx, errors: dict[str, str]) -> None:
        """All state changes happen here, once per frame (drawing is pure: it runs twice)."""
        self._events(results, ctx, errors)  # before tracks are marked as seen
        for o in results.get("yolo", []):
            if o.track_id is not None:
                x1, y1, x2, y2 = o.box
                self.trails[o.track_id].append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
                self.last_seen[o.track_id] = ctx.idx
        self._error_pos = {
            name: (int(ctx.rng.integers(0, max(1, self.w - self.px(500)))),
                   int(ctx.rng.integers(self.px(200), max(self.px(201), self.h - self.px(200)))))
            for name in errors
        }
        self._errors_now = errors

    def _draw_hud(self, img: np.ndarray, results: dict[str, list[Obs]], ctx: FrameCtx,
                  timings: dict[str, float], minimap: Minimap | None) -> None:
        get = lambda name: results.get(name, [])  # noqa: E731
        self._lines(img, get("lines"))
        self._orb(img, get("orb"), ctx)
        self._corners(img, get("corners"), ctx)
        self._flow_arrows(img, get("flow"), ctx)
        self._boxes(img, get("yolo"), ctx)
        self._skeletons(img, get("pose"), ctx)

        self._stats_panel(img, results, ctx, timings)
        self._palette(img, get("palette"))
        self._histogram(img, get("stats"))
        if minimap is not None:
            self._minimap(img, minimap)
        self._ticker(img, ctx)
        self._errors(img)

    # ── additive layers ────────────────────────────────────────────────
    def _edges(self, glow: np.ndarray, obs: list[Obs]) -> None:
        for o in obs:
            m = cv2.resize(o.data["mask"], (self.w, self.h), interpolation=cv2.INTER_NEAREST)
            glow[m > 0] = [int(c * 0.5) for c in self.pal.dim]

    def _flow_field(self, glow: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        if ctx.density < 0.8:
            return
        for o in obs:
            f = o.data["field"]
            mag, ang = cv2.cartToPolar(f[..., 0], f[..., 1])
            hsv = np.zeros((*f.shape[:2], 3), np.uint8)
            hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
            hsv[..., 1] = 255
            hsv[..., 2] = np.clip(mag * 40 * min(ctx.density, 2), 0, 160).astype(np.uint8)
            rgb = cv2.resize(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            cv2.add(glow, rgb, dst=glow)

    def _masks(self, glow: np.ndarray, obs: list[Obs]) -> None:
        for o in obs:
            if o.points is not None:
                c = self.pal.label(o.label)
                cv2.fillPoly(glow, [o.points.astype(np.int32)], tuple(int(v * 0.35) for v in c))

    # ── vector overlays ────────────────────────────────────────────────
    def _lines(self, img: np.ndarray, obs: list[Obs]) -> None:
        for o in obs:
            for x1, y1, x2, y2 in o.points.astype(int):
                cv2.line(img, (x1, y1), (x2, y2), self.pal.warn, 1, cv2.LINE_AA)
                for x, y in ((x1, y1), (x2, y2)):
                    cv2.rectangle(img, (x - 2, y - 2), (x + 2, y + 2), self.pal.warn, -1)

    def _orb(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        for o in obs:
            for x, y, size, angle, _ in o.points:
                r = max(2, int(size / 2))
                c = self.pal.hue(angle / 360)
                cv2.circle(img, (int(x), int(y)), r, c, 1, cv2.LINE_AA)
                a = np.deg2rad(angle)
                cv2.line(img, (int(x), int(y)), (int(x + r * np.cos(a)), int(y + r * np.sin(a))), c, 1, cv2.LINE_AA)

    def _corners(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        every = max(1, int(12 / max(ctx.density, 0.1)))
        for o in obs:
            for i, (x, y) in enumerate(o.points):
                draw.cross(img, x, y, self.px(5), self.pal.fg)
                if i % every == 0:
                    draw.text(img, f"{x:.0f},{y:.0f}", (int(x) + self.px(6), int(y) - self.px(4)), self.pal.fg, self.fs(0.7))

    def _flow_arrows(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        step = max(self.px(14), int(self.px(54) / max(ctx.density, 0.1)))
        for o in obs:
            f, k = o.data["field"], o.data["factor"]
            fh, fw = f.shape[:2]
            for y in range(step // 2, self.h, step):
                for x in range(step // 2, self.w, step):
                    dx, dy = f[min(fh - 1, int(y / k)), min(fw - 1, int(x / k))] * k
                    mag = float(np.hypot(dx, dy))
                    if mag < 0.6 * self.u:
                        cv2.circle(img, (x, y), 1, self.pal.dim, -1)
                        continue
                    gain = 3.0
                    c = self.pal.hue(np.arctan2(dy, dx) / (2 * np.pi))
                    cv2.arrowedLine(img, (x, y), (int(x + dx * gain), int(y + dy * gain)), c, 1, cv2.LINE_AA, tipLength=0.3)

    def _boxes(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        t = self.px(3)
        area_total = self.w * self.h
        for o in obs:
            x1, y1, x2, y2 = o.box
            c = self.pal.label(o.label)
            draw.bracket(img, x1, y1, x2, y2, c, t)
            if o.points is not None:
                cv2.polylines(img, [o.points.astype(np.int32)], True, c, 1, cv2.LINE_AA)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            draw.cross(img, cx, cy, self.px(8), c)

            head = f"{o.label.upper()} {o.conf:.2f}" + (f" #{o.track_id:04d}" if o.track_id is not None else "")
            _, hh = draw.text(img, head, (int(x1), int(y1) - self.px(6)), (0, 0, 0), self.fs(1.1), bg=c, thick=self.px(1))
            if ctx.density >= 1.0:
                area = (x2 - x1) * (y2 - y1)
                lines = [
                    f"conf={o.conf:.6f}",
                    f"xyxy=[{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}]",
                    f"area={area:.0f}px2 ({100 * area / area_total:.2f}%)",
                ]
                for i, line in enumerate(lines):
                    draw.text(img, line, (int(x1) + self.px(4), int(y1) + self.px(16) * (i + 1)), c, self.fs(0.8))

            if o.track_id is not None:
                trail = self.trails[o.track_id]
                if len(trail) > 1:
                    cv2.polylines(img, [np.array(trail, np.int32)], False, c, self.px(2), cv2.LINE_AA)

    def _skeletons(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        kconf = 0.5 - 0.45 * ctx.hallucination
        for o in obs:
            k = o.points
            for a, b in SKELETON:
                if k[a, 2] > kconf and k[b, 2] > kconf:
                    cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])), self.pal.accent, self.px(3), cv2.LINE_AA)
            for i, (x, y, cf) in enumerate(k):
                if cf > kconf:
                    cv2.circle(img, (int(x), int(y)), self.px(5), self.pal.fg, -1, cv2.LINE_AA)
                    cv2.circle(img, (int(x), int(y)), self.px(9), self.pal.accent, 1, cv2.LINE_AA)
                    if ctx.density >= 1.2:
                        draw.text(img, f"k{i}:{cf:.2f}", (int(x) + self.px(10), int(y)), self.pal.fg, self.fs(0.7))

    # ── chrome / panels ────────────────────────────────────────────────
    def _stats_panel(self, img: np.ndarray, results: dict[str, list[Obs]], ctx: FrameCtx, timings: dict[str, float]) -> None:
        objs = results.get("yolo", [])
        st = results.get("stats", [Obs("stats")])[0].data if results.get("stats") else {}
        fl = results.get("flow", [Obs("flow")])[0].data if results.get("flow") else {}
        nfeat = sum(len(o.points) for k in ("corners", "orb") for o in results.get(k, []) if o.points is not None)
        rows = [
            ("FRAME", f"{ctx.idx:05d}/{ctx.n_frames:05d}"),
            ("TIME", timecode(ctx.t)),
            ("FPS", f"{ctx.fps:.3f}"),
            ("RES", f"{self.w}x{self.h}"),
            ("OBJECTS", str(len(objs))),
            ("PERSONS", str(sum(o.label == "person" for o in objs))),
            ("FEATURES", str(nfeat)),
        ]
        if st:
            rows += [("LUMA", f"{st['luma']:.4f}"), ("CONTRAST", f"{st['contrast']:.4f}"),
                     ("ENTROPY", f"{st['entropy']:.3f} bit"), ("SHARPNESS", f"{st['sharpness']:.1f}"),
                     ("COLORFUL", f"{st['colorfulness']:.2f}")]
        if fl:
            rows += [("FLOW.MEAN", f"{fl['mean_px']:.3f}px"), ("FLOW.MAX", f"{fl['max_px']:.2f}px")]
        rows += [("DENSITY", f"{ctx.density:.2f}"), ("HALLUC", f"{ctx.hallucination:.2f}")]
        rows += [(f"t.{k}", f"{v:6.1f}ms") for k, v in timings.items()]

        lh = self.px(19)
        x, y = self.px(36), self.px(100)
        draw.panel(img, x - self.px(10), y - self.px(22), self.px(330), lh * len(rows) + self.px(20), self.pal.bg)
        for i, (k, v) in enumerate(rows):
            yy = y + i * lh
            draw.text(img, k, (x, yy), self.pal.dim, self.fs(1.0))
            draw.text(img, v, (x + self.px(130), yy), self.pal.fg, self.fs(1.0))

    def _palette(self, img: np.ndarray, obs: list[Obs]) -> None:
        for o in obs:
            sw, sh = self.px(46), self.px(30)
            x, y = self.w - self.px(36) - sw, self.px(420)
            for col, share in zip(o.data["colors"], o.data["share"]):
                bgr = tuple(int(v) for v in col)
                cv2.rectangle(img, (x, y), (x + sw, y + sh), bgr, -1)
                cv2.rectangle(img, (x, y), (x + sw, y + sh), self.pal.fg, 1)
                hexs = f"#{bgr[2]:02X}{bgr[1]:02X}{bgr[0]:02X}"
                draw.text(img, f"{hexs} {100 * share:4.1f}%", (x - self.px(150), y + self.px(20)), self.pal.fg, self.fs(0.95), bg=self.pal.bg)
                y += sh + self.px(6)

    def _histogram(self, img: np.ndarray, obs: list[Obs]) -> None:
        for o in obs:
            hist = o.data["hist"]
            w, h = self.px(260), self.px(90)
            x0, y0 = self.w - self.px(36) - w, self.h - self.px(80)
            draw.panel(img, x0, y0 - h, w, h, self.pal.bg)
            xs = np.linspace(x0, x0 + w, hist.shape[1]).astype(np.int32)
            for ch, col in zip(hist, ((255, 80, 80), (80, 255, 80), (80, 80, 255))):
                pts = np.stack([xs, (y0 - ch * h).astype(np.int32)], axis=1)
                cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA)
            draw.text(img, "HIST.BGR", (x0, y0 - h - self.px(6)), self.pal.dim, self.fs(0.8))

    def _minimap(self, img: np.ndarray, mm: Minimap) -> None:
        sw, sh = mm.src_size
        w = self.px(240)
        h = max(1, int(w * sh / sw))
        x, y = self.w - self.px(36) - w, self.px(90)
        img[y : y + h, x : x + w] = cv2.resize(mm.thumb, (w, h), interpolation=cv2.INTER_AREA)
        cx, cy, cw, ch = mm.crop
        k = w / sw
        cv2.rectangle(img, (x + int(cx * k), y + int(cy * k)), (x + int((cx + cw) * k), y + int((cy + ch) * k)), self.pal.err, self.px(2))
        cv2.rectangle(img, (x, y), (x + w, y + h), self.pal.fg, 1)
        draw.text(img, f"SRC {sw}x{sh} CROP {cw}x{ch}+{cx}+{cy}", (x, y + h + self.px(16)), self.pal.fg, self.fs(0.8))

    # ── event log ──────────────────────────────────────────────────────
    def _events(self, results: dict[str, list[Obs]], ctx: FrameCtx, errors: dict[str, str]) -> None:
        tc = timecode(ctx.t)
        for o in results.get("yolo", []):
            if o.track_id is not None and o.track_id not in self.last_seen:
                self.log.append((f"[{tc}] +TRACK #{o.track_id:04d} {o.label} conf={o.conf:.3f}", self.pal.label(o.label)))
        if ctx.idx % max(1, int(ctx.fps / 2)) == 0:
            n = len(results.get("yolo", []))
            flow = results.get("flow")
            mean = f" flow={flow[0].data['mean_px']:.3f}px" if flow else ""
            self.log.append((f"[{tc}] SCAN frame={ctx.idx} objects={n}{mean}", self.pal.dim))
        for name, msg in errors.items():
            self.log.append((f"[{tc}] ERR {name}: {msg}", self.pal.err))
        # forget stale tracks
        for tid in [t for t, last in self.last_seen.items() if ctx.idx - last > 90]:
            self.last_seen.pop(tid, None)
            self.trails.pop(tid, None)

    def _ticker(self, img: np.ndarray, ctx: FrameCtx) -> None:
        n = max(3, int(9 * ctx.density))
        lines = list(self.log)[-n:]
        lh = self.px(19)
        x, y = self.px(36), self.h - self.px(60) - lh * (len(lines) - 1)
        draw.panel(img, x - self.px(10), y - self.px(20), self.px(640), lh * len(lines) + self.px(12), self.pal.bg)
        for i, (line, col) in enumerate(lines):
            draw.text(img, line, (x, y + i * lh), col, self.fs(0.95))

    def _errors(self, img: np.ndarray) -> None:
        for name, msg in self._errors_now.items():
            x, y = self._error_pos[name]
            draw.text(img, f" ERROR: {name} -> {msg[:60]} ", (x, y), (255, 255, 255), self.fs(1.4), bg=self.pal.err, thick=self.px(2), pad=self.px(8))


def composite(base: np.ndarray, color: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Premultiplied over: base·(1−a) + color."""
    inv = cv2.merge([255 - alpha] * 3)
    return cv2.add(cv2.multiply(base, inv, scale=1 / 255), color)
