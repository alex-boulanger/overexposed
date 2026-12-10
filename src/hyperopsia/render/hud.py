"""HUD maximalism: draw every observation.

Two outputs per frame:
- base(): the image + additive colour layers (mask fill, edges, flow field). Gets the full glitch.
- hud():  vectors/text/panels as a premultiplied BGR + alpha layer. Rendered from clean data,
          composited on top of the glitched base (optionally lightly glitched itself).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from typing import Callable

import cv2
import numpy as np

from hyperopsia.analyze.base import FrameCtx, Obs
from hyperopsia.render import draw
from hyperopsia.render.layout import Layout, fixed
from hyperopsia.render.palette import SCHEMES, Scheme

Panel = tuple[int, int, Callable[[np.ndarray, int, int], None]]  # (w, h, paint(img, x, y)): measured, then placed
SIDE = 0.4  # panels end within this share of the width from their side: the middle fifth (the action) stays clear
WIDEST_PANEL = 380  # px at scale 1 (the ticker)

# COCO-17 skeleton
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
            (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
JOINTS = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
FACE_LANDMARKS = ("r_eye", "l_eye", "nose", "r_mouth", "l_mouth")


@dataclass
class Minimap:
    thumb: np.ndarray  # small BGR image of the source
    src_size: tuple[int, int]
    crop: tuple[int, int, int, int]  # x, y, w, h in source px


FLOW_TAU = 0.6  # s: memory of the flow-field colour layer (shorter = more flicker)


def timecode(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:06.3f}"


class Renderer:
    def __init__(self, out_size: tuple[int, int], scheme: str | None = "debug", rng: np.random.Generator | None = None,
                 layout: Layout | None = None, reserve: tuple[float, float, float, float] | None = None) -> None:
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.w, self.h = out_size
        self.u = min(self.w, self.h) / 1080  # ui scale: short side
        self.lay = layout or fixed(scheme)
        self.floor = self.h
        # another tool's HUD lives in this box (x0, y0, x1, y1 px): hyperopsia draws nothing there, panels go around
        self.box = None if reserve is None else (int(reserve[0] * self.w), int(reserve[1] * self.h),
                                                 int((reserve[0] + reserve[2]) * self.w), int((reserve[1] + reserve[3]) * self.h))
        self.pal: Scheme = SCHEMES[self.lay.scheme].rotated(self.lay.hue)
        self.font = self.lay.cv_font
        probe = "ABCDEFGH0123456789"  # every font is sized to Hershey plain's width: the panels keep fitting
        self.fnorm = cv2.getTextSize(probe, cv2.FONT_HERSHEY_PLAIN, 1, 1)[0][0] / cv2.getTextSize(probe, self.font, 1, 1)[0][0]
        self.reserved: dict[str, int] = {}  # tallest each panel has been: stacks don't jitter
        used = list(self.lay.slots.values())
        self.timecode_at = min(("tl", "tr", "bl", "br"), key=used.count)  # the emptiest corner
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=40))
        self.last_seen: dict[int, int] = {}
        self.log: deque[tuple[str, tuple[int, int, int]]] = deque(maxlen=64)
        self.seen_labels: set[str] = set()
        self.scene: str | None = None
        self.n_faces = 0
        self.flow_avg: np.ndarray | None = None  # temporally smoothed flow field (noise cancels, motion stays)
        self.track_label: dict[int, str] = {}  # a track keeps the colour of the label it was first seen with

    # sizes
    def fs(self, k: float = 1.0) -> float:
        return 1.15 * self.u * k * self.lay.scale * self.fnorm

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.u)))

    @property
    def ps(self) -> float:
        """Panel scale: the layout's, capped so no panel reaches into the middle of the frame."""
        return min(self.lay.scale, self.widest / (WIDEST_PANEL * self.u))

    @property
    def widest(self) -> float:
        """px a panel may span: from the margin to SIDE of the width."""
        return SIDE * self.w - self.px(self.lay.margin)

    def pk(self, v: float) -> int:
        """Panel px."""
        return self.px(v * self.ps)

    def fp(self, k: float = 1.0) -> float:
        """Panel text size."""
        return self.fs(k) * self.ps / self.lay.scale

    def t(self, img: np.ndarray, s: str, org: tuple[int, int], color, scale: float, **kw) -> tuple[int, int]:
        return draw.text(img, s, org, color, scale, font=self.font, **kw)

    def tw(self, s: str, scale: float) -> int:
        return cv2.getTextSize(s, self.font, scale, 1)[0][0]

    def case(self, s: str) -> str:
        return s.upper() if self.lay.upper else s.lower()

    def tag(self, o: Obs) -> str:
        """An object's label in this layout's format (all real: class, confidence, track id)."""
        tid, conf = o.track_id, o.conf
        return {
            "upper": f"{o.label.upper()} {conf:.2f}" + (f" #{tid:04d}" if tid is not None else ""),
            "lower": f"{o.label.lower()} {conf:.0%}",
            "hash": (f"#{tid} " if tid is not None else "") + f"{o.label.upper()} {conf:.3f}",
            "hex": (f"0x{tid:04X} " if tid is not None else "") + f"{o.label[:4].upper()} {conf * 100:.0f}%",
        }[self.lay.label]

    def above(self, results: dict[str, list[Obs]]) -> dict[str, list[Obs]]:
        """With a reserved box: what was seen there is another tool's overlay, not the scene."""
        if self.box is None:
            return results
        x0, y0, x1, y1 = self.box
        inside = lambda x, y: (x0 <= x) & (x < x1) & (y0 <= y) & (y < y1)  # noqa: E731
        out = {}
        for k, obs in results.items():
            keep = []
            for o in obs:
                if o.box is not None:
                    if inside((o.box[0] + o.box[2]) / 2, (o.box[1] + o.box[3]) / 2):
                        continue
                elif o.points is not None and o.points.ndim == 2 and k in ("corners", "orb", "lines"):
                    pts = o.points
                    gone = inside(pts[:, 0], pts[:, 1])
                    if k == "lines":
                        gone = gone | inside(pts[:, 2], pts[:, 3])
                    o = replace(o, points=pts[~gone])
                if "matches" in o.data:
                    o = replace(o, data={**o.data, "matches": [m for m in o.data["matches"] if not inside(m[2], m[3])]})
                keep.append(o)
            out[k] = keep
        return out

    def _clear_box(self, img: np.ndarray, value: int) -> None:
        if self.box is not None:
            x0, y0, x1, y1 = self.box
            img[y0:y1, x0:x1] = value

    def base(self, frame: np.ndarray, results: dict[str, list[Obs]], ctx: FrameCtx) -> np.ndarray:
        results = self.above(results)
        glow = np.zeros_like(frame)
        self._edges(glow, results.get("edges", []))
        self._flow_field(glow, results.get("flow", []), ctx)
        self._masks(glow, results.get("yolo", []))
        self._clear_box(glow, 0)
        return cv2.add(frame, glow)

    def hud(
        self, results: dict[str, list[Obs]], ctx: FrameCtx,
        timings: dict[str, float], errors: dict[str, str], minimap: Minimap | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """→ (premultiplied BGR, alpha uint8). Drawn on black and on white; the difference is the matte."""
        results = self.above(results)
        self._update(results, ctx, errors)
        on_black = np.zeros((self.h, self.w, 3), np.uint8)
        on_white = np.full((self.h, self.w, 3), 255, np.uint8)
        for canvas in (on_black, on_white):
            self._draw_hud(canvas, results, ctx, timings, minimap)
        self._clear_box(on_black, 0)  # nothing spills into the reserved box
        self._clear_box(on_white, 255)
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
            name: (int(self.rng.integers(0, max(1, self.w - self.px(500)))),
                   int(self.rng.integers(self.px(200), max(self.px(201), self.h - self.px(200)))))
            for name in errors
        }
        self._errors_now = errors

    def _draw_hud(self, img: np.ndarray, results: dict[str, list[Obs]], ctx: FrameCtx,
                  timings: dict[str, float], minimap: Minimap | None) -> None:
        get = lambda name: results.get(name, [])  # noqa: E731
        self._lines(img, get("lines"))
        self._orb(img, get("orb"), ctx)
        self._corners(img, get("corners"), ctx)
        if self.lay.motion_arrows:
            self._flow_arrows(img, get("flow"), ctx)
        self._yoloe(img, get("yoloe"), ctx)
        self._boxes(img, get("yolo"), ctx)
        self._box_labels(img, get("cls"), ctx)
        self._faces(img, get("faces"), ctx)
        self._skeletons(img, get("pose"), ctx)

        self._chrome(img, results, ctx)
        panels = {
            "stats": lambda: self._stats_panel(results, ctx, timings),
            "minimap": lambda: self._minimap(minimap) if minimap is not None else None,
            "palette": lambda: self._palette(get("palette")),
            "recognition": lambda: self._recognition_panel(get("clip"), get("cls")),
            "histogram": lambda: self._histogram(get("stats")),
            "ticker": lambda: self._ticker(ctx),
        }
        placed = [(name, self.lay.slots[name], panels[name]()) for name in panels if name in self.lay.slots]
        if "timecode" in self.lay.chrome:
            placed.append(("timecode", self.timecode_at, self._timecode(ctx)))
        self._place(img, placed)
        self._errors(img)

    def _place(self, img: np.ndarray, placed: list[tuple[str, str, Panel | None]]) -> None:
        """Panels sharing a corner stack away from it. A stack never runs into the opposite corner's on the same
        side: a panel that doesn't fit is left out."""
        m, gap = self.px(self.lay.margin), self.px(14)
        top = dict.fromkeys(("tl", "tr", "tc"), m)
        bottom = dict.fromkeys(("bl", "br", "bc"), self.floor - m)
        if self.box is not None:  # the reserved box takes the start of its side's stack
            x0, y0, x1, y1 = self.box
            for a in ("tl", "tr", "bl", "br"):
                cx0, cx1 = (m, m + self.widest) if a[1] == "l" else (self.w - m - self.widest, self.w - m)
                if x1 <= cx0 or x0 >= cx1:
                    continue
                if (y0 + y1) / 2 < self.h / 2 and a[0] == "t":
                    top[a] = max(top[a], y1 + gap)
                elif (y0 + y1) / 2 >= self.h / 2 and a[0] == "b":
                    bottom[a] = min(bottom[a], y0 - gap)
        for name, anchor, panel in placed:
            if panel is None:
                continue
            w, h, paint = panel
            hr = self.reserved[name] = max(self.reserved.get(name, 0), h)
            x = {"l": m, "r": self.w - m - w, "c": (self.w - w) // 2}[anchor[1]]
            opposite = ("b" if anchor[0] == "t" else "t") + anchor[1]
            if anchor[0] == "t":
                y = top[anchor]
                if y + hr > bottom.get(opposite, self.floor - m) - gap:
                    continue
                top[anchor] += hr + gap
            else:
                y = bottom[anchor] - hr
                if y < top.get(opposite, m) + gap:
                    continue
                bottom[anchor] = y - gap
                y += hr - h
            paint(img, int(x), int(y))

    # ── additive layers ────────────────────────────────────────────────
    def _edges(self, glow: np.ndarray, obs: list[Obs]) -> None:
        for o in obs:
            m = cv2.resize(o.data["mask"], (self.w, self.h), interpolation=cv2.INTER_NEAREST)
            glow[m > 0] = [int(c * 0.5) for c in self.pal.dim]

    def _flow_field(self, glow: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        if ctx.density < 0.8:
            return
        for o in obs:
            f = o.data["field"].astype(np.float32)
            # the raw field is noisy: hue = direction, so noise repaints the whole frame every frame (flicker).
            # A running average keeps consistent motion and cancels jitter; near-still pixels stay dark.
            if self.flow_avg is None or self.flow_avg.shape != f.shape:
                self.flow_avg = f.copy()
            else:
                cv2.accumulateWeighted(f, self.flow_avg, 1 - np.exp(-1 / (FLOW_TAU * max(ctx.fps, 1))))
            mag, ang = cv2.cartToPolar(self.flow_avg[..., 0], self.flow_avg[..., 1])
            hsv = np.zeros((*f.shape[:2], 3), np.uint8)
            hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
            hsv[..., 1] = 255
            hsv[..., 2] = np.clip((mag - 0.4) * 40 * min(ctx.density, 2), 0, 160).astype(np.uint8)
            rgb = cv2.resize(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            cv2.add(glow, rgb, dst=glow)

    def color(self, o: Obs) -> tuple[int, int, int]:
        """Label colour, held per track: a re-labelled object doesn't change colour every frame."""
        if o.track_id is None:
            return self.pal.label(o.label)
        return self.pal.label(self.track_label.setdefault(o.track_id, o.label))

    def _masks(self, glow: np.ndarray, obs: list[Obs]) -> None:
        for o in obs:
            if o.points is not None:
                c = self.color(o)
                cv2.fillPoly(glow, [o.points.astype(np.int32)], tuple(int(v * 0.35) for v in c))

    # ── vector overlays ────────────────────────────────────────────────
    def _lines(self, img: np.ndarray, obs: list[Obs]) -> None:
        for o in obs:
            for x1, y1, x2, y2 in o.points.astype(int):
                cv2.line(img, (x1, y1), (x2, y2), self.pal.warn, 1, cv2.LINE_AA)
                for x, y in ((x1, y1), (x2, y2)):
                    cv2.rectangle(img, (x - 2, y - 2), (x + 2, y + 2), self.pal.warn, -1)

    def _orb(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        """Frame-to-frame matches: segment from previous to current position, coloured by direction."""
        t = self.px(2)
        for o in obs:
            for x0, y0, x1, y1, _ in o.data.get("matches", ()):
                c = self.pal.hue(np.arctan2(y1 - y0, x1 - x0) / (2 * np.pi))
                p0, p1 = (int(x0), int(y0)), (int(x1), int(y1))
                cv2.line(img, p0, p1, c, 1, cv2.LINE_AA)
                cv2.rectangle(img, (p1[0] - t, p1[1] - t), (p1[0] + t, p1[1] + t), c, -1)

    def _corners(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        every = max(1, int(12 / max(ctx.density, 0.1)))
        for o in obs:
            for i, (x, y) in enumerate(o.points):
                draw.cross(img, x, y, self.px(5), self.pal.fg)
                if i % every == 0:
                    self.t(img, f"{x:.0f},{y:.0f}", (int(x) + self.px(6), int(y) - self.px(4)), self.pal.fg, self.fs(0.7))

    def _flow_arrows(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        step = max(self.px(14), int(self.px(54) / max(ctx.density, 0.1)))
        for o in obs:
            f, k = o.data["field"], o.data["factor"]
            fh, fw = f.shape[:2]
            for y in range(step // 2, self.floor, step):
                for x in range(step // 2, self.w, step):
                    dx, dy = f[min(fh - 1, int(y / k)), min(fw - 1, int(x / k))] * k
                    mag = float(np.hypot(dx, dy))
                    if mag < 0.6 * self.u:
                        continue
                    gain = 3.0
                    c = self.pal.hue(np.arctan2(dy, dx) / (2 * np.pi))
                    cv2.arrowedLine(img, (x, y), (int(x + dx * gain), int(y + dy * gain)), c, 1, cv2.LINE_AA, tipLength=0.3)

    def _box(self, img: np.ndarray, x1: float, y1: float, x2: float, y2: float, c, t: int) -> None:
        style = self.lay.boxes
        if style == "bracket":
            draw.bracket(img, x1, y1, x2, y2, c, t)
        elif style in ("rect", "callout"):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, t if style == "rect" else 1)
        elif style == "cross":  # the box's extent as a crosshair through its centre
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            cv2.line(img, (int(x1), cy), (int(x2), cy), c, 1, cv2.LINE_AA)
            cv2.line(img, (cx, int(y1)), (cx, int(y2)), c, 1, cv2.LINE_AA)
            for x, y in ((int(x1), cy), (int(x2), cy), (cx, int(y1)), (cx, int(y2))):
                draw.cross(img, x, y, self.px(6), c, t)
        else:  # dots: the four corners
            r = self.px(4)
            for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                cv2.rectangle(img, (int(x) - r, int(y) - r), (int(x) + r, int(y) + r), c, -1)

    def _label(self, img: np.ndarray, s: str, x1: float, y1: float, x2: float, y2: float, c) -> int:
        """The box's tag where the layout puts it → y of the line under it (for detail lines)."""
        scale = self.fs(1.1)
        if self.lay.boxes == "callout":  # out to the nearest side margin, on a leader line
            m = self.px(self.lay.margin)
            left = (x1 + x2) / 2 < self.w / 2
            lx = m if left else self.w - m - self.tw(s, scale)
            ly = int(np.clip(y1, self.px(30), self.h - self.px(30)))
            cv2.line(img, (int(x1 if left else x2), int(y1)), (int(lx + (self.tw(s, scale) if left else 0)), ly), c, 1, cv2.LINE_AA)
            self.t(img, s, (int(lx), ly), (0, 0, 0), scale, bg=c, thick=self.px(1))
            return int(y1)
        y = {"above": y1 - self.px(6), "inside": y1 + self.px(20), "below": y2 + self.px(20)}[self.lay.label_at]
        self.t(img, s, (int(x1), int(y)), (0, 0, 0), scale, bg=c, thick=self.px(1))
        return int(y1 + (self.px(20) if self.lay.label_at == "inside" else 0))

    def _boxes(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        t = self.px(3)
        area_total = self.w * self.h
        for o in obs:
            x1, y1, x2, y2 = o.box
            c = self.color(o)
            self._box(img, x1, y1, x2, y2, c, t)
            if o.points is not None:
                cv2.polylines(img, [o.points.astype(np.int32)], True, c, 1, cv2.LINE_AA)
            if self.lay.boxes != "cross":
                draw.cross(img, (x1 + x2) / 2, (y1 + y2) / 2, self.px(8), c)
            yd = self._label(img, self.tag(o), x1, y1, x2, y2, c)
            if ctx.density >= 1.0:
                area = (x2 - x1) * (y2 - y1)
                lines = [
                    f"conf={o.conf:.6f}",
                    f"xyxy=[{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}]",
                    f"area={area:.0f}px2 ({100 * area / area_total:.2f}%)",
                ]
                for i, line in enumerate(lines):
                    self.t(img, line, (int(x1) + self.px(4), yd + self.px(16) * (i + 1)), c, self.fs(0.8))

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
            r = self.px(4)
            for i, (x, y, cf) in enumerate(k):
                if cf > kconf:
                    x, y = int(x), int(y)
                    cv2.rectangle(img, (x - r, y - r), (x + r, y + r), self.pal.fg, -1)
                    if ctx.density >= 1.0:
                        self.t(img, f"{JOINTS[i]} {cf:.2f}", (x + self.px(8), y + self.px(4)), self.pal.fg, self.fs(0.7))

    def _yoloe(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        """Open-vocabulary boxes: hairline rectangle + tag."""
        for o in obs:
            x1, y1, x2, y2 = map(int, o.box)
            c = self.color(o)
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 1)
            self.t(img, f"{o.label} {o.conf:.2f}", (x1 + self.px(3), y2 - self.px(5)), c, self.fs(0.85), bg=self.pal.bg)

    def _box_labels(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        """Classifier top-k stacked under each box it looked at."""
        lh = self.px(16)
        for o in obs:
            if o.box is None:
                continue
            x1, _, _, y2 = o.box
            c = self.pal.label(o.data["of"])
            self.t(img, f"CLS({o.data['of']})", (int(x1), int(y2) + lh), c, self.fs(0.75), bg=self.pal.bg)
            for i, (name, p) in enumerate(o.data["top"]):
                self.t(img, f"{p:.3f} {name}", (int(x1), int(y2) + lh * (i + 2)), self.pal.fg, self.fs(0.75), bg=self.pal.bg)

    def _faces(self, img: np.ndarray, obs: list[Obs], ctx: FrameCtx) -> None:
        r = self.px(2)
        for o in obs:
            x1, y1, x2, y2 = o.box
            self._box(img, x1, y1, x2, y2, self.pal.warn, self.px(2))
            self.t(img, self.case(f"FACE {o.conf:.3f}"), (int(x1), int(y1) - self.px(5)), (0, 0, 0), self.fs(0.85), bg=self.pal.warn)
            for name, (x, y) in zip(FACE_LANDMARKS, o.points):
                x, y = int(x), int(y)
                cv2.rectangle(img, (x - r, y - r), (x + r, y + r), self.pal.warn, -1)
                if ctx.density >= 1.2:
                    self.t(img, name, (x + self.px(5), y), self.pal.warn, self.fs(0.6))

    # ── chrome / panels ────────────────────────────────────────────────
    def _chrome(self, img: np.ndarray, results: dict[str, list[Obs]], ctx: FrameCtx) -> None:
        """Data chrome: pixel rulers on the edges, the centroid of everything detected."""
        c = self.pal.dim
        if "rulers" in self.lay.chrome:
            step = 100 if self.w <= 1200 else 200
            for x in range(0, self.w, step // 4):
                big = x % step == 0
                cv2.line(img, (x, 0), (x, self.px(14 if big else 6)), c, 1)
                if big and x:
                    self.t(img, str(x), (x + self.px(3), self.px(26)), c, self.fs(0.7))
            for y in range(0, self.floor, step // 4):
                big = y % step == 0
                cv2.line(img, (0, y), (self.px(14 if big else 6), y), c, 1)
                if big and y:
                    self.t(img, str(y), (self.px(18), y + self.px(4)), c, self.fs(0.7))
        boxes = [o.box for k in ("yolo", "faces") for o in results.get(k, []) if o.box is not None]
        if "centroid" in self.lay.chrome and boxes:
            b = np.array(boxes, float)
            area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1)
            cx = float(((b[:, 0] + b[:, 2]) / 2 * area).sum() / area.sum())
            cy = float(((b[:, 1] + b[:, 3]) / 2 * area).sum() / area.sum())
            cv2.line(img, (0, int(cy)), (self.w, int(cy)), self.pal.accent, 1)
            cv2.line(img, (int(cx), 0), (int(cx), self.h), self.pal.accent, 1)
            self.t(img, self.case(f"centroid {cx:.0f},{cy:.0f} n={len(boxes)}"), (int(cx) + self.px(6), int(cy) - self.px(6)),
                   self.pal.accent, self.fs(0.9))

    def _timecode(self, ctx: FrameCtx) -> Panel:
        s = f"{timecode(ctx.t)}  F{ctx.idx:05d}"
        scale = self.fs(2.4)
        (w, h), base = cv2.getTextSize(s, self.font, scale, self.px(2))
        while w > self.widest:  # Hershey widths don't scale exactly: shrink until it fits
            scale *= 0.95
            (w, h), base = cv2.getTextSize(s, self.font, scale, self.px(2))
        return w, h + base, lambda img, x, y: self.t(img, s, (x, y + h), self.pal.fg, scale, thick=self.px(2))

    def _stats_panel(self, results: dict[str, list[Obs]], ctx: FrameCtx, timings: dict[str, float]) -> Panel:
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
        if "yoloe" in results:
            rows.append(("TAGGED", str(len(results["yoloe"]))))
        if "faces" in results:
            rows.append(("FACES", str(len(results["faces"]))))
        orb = results.get("orb")
        if orb:
            rows.append(("ORB.MATCH", f"{len(orb[0].data.get('matches', ()))}/{len(orb[0].points)}"))
        if st:
            rows += [("LUMA", f"{st['luma']:.4f}"), ("CONTRAST", f"{st['contrast']:.4f}"),
                     ("ENTROPY", f"{st['entropy']:.3f} bit"), ("SHARPNESS", f"{st['sharpness']:.1f}"),
                     ("COLORFUL", f"{st['colorfulness']:.2f}")]
        if fl:
            rows += [("FLOW.MEAN", f"{fl['mean_px']:.3f}px"), ("FLOW.MAX", f"{fl['max_px']:.2f}px")]
        rows += [("DENSITY", f"{ctx.density:.2f}"), ("HALLUC", f"{ctx.hallucination:.2f}")]
        if ctx.generations > 1:
            rows.append(("GENERATION", f"{ctx.generation + 1}/{ctx.generations}"))
        rows += [(f"t.{k}", f"{v:6.1f}ms") for k, v in timings.items()]
        lh, pad = self.pk(19), self.pk(10)
        w, h = self.pk(330), lh * len(rows) + 2 * pad

        def paint(img: np.ndarray, x: int, y: int) -> None:
            draw.panel(img, x, y, w, h, self.pal.bg)
            for i, (k, v) in enumerate(rows):
                yy = y + pad + self.pk(14) + i * lh
                self.t(img, self.case(k), (x + pad, yy), self.pal.dim, self.fp(1.0))
                self.t(img, v, (x + pad + self.pk(130), yy), self.pal.fg, self.fp(1.0))
        return w, h, paint

    def _palette(self, obs: list[Obs]) -> Panel | None:
        if not obs:
            return None
        o = obs[0]
        sw, sh, lw = self.pk(46), self.pk(30), self.pk(150)
        n = len(o.data["colors"])
        w, h = lw + sw, n * (sh + self.pk(6))

        def paint(img: np.ndarray, x: int, y: int) -> None:
            for i, (col, share) in enumerate(zip(o.data["colors"], o.data["share"])):
                yy = y + i * (sh + self.pk(6))
                bgr = tuple(int(v) for v in col)
                cv2.rectangle(img, (x + lw, yy), (x + lw + sw, yy + sh), bgr, -1)
                cv2.rectangle(img, (x + lw, yy), (x + lw + sw, yy + sh), self.pal.fg, 1)
                hexs = f"#{bgr[2]:02X}{bgr[1]:02X}{bgr[0]:02X}"
                self.t(img, self.case(f"{hexs} {100 * share:4.1f}%"), (x, yy + self.pk(20)), self.pal.fg, self.fp(0.95),
                       bg=self.pal.bg)
        return w, h, paint

    def _histogram(self, obs: list[Obs]) -> Panel | None:
        if not obs:
            return None
        hist = obs[0].data["hist"]
        w, hh, title = self.pk(260), self.pk(90), self.pk(18)

        def paint(img: np.ndarray, x: int, y: int) -> None:
            self.t(img, self.case("HIST.BGR"), (x, y + self.pk(12)), self.pal.dim, self.fp(0.8))
            y0 = y + title + hh
            draw.panel(img, x, y + title, w, hh, self.pal.bg)
            xs = np.linspace(x, x + w, hist.shape[1]).astype(np.int32)
            for ch, col in zip(hist, ((255, 80, 80), (80, 255, 80), (80, 80, 255))):
                pts = np.stack([xs, (y0 - ch * hh).astype(np.int32)], axis=1)
                cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA)
        return w, title + hh, paint

    def _recognition_panel(self, clip: list[Obs], cls: list[Obs]) -> Panel | None:
        """CLIP scene tags over the whole vocabulary + whole-frame ImageNet top-k, with score bars."""
        sections = []
        for o in clip:
            sections.append((f"CLIP / {o.data['vocab']} TAGS", [(t, p) for t, p, _ in o.data["top"]]))
        for o in cls:
            if o.box is None:
                sections.append(("CLS.FRAME / IMAGENET-1K", o.data["top"]))
        if not sections:
            return None
        lh, pad = self.pk(18), self.pk(8)
        rows = sum(len(r) + 1 for _, r in sections)
        w, h = self.pk(316), lh * rows + 2 * pad

        def paint(img: np.ndarray, x: int, y: int) -> None:
            draw.panel(img, x, y, w, h, self.pal.bg)
            yy = y + pad + self.pk(12)
            for title, top in sections:
                self.t(img, self.case(title), (x + pad, yy), self.pal.dim, self.fp(0.8))
                yy += lh
                peak = max(p for _, p in top) or 1.0
                for name, p in top:
                    bw = int(self.pk(90) * p / peak)
                    cv2.rectangle(img, (x + pad, yy - self.pk(10)), (x + pad + bw, yy - self.pk(2)), self.pal.label(name), -1)
                    self.t(img, f"{p:.4f} {name}"[:34], (x + pad + self.pk(96), yy), self.pal.fg, self.fp(0.8))
                    yy += lh
        return w, h, paint

    def _minimap(self, mm: Minimap) -> Panel:
        sw, sh = mm.src_size
        w = self.pk(240)
        mh = max(1, int(w * sh / sw))

        def paint(img: np.ndarray, x: int, y: int) -> None:
            img[y : y + mh, x : x + w] = cv2.resize(mm.thumb, (w, mh), interpolation=cv2.INTER_AREA)
            cx, cy, cw, ch = mm.crop
            k = w / sw
            cv2.rectangle(img, (x + int(cx * k), y + int(cy * k)), (x + int((cx + cw) * k), y + int((cy + ch) * k)),
                          self.pal.err, self.px(2))
            cv2.rectangle(img, (x, y), (x + w, y + mh), self.pal.fg, 1)
            self.t(img, self.case(f"SRC {sw}x{sh} CROP {cw}x{ch}+{cx}+{cy}"), (x, y + mh + self.pk(16)), self.pal.fg,
                   self.fp(0.8))
        return w, mh + self.pk(22), paint

    # ── event log ──────────────────────────────────────────────────────
    def _events(self, results: dict[str, list[Obs]], ctx: FrameCtx, errors: dict[str, str]) -> None:
        tc = timecode(ctx.t)
        if ctx.idx == 0 and ctx.generation > 0:
            self.log.append((f"[{tc}] GENERATION {ctx.generation + 1}/{ctx.generations} input=generation {ctx.generation}", self.pal.warn))
        for o in results.get("yolo", []):
            if o.track_id is not None and o.track_id not in self.last_seen:
                self.log.append((f"[{tc}] +TRACK #{o.track_id:04d} {o.label} conf={o.conf:.3f}", self.pal.label(o.label)))
        for o in results.get("yoloe", []):
            if o.label not in self.seen_labels:
                self.seen_labels.add(o.label)
                self.log.append((f"[{tc}] +LABEL {o.label} conf={o.conf:.3f}", self.pal.label(o.label)))
        for o in results.get("clip", []):
            if o.label != self.scene:
                self.scene = o.label
                self.log.append((f"[{tc}] SCENE -> {o.label} p={o.conf:.4f}", self.pal.label(o.label)))
        n_faces = len(results.get("faces", []))
        if n_faces != self.n_faces:
            self.log.append((f"[{tc}] FACES {self.n_faces} -> {n_faces}", self.pal.warn))
            self.n_faces = n_faces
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

    def _ticker(self, ctx: FrameCtx) -> Panel | None:
        n = max(3, int(9 * ctx.density))
        lines = list(self.log)[-n:]
        if not lines:
            return None
        lh, pad = self.pk(17), self.pk(10)
        w, h = self.pk(WIDEST_PANEL), lh * len(lines) + 2 * pad
        scale = self.fp(0.85)
        fit = max(8, int((w - 2 * pad) / max(1, self.tw("0", scale))))

        def paint(img: np.ndarray, x: int, y: int) -> None:
            draw.panel(img, x, y, w, h, self.pal.bg)
            for i, (line, col) in enumerate(lines):
                self.t(img, line[:fit], (x + pad, y + pad + self.pk(13) + i * lh), col, scale)
        return w, h, paint

    def _errors(self, img: np.ndarray) -> None:
        for name, msg in self._errors_now.items():
            x, y = self._error_pos[name]
            self.t(img, f" ERROR: {name} -> {msg[:60]} ", (x, y), (255, 255, 255), self.fs(1.4), bg=self.pal.err, thick=self.px(2), pad=self.px(8))


def composite(base: np.ndarray, color: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Premultiplied over: base·(1−a) + color."""
    inv = cv2.merge([255 - alpha] * 3)
    return cv2.add(cv2.multiply(base, inv, scale=1 / 255), color)
