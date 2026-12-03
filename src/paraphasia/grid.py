"""The picture as cells: a background and one character each.

- tone: the measured brightness, in steps
- words: the machine's, whole or absent; dots where it has none. Torn between several, a region is written in all of
  them, by share of the votes; a region the machine is sure of is written in letters of 2×2 cells
- colour: motion (camera motion subtracted, scaled to the clip), cooling through the hues, on few cells only; stray
  cells = sensor noise
- overexposure: what stays still and named climbs to paper until its words vanish; motion refreshes it
- glitch: a change of mind or a cut stops the refresh: cells slide with the measured motion, then heal
"""

from __future__ import annotations

import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paraphasia.look import Look
from paraphasia.palette import LUMA, Palette
from paraphasia.see import Region, owners

FIRA = Path(__file__).resolve().parents[2] / "fonts" / "fira" / "ttf"
FONTS = ((str(FIRA / "FiraCode-Medium.ttf"), 0), ("/System/Library/Fonts/Menlo.ttc", 1), ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0))
CELLS = ((15, 25), (18, 30), (12, 20))  # px at 1080: 72, 60 or 90 columns; 3:5, a monospace letter's own shape
OFTEN = (0.6, 0.2, 0.2)  # how often the seed picks each
TEXT, QUIET = 0.9, 0.22  # how far a letter / a dot stands from its background (1 = pure ink or paper)
BURN = 2.4  # s for a sure word at full loudness to expose its still cells fully
GONE, BACK = 0.8, 0.55  # exposure at which a word vanishes / may return
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16  # the order cells burn in
DIM = 0.72  # the video behind the windows, so its whites don't drown the palette
HOT = (0.5, 0.22, 0.06)  # heat of each hue
SURE, UNSURE = 0.6, 0.5  # confidence at which a region is written in 2×2 letters / goes back to small
AREA = 2.5  # cells: how far motion spreads when the video opens
HOLD_AREA = 0.08  # per tick: how fast the open areas follow it (about a second)
REST = 1.2  # s between two breaks (a cut doesn't wait): words are readable most of the time
BIG = 0.02  # share of the cells a region needs for its change of mind to break the picture
BLOCK = (3, 4)  # rows, columns of a macroblock
PEOPLE = {"person", "man", "woman", "boy", "girl", "child", "face", "head", "hand", "hair", "people", "singer", "short hair"}
DOTS = "·-:,·- ··"


def _h(*a) -> int:
    return zlib.crc32(repr(a).encode())


class Grid:
    def __init__(self, size: tuple[int, int], cell: tuple[int, int], pal: Palette, rng: np.random.Generator,
                 glitch: float = 0.5, burn: float = BURN, font: Path | None = None,
                 look: Look = Look()) -> None:
        self.w, self.h = size
        k = min(size) / 1080
        self.cw, self.ch = max(4, round(cell[0] * k)), max(6, round(cell[1] * k))
        self.nx, self.ny = self.w // self.cw, self.h // self.ch
        self.pal, self.rng, self.glitch, self.burn_s, self.look = pal, rng, glitch, burn, look
        self.hues = [pal.hues[i] for i in look.order]
        self.way = np.zeros((self.ny, self.nx, 2))  # smoothed motion, for its direction
        self.bold: dict[int, int] = {}  # region → weight
        z = (self.ny, self.nx)
        self.heat, self.e, self.speck, self.level = np.zeros(z), np.zeros(z), np.zeros(z), np.full(z, -1.0)
        self.own, self.next, self.wait = np.full(z, -1), np.full(z, -1), np.zeros(z, int)
        self.prev: np.ndarray | None = None
        self.lum: np.ndarray | None = None
        self.range: tuple[float, float] | None = None
        self.motion: tuple[float, float] | None = None
        self.clahe = cv2.createCLAHE(2.5, (6, 6))
        self.gone: set[tuple[int, int, int]] = set()
        self.big: set[int] = set()  # regions written in 2×2 letters
        self.cut_at = HOT[2]  # heat below which a cell stays grey
        self.minds: dict[int, float] = {}
        # the frozen part: until when, what it shows, how far it has slid
        self.until, self.slide = np.zeros(z), np.zeros((*z, 2))
        self.calm: np.ndarray | None = None
        self.area: np.ndarray | None = None
        self.shown: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.held: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.events, self.last = 0, -9.0
        self.chars = sorted(set("abcdefghijklmnopqrstuvwxyz0123456789'&/.()+" + DOTS))
        # (character, 0 = small | 1..4 = quarter of a 2×2 letter, weight) → tile
        self.index: dict[tuple[str, int, int], int] = {}
        files = [FIRA / f"FiraCode-{w}.ttf" for w in look.weights]
        faces = [(str(font), 0)] if font else [(str(f), 0) for f in files] if all(f.exists() for f in files) else [
            next((p, i) for p, i in FONTS if Path(p).exists())]
        self.weights = len(faces)

        def tile(c: str, w: int, h: int, path: str, face: int) -> np.ndarray:
            # letters fill their cell: an "m" as wide as it is, as long as tall letters fit its height
            probe = ImageFont.truetype(path, 200, index=face)
            _, top, _, bottom = probe.getbbox("bdgpqyl", anchor="ms")  # from the baseline
            size = 200 * min(w / probe.getlength("m"), h / (bottom - top))
            font = ImageFont.truetype(path, max(6, int(size + 1e-6)), index=face)
            g = Image.new("L", (w, h))
            ImageDraw.Draw(g).text((w / 2, h / 2 - (top + bottom) / 400 * font.size), c, fill=255, font=font, anchor="ms")
            return np.asarray(g, np.float32) / 255

        atlas = []
        for k, (path, face) in enumerate(faces):
            for c in self.chars:
                self.index[c, 0, k] = len(atlas)
                atlas.append(tile(c, self.cw, self.ch, path, face))
                b = tile(c, 2 * self.cw, 2 * self.ch, path, face)
                for q, (y, x) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1)), 1):
                    self.index[c, q, k] = len(atlas)
                    atlas.append(b[y * self.ch:(y + 1) * self.ch, x * self.cw:(x + 1) * self.cw])
        self.atlas = np.array(atlas)

    # ── measured ──────────────────────────────────────────────────────
    def step(self, img: np.ndarray, regions: list[Region], loud: float, t: float, dt: float, cut: bool = False) -> None:
        z = (self.nx, self.ny)
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(grey, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        flow = np.zeros((self.ny, self.nx, 2))
        speed = np.zeros((self.ny, self.nx))
        if cut:
            self.prev, self.motion, self.level[:], self.e[:], self.heat[:] = None, None, -1, 0, 0
        if self.prev is not None:
            f = cv2.calcOpticalFlowFarneback(self.prev, small, None, 0.5, 3, 13, 3, 5, 1.1, 0)
            flow = cv2.resize(f, z, interpolation=cv2.INTER_AREA) * np.array([self.nx, self.ny]) / np.array(small.shape[::-1])
            f = f - np.median(f.reshape(-1, 2), 0)  # what the camera did
            changed = cv2.GaussianBlur(np.abs(small.astype(np.float32) - self.prev), (0, 0), 2) > 1.2
            speed = cv2.resize(np.hypot(f[..., 0], f[..., 1]) * changed, z, interpolation=cv2.INTER_AREA) / dt / small.shape[1]
            lo, hi = np.percentile(speed, [65, 99.5])
            a = 0.15
            self.motion = (lo, hi) if self.motion is None else (self.motion[0] + a * (lo - self.motion[0]), self.motion[1] + a * (hi - self.motion[1]))
            lo = max(self.motion[0] * 1.6, 0.012)  # hot = fast for this clip
            hi = max(self.motion[1], lo * 2.5, 0.05)
            near = cv2.resize(f, z, interpolation=cv2.INTER_AREA)
            self.way += 0.5 * (near - self.way)
            self.heat = np.maximum(self.heat * np.exp(-dt / self.look.cool), np.clip((speed - lo) / (hi - lo), 0, 3))
        self.prev = small

        y = cv2.resize(grey, z, interpolation=cv2.INTER_AREA).astype(float)
        self.speck *= np.exp(-dt / 0.35)
        if self.lum is not None and not cut:  # sensor noise: the still cells that flicker most
            still = self.heat < HOT[2]
            noise = np.abs(y - self.lum) * still
            if still.any() and noise.max() > 0.2:
                self.speck[noise >= max(0.2, np.percentile(noise[still], 99.2))] = 1
        self.lum = y if self.lum is None or cut else self.lum + 0.4 * (y - self.lum)

        # which region a cell belongs to: a new owner must hold two frames
        want = cv2.resize(owners(regions, img.shape[:2]), z, interpolation=cv2.INTER_NEAREST).astype(int)
        ids = np.array([r.id for r in regions] + [-1])
        want = ids[want]
        self.wait = np.where(want == self.next, self.wait + 1, 1)
        self.next = want
        self.own = np.where((self.wait >= 2) | cut | ~np.isin(self.own, ids), want, self.own)

        conf = np.zeros((self.ny, self.nx))
        for r in regions:
            conf[self.own == r.id] = r.conf
        self.e = np.clip(self.e + dt * conf * (0.35 + 0.65 * loud) / self.burn_s, 0, 1)
        self.e *= np.exp(-dt * np.clip((self.heat - 0.15) * 6, 0, 4))  # motion refreshes
        tone = cv2.resize(self.clahe.apply(grey), z, interpolation=cv2.INTER_AREA).astype(float)
        lo, hi = np.percentile(tone, [4, 92])
        self.range = (lo, hi) if self.range is None or cut else (0.9 * self.range[0] + 0.1 * lo, 0.9 * self.range[1] + 0.1 * hi)
        tone = np.clip((tone - self.range[0]) / (self.range[1] - self.range[0] + 1), 0, 1)
        steps, k = self.look.steps, self.look.dark
        tone = tone**k if self.pal.ink @ LUMA < self.pal.paper @ LUMA else 1 - (1 - tone) ** k  # towards the darker end
        v = steps * (tone + (1 - tone) * self.e**1.3 if self.look.burn == "paper" else tone)
        if steps == 2 and self.pal.ink @ LUMA > self.pal.paper @ LUMA:
            v = v + 1  # two steps, paper the dark end: rounded down, nearly all of it would stop halfway
        self.level = np.where((self.level < 0) | (np.abs(v - self.level - 0.5) > 0.75), np.clip(np.floor(v), 0, steps), self.level)
        self._break(regions, flow, t, dt, cut)

    def _break(self, regions: list[Region], flow: np.ndarray, t: float, dt: float, cut: bool) -> None:
        """Stop the refresh where the machine changed its mind (or everywhere on a cut)."""
        frozen = self.until > t
        self.slide[frozen] += flow[frozen]
        hit = np.zeros((self.ny, self.nx), bool)
        for r in regions:
            if r.old and self.minds.get(r.id) != r.changed:
                self.minds[r.id] = r.changed
                m = self.own == r.id
                if m.mean() > BIG:
                    hit |= cv2.dilate(m.astype(np.uint8), np.ones((3, 5), np.uint8)) > 0
        if cut:
            hit[:] = True
        if self.glitch <= 0 or self.shown is None or not hit.any() or (t - self.last < REST and not cut):
            return
        self.events, self.last = self.events + 1, t
        by, bx = np.indices((self.ny, self.nx))
        by, bx = by // BLOCK[0], bx // BLOCK[1]
        n = (by.max() + 1, bx.max() + 1)
        hit &= self.rng.random(n)[by, bx] < 0.35 + 0.65 * self.glitch  # some blocks survive
        fresh = hit & ~frozen
        if self.held is None:
            self.held = tuple(a.copy() for a in self.shown)
        for a, b in zip(self.held, self.shown):
            a[fresh] = b[fresh]
        self.slide[fresh] = 0
        wrong = fresh & (self.rng.random(n)[by, bx] < 0.3 * self.glitch)  # a block read from the wrong address
        jump = self.rng.integers(-3, 4, (*n, 2))[by, bx] * np.array([BLOCK[1], BLOCK[0]])
        self.slide[wrong] = jump[wrong]
        longest = (0.4 + 1.2 * self.glitch) * self.rng.random(n)[by, bx] + 0.15  # blocks heal one by one
        self.until[fresh] = t + longest[fresh]

    # ── drawn ─────────────────────────────────────────────────────────
    def words(self, regions: list[Region], scale: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """→ one character per cell ("" = no word), which part of a letter it is (0 = all of it, 1..4 = a quarter of a
        2×2 one) and its weight (the surer, the heavier). Whole words only; small things speak first."""
        ch = np.full((self.ny, self.nx), "", object)
        part, heavy = np.zeros((self.ny, self.nx), int), np.zeros((self.ny, self.nx), int)
        took = np.zeros((self.ny, self.nx), bool)
        gone: set[tuple[int, int, int]] = set()

        def free(y: int, x: int, n: int, z: int = 1) -> bool:
            return not took[y:y + z, max(0, x - 1):x + n * z + 1].any()

        def put(i: int, y: int, x: int, w: str, z: int = 1) -> None:
            cells = (slice(y, y + z), slice(x, x + z * len(w)))
            took[cells] = True
            e = self.e[cells].mean()
            if e > GONE or (e > BACK and (i, y, x) in self.gone):  # burnt: the whole word, at once
                gone.add((i, y, x))
                return
            for j, c in enumerate(w):
                for q in range(z * z):
                    at = (y + q // z, x + z * j + q % z)
                    ch[at], part[at], heavy[at] = c, (q + 1 if z > 1 else 0), self.bold.get(i, 0)

        def fill(r: Region, m: np.ndarray, px: np.ndarray, z: int) -> int:
            mix = [([p[: self.nx] for p in w.lower().split()] or ["?"], v) for w, v in (r.mix or {r.word: 1.0}).items()]
            tall = max(len(parts) for parts, _ in mix)  # rows a label takes: each stays with one word of the mix
            n, first, kept = 0, None, 0
            for y in np.flatnonzero(m.any(1)):
                k = int(y) - int(px[1])
                if k % z or y + z > self.ny:
                    continue
                row = k // z
                u, acc = (row // tall * 0.618034 + _h(r.id) % 997 / 997) % 1, 0.0
                for parts, v in mix:
                    acc += v
                    if u < acc:
                        break
                w = parts[row % tall % len(parts)]
                step = z * (len(w) + 1)
                for x in range(int(px[0] + _h(r.id, row)) % step, self.nx - z * len(w) + 1, step):
                    if m[y:y + z, x:x + z * len(w)].all() and free(y, x, len(w), z):
                        n += 1
                        first = first or (int(y), x, w)
                        # which ones stay depends on the place in the region, not on the frame
                        if _h(r.id, row, (x - int(px[0])) // step) / 2**32 < self.look.words:
                            put(r.id, int(y), x, w, z)
                            kept += 1
            if n and not kept:
                put(r.id, *first, z)
            return n

        for r in reversed(regions if self.look.words > 0 else []):
            m = self.own == r.id
            w = np.clip((r.conf - 0.05) / 0.6, 0, 0.999) * self.weights
            if abs(w - self.bold.get(r.id, -9) - 0.5) > 0.75:
                self.bold[r.id] = int(w)
            px = np.round(r.pin * np.array(scale)).astype(int)
            if r.conf >= (UNSURE if r.id in self.big else SURE):
                self.big.add(r.id)
            else:
                self.big.discard(r.id)
            if r.id in self.big and fill(r, m, px, 2):
                continue
            if not fill(r, m, px, 1) and m.sum() >= 3:  # too small for its word: once, centred, overhanging
                parts = [p[: self.nx] for p in r.word.lower().split()] or ["?"]
                ys, xs = np.where(m)
                for j, w in enumerate(parts):
                    y = int(np.median(ys)) + j - len(parts) // 2
                    x = int(np.clip(np.median(xs) - len(w) // 2, 0, self.nx - len(w)))
                    if 0 <= y < self.ny and free(y, x, len(w)):
                        put(r.id, y, x, w)
        self.gone = gone
        return ch, part, heavy

    def colour(self, regions: list[Region] = ()) -> np.ndarray:
        """Which hue the accent gives each cell (0..2, -1 = none): `look.rare` of the grid at most."""
        rare = self.look.rare
        none = np.full(self.heat.shape, -1)
        if self.look.accent == "doubt":  # whole things, the least sure first, while they fit
            out, left = none.copy(), rare * none.size
            for r in sorted(regions, key=lambda r: round(r.conf, 1)):
                m = self.own == r.id
                if m.any() and m.sum() <= left:
                    out[m] = r.id % 3
                    left -= m.sum()
            return out
        h = cv2.blur(self.heat.astype(np.float32), (3, 3)) * 0.5 + self.heat * 0.5  # neighbours together, not confetti
        if self.look.accent == "contour":  # bands inside the outlines, of what moves most
            out, left = none.copy(), rare * none.size
            for r in sorted(regions, key=lambda r: -float(h[self.own == r.id].mean()) if (self.own == r.id).any() else 0):
                m = (self.own == r.id).astype(np.uint8)
                if not m.any():
                    continue
                d = np.round(cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L1, 3)[1:-1, 1:-1]).astype(int)
                band = (d > 0) & (d <= 3)
                if band.sum() <= left:
                    out[band] = d[band] - 1
                    left -= band.sum()
            return out
        need = max(HOT[2], float(np.quantile(h, 1 - rare)))
        self.cut_at = max(need, self.cut_at + 0.25 * (need - self.cut_at))
        hot = h > self.cut_at
        if not hot.any():
            return none
        if self.look.accent == "direction":
            a = np.arctan2(self.way[..., 1], self.way[..., 0])
            return np.where(hot, np.floor((a + np.pi) / (2 * np.pi) * 3).astype(int) % 3, -1)
        v = (h - self.cut_at) / max(max(1.0, float(np.quantile(h[hot], 0.95))) - self.cut_at, 1e-6)
        return np.where(hot, np.where(v > HOT[0], 0, np.where(v > HOT[1], 1, 2)), -1)

    def windows(self, regions: list[Region], taken: np.ndarray | None = None) -> np.ndarray:
        """Cells that show the video itself: `look.open` of the grid at most, whole things first. `taken` cells (the
        accents) stay in front."""
        kind, left = self.look.window, self.look.open * self.own.size
        out = np.zeros(self.own.shape, bool)
        if kind == "none" or left < 1:
            return out
        free = np.ones(out.shape, bool) if taken is None else ~taken
        if not free.any():
            return out
        if kind in ("people", "sure"):
            who = [r for r in regions if kind == "sure" or r.word in PEOPLE]
            for r in sorted(who, key=lambda r: -r.conf):
                m = (self.own == r.id) & ~out & free
                if m.any() and m.sum() <= left:
                    out |= m
                    left -= m.sum()
        elif kind == "unnamed":
            out = (self.own == -1) & free
        if kind == "motion" or out.mean() < 0.3 * self.look.open:  # nothing of that kind: what moves
            h = cv2.blur(self.heat.astype(np.float32), (5, 5))
            most = min(1.0, self.look.open / free.mean())
            out |= free & (h > max(HOT[2], float(np.quantile(h[free], 1 - most))))
        # too many or too few: in whole areas, not one cell in two — the video opens first where things move
        order = self._areas()
        if out.mean() > self.look.open:
            out &= order >= np.quantile(order[out], 1 - self.look.open / out.mean())
        elif self.look.reach and out.mean() < self.look.open:
            left = free & ~out
            k = min(1.0, (self.look.open - out.mean()) * out.size / max(left.sum(), 1))
            if k > 0 and left.any():
                out |= left & (order >= np.quantile(order[left], 1 - k))
        return out

    def _areas(self) -> np.ndarray:
        """Which cells open first: motion spread over a few cells and held about a second (measured), and a fixed
        slow ripple of the seed's for the order among still cells."""
        if self.calm is None:
            ripple = self.rng.random((max(2, self.ny // 6), max(2, self.nx // 6))).astype(np.float32)
            self.calm = cv2.resize(ripple, (self.nx, self.ny), interpolation=cv2.INTER_CUBIC)
        spread = cv2.GaussianBlur(self.heat.astype(np.float32), (0, 0), AREA)
        now = spread / max(float(spread.max()), 1e-6) + 0.35 * self.calm
        self.area = now if self.area is None else self.area + HOLD_AREA * (now - self.area)
        return self.area

    def _ramp(self, stops: list[np.ndarray], a: np.ndarray) -> np.ndarray:
        """Colours along evenly spaced stops; a in 0..1 (…, 1)."""
        at = a[..., 0] * (len(stops) - 1)
        i = np.clip(at.astype(int), 0, len(stops) - 2)
        s = np.array(stops)
        f = (at - i)[..., None]
        return s[i] * (1 - f) + s[i + 1] * f

    def ground(self, regions: list[Region], a: np.ndarray) -> np.ndarray:
        """The brightness steps in colour."""
        p, hues, kind = self.pal, self.hues, self.look.ground
        by_light = sorted(hues, key=lambda c: float(c @ LUMA), reverse=bool(p.ink @ LUMA > p.paper @ LUMA))
        if kind == "duo":
            return self._ramp([p.ink, hues[0], p.paper], a)
        if kind == "tri":
            return self._ramp([p.ink, *by_light[:2], p.paper], a)
        if kind == "flat":
            s = np.array([p.ink, *by_light, p.paper])
            return s[np.clip((a[..., 0] * len(s)).astype(int), 0, len(s) - 1)]
        if kind == "tinted":
            return self._ramp([p.ink, 0.45 * p.paper + 0.55 * hues[0]], a)
        out = self._ramp([p.ink, p.paper], a)
        if kind == "regions":
            for r in regions:
                m = self.own == r.id
                out[m] = self._ramp([p.ink, hues[r.id % 3], p.paper], a)[m]
        return out

    def draw(self, regions: list[Region], look: tuple[int, int], t: float, video: np.ndarray | None = None) -> np.ndarray:
        """`video`: the frame at output size, for the windows and the fine light."""
        p = self.pal
        a = (self.level / self.look.steps)[..., None]
        bg = self.ground(regions, a)
        order = np.tile(BAYER, (self.ny // 4 + 1, self.nx // 4 + 1))[: self.ny, : self.nx]
        if self.look.burn == "pure":  # cell by cell, in a fixed order, no fade
            burnt = self.e > 0.15 + 0.75 * order
            bg = np.where(burnt[..., None], p.burn, bg)
        else:
            burnt = self.e > GONE
        which = self.colour(regions)
        front = which >= 0
        if self.look.front:  # the most burnt, in the share the windows leave
            far = self.e - 0.75 * order
            front = front | (burnt & (far > np.quantile(far, 1 - max(0.0, 1 - self.look.open - front.mean()))))
        # on a coloured ground its own hue would be lost: the accents are the others, and the strongest contrast
        hues = [self.hues[1], self.hues[2], p.paper] if self.look.ground in ("duo", "tinted") else self.hues
        for k, hue in enumerate(hues):
            if self.look.pure:
                tint = np.broadcast_to(hue, bg.shape)
            else:
                dark = hue * (0.45 + 1.1 * a) + p.ink * (0.55 - 1.1 * a)
                light = hue * (1.375 - 0.75 * a) + p.paper * (0.75 * a - 0.375)
                tint = np.where(a < 0.5, dark, light)
            bg = np.where((which == k)[..., None], tint, bg)
        bg = np.where((self.speck > 0.4)[..., None], 0.75 * self.hues[2] + 0.25 * p.paper, bg)
        ch, part, heavy = self.words(regions, (self.nx / look[0], self.ny / look[1]))
        blank = ch == ""
        idx = np.empty((self.ny, self.nx), int)
        for y, x in np.ndindex(idx.shape):
            c = DOTS[_h(y, x) % len(DOTS)] if blank[y, x] else ch[y, x]
            idx[y, x] = self.index.get((c, part[y, x], heavy[y, x]), self.index["·", 0, 0])
        ink, paper = float(p.ink @ LUMA), float(p.paper @ LUMA)
        l = (bg @ LUMA)[..., None]
        far = np.where(np.abs(l - ink) > np.abs(l - paper), p.ink, p.paper)
        fg = bg + (far - bg) * np.where(blank, QUIET, TEXT)[..., None]
        for y, x in zip(*np.where(part == 1)):  # a 2×2 letter is one colour, whatever its four cells are
            q = (slice(y, y + 2), slice(x, x + 2))
            c = bg[q].mean((0, 1))
            to = p.ink if abs(c @ LUMA - ink) > abs(c @ LUMA - paper) else p.paper
            fg[q] = c + (to - c) * TEXT

        frozen = self.until > t
        if self.held is not None and frozen.any():
            yy, xx = np.indices(frozen.shape)
            sy = np.clip(yy - np.round(self.slide[..., 1]).astype(int), 0, self.ny - 1)
            sx = np.clip(xx - np.round(self.slide[..., 0]).astype(int), 0, self.nx - 1)
            src = tuple(np.where((frozen[..., None] if n.ndim == 3 else frozen), h, n) for h, n in zip(self.held, (bg, fg, idx)))
            bg, fg, idx = (np.where(frozen[..., None] if n.ndim == 3 else frozen, s[sy, sx], n) for s, n in zip(src, (bg, fg, idx)))
        self.shown = (bg, fg, idx)
        y0, x0 = (self.h - self.ny * self.ch) // 2, (self.w - self.nx * self.cw) // 2
        big = lambda a: np.repeat(np.repeat(a, self.ch, 0), self.cw, 1)  # noqa: E731
        back = big(bg).astype(np.float32)
        if video is not None and (self.look.detail > 0 or self.look.open > 0):
            v = video[y0:y0 + back.shape[0], x0:x0 + back.shape[1]].astype(np.float32)
            y = v @ LUMA.astype(np.float32)
            mean = big(cv2.resize(y, (self.nx, self.ny), interpolation=cv2.INTER_AREA))
            back *= (1 + self.look.detail * (np.clip((y + 12) / (mean + 12), 0.45, 1.7) - 1))[..., None]
            see_through = self.windows(regions, front) & ~frozen
            m = big(see_through)
            back[m] = DIM * v[m]
            # the letters over a window: ink or paper, against the video
            l = DIM * cv2.resize(y, (self.nx, self.ny), interpolation=cv2.INTER_AREA)[..., None]
            at = np.where(np.abs(l - ink) > np.abs(l - paper), p.ink, p.paper)
            fg = np.where(see_through[..., None], l + (at - l) * np.where(blank, 0.0, TEXT)[..., None], fg)
            idx = np.where(see_through & blank, self.index["·", 0, 0], idx)
            hide = see_through & blank  # no dots on the video
        else:
            hide = np.zeros(frozen.shape, bool)
        g = self.atlas[idx].transpose(0, 2, 1, 3).reshape(back.shape[:2]) * ~big(hide)
        pic = back + (big(fg) - back) * g[..., None]
        out = np.empty((self.h, self.w, 3), np.uint8)
        out[:] = np.clip(p.paper, 0, 255).astype(np.uint8)
        out[y0:y0 + pic.shape[0], x0:x0 + pic.shape[1]] = np.clip(pic, 0, 255)
        return out
