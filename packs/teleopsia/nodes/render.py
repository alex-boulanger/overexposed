"""teleopsia as a node: the video as depth surfaces in grey space, seen from a camera that isn't quite where it was
filmed.

From pivision's teleopsia CLI. Changes: it reads the chain's window (already at the canvas size), writes a silent
lossless video at the window's rate, and has no glitch overlay of its own (chain glitch/datamosh after it)."""

from __future__ import annotations

from collections import deque
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from core.lib.ink import bgr
from core.lib.media import VideoWriter, read_frames
from core.node import Ctx

from . import blocks, splat
from .camera import Camera, motion
from .cloud import Cloud
from .depth import NEAR, Depth
from .look import Look
from .things import Things

LOSSLESS = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]
DEPTH_EVERY = 2  # frames between two depth estimates, at 24 fps (the colours are new every frame)
STEP = 2  # px between two points (at 1080)
LUMA = np.array([0.114, 0.587, 0.299], np.float32)
REMEMBER = 2  # frames between two ghosts kept, at 24 fps
PAST = 2 ** 0.5  # the colour starts half a stop past white (between, it is white)
CUT = 35.0


def _whole(moved: np.ndarray, things: np.ndarray) -> np.ndarray:
    """What moved (small) → grown a little, and a thing the model outlines counts whole when any of it moved."""
    h, w = moved.shape
    m = cv2.dilate(moved.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    t = cv2.resize(things, (w, h), interpolation=cv2.INTER_AREA) > 0.5
    n, label = cv2.connectedComponents(t.astype(np.uint8))
    if n > 1:
        hit = np.unique(label[m & t])
        m |= np.isin(label, hit[hit > 0])
    return m


def _expose(light: np.ndarray, hot: tuple[int, int, int] | None = None) -> tuple[np.ndarray, float]:
    """Summed light → the picture: up to white as it is, then white (blown out); with a colour, half a stop on, that
    colour. → (picture, share blown out)."""
    out = np.minimum(light, 255).astype(np.uint8)
    y = light @ LUMA
    if hot is None:
        return out, float((y >= 255).mean())
    over = y > 255 * PAST
    out[over] = hot
    return out, float(over.mean())


def render(ctx: Ctx, src: Path, out: Path, *, angle: float = 10.0, trail: float = 2.0, exposure: float = 0.5,
           key: float = 0.8, colour: str | None = None, data: bool = True, lag: int = 0, words: bool = False,
           look: Look | None = None, fog: bool = True) -> Path:
    size, seed, FPS = ctx.size, ctx.seed, ctx.fps
    DEPTH = max(1, round(DEPTH_EVERY * FPS / 24))
    KEEP = max(1, round(REMEMBER * FPS / 24))
    look = look or Look()
    lag = int(round(lag))  # (a preset draws it as a number)
    hot = bgr(colour) if colour else None
    bl = blocks.draw(np.random.default_rng([seed, 1]))  # its own stream: the camera's drift doesn't move
    if True:
        cam = Camera(angle, FPS, np.random.default_rng(seed))
        step = max(1, round(STEP * min(size) / 1080))
        cloud, depth = Cloud(size, step, back=look.back, mesh=look.mesh, grey=look.grey), Depth()
        cloud.style(look.pixel, look.colour, look.hue, bl.colours, look.outline)
        keyer = splat.Key(key, look.mask, look.slice)
        seen = Things(size)
        past = blocks.Ghosts(size, bl, 1.0, 1 + (1 / NEAR - 1) * look.depth) if data and trail > 0 else None
        said = None
        if words:
            from .words import Words

            said = Words(size, cloud.f)
        frames = read_frames(src, width=size[0], height=size[1], fps=FPS, duration=ctx.duration + 1)
        z, prev, last_grey = None, None, None
        shapes: deque[np.ndarray] = deque(maxlen=lag + 1)  # the shapes of the last frames: the oldest is used
        void, blown, ghosted, turned = [], [], [], []
        layers = max(1, int(trail * FPS / KEEP))
        # a thing still for the whole trail: each ghost adds its share, all together `exposure` stops
        gain = (2 ** exposure - 1) / max(1, sum(1 - k / layers for k in range(layers)))
        with closing(frames), VideoWriter(out, width=size[0], height=size[1], fps=FPS, codec_args=LOSSLESS) as w:
            for i, img in enumerate(frames):
                if i >= ctx.frames:
                    break
                if i % 8 == 0:
                    ctx.progress(i / ctx.frames)
                g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size[0] // 4, size[1] // 4), interpolation=cv2.INTER_AREA)
                cut = last_grey is not None and float(np.abs(g.astype(np.float32) - last_grey).mean()) >= CUT
                small_moved, flow = (motion(last_grey, g, FPS) if last_grey is not None and not cut else (None, None))
                last_grey = g
                moved = (cv2.resize(_whole(small_moved, seen.mask).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
                         if small_moved is not None else np.zeros((size[1], size[0]), bool))
                if z is None or cut or i % DEPTH == 0:
                    z = depth(img, cut)
                    seen(img, cut)
                if cut:
                    shapes.clear()
                shapes.append(1 + (z - 1) * look.depth)  # the relief, deeper or shallower
                shape = shapes[0]  # with a lag, the shape of a few frames ago under today's colours
                yaw, pitch = cam.step(small_moved, flow)
                turned.append(abs(yaw))
                keyer.update(shape, cut)
                keep, near, dist = keyer.maps(shape, seen.mask)
                kept = shape[keep >= 0.5]
                pivot = float(np.median(kept if kept.size else shape))  # the cloud turns round the middle of what is left
                pic = cloud.surface(img, shape, keep, near, yaw, pitch, pivot, dist)  # now: the video itself, sharp
                pts = cloud.points(img, shape, moved) if trail > 0 else None  # the past: soft splats
                pts = keyer(pts, seen.at(pts, cloud.f)) if pts is not None else None
                if trail > 0:
                    cloud.age(1 / FPS)
                    if fog:
                        light = pic.astype(np.float32) + 255 * cloud.ghosts(yaw, pitch, pivot, trail, gain)
                        pic, over = _expose(light, hot)
                        blown.append(over)
                    if past is not None:  # seen from where it was filmed: the blocks don't turn with the cloud
                        cloud.ghosts(0.0, 0.0, pivot, trail, gain)
                        pic = past.draw(pic, cloud.data, np.where(keep >= 0.5, shape, np.inf))  # what is there now: what is kept
                        ghosted.append(float(past.shown.mean()))
                    if i % KEEP == 0:
                        cloud.remember(pts, trail, layers)
                if said is not None:
                    said.see(img, shape, FPS)
                    pic = said.draw(pic, yaw, pitch, pivot)
                w.write(pic)
                void.append(float(cloud.void.mean()))
    return out
