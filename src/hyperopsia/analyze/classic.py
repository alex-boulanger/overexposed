"""Classic OpenCV: optical flow, edges, corners, ORB, Hough lines, palette, scene stats."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from hyperopsia.analyze.base import Analyzer, FrameCtx, Obs


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


class Flow(Analyzer):
    """Dense optical flow (DIS). Emits the field at reduced res + a px→output factor."""

    name = "flow"
    defaults = {"scale": 0.5}

    def __init__(self, opts: dict[str, Any]) -> None:
        super().__init__(opts)
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.prev: np.ndarray | None = None

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        sc = self.opts["scale"]
        g = _gray(cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA))
        prev, self.prev = self.prev, g
        if prev is None or prev.shape != g.shape:
            return []
        field = self.dis.calc(prev, g, None)
        factor = ctx.scale / sc
        mag = np.linalg.norm(field, axis=2) * factor
        return [Obs("flow", data={"field": field, "factor": factor,
                                  "mean_px": float(mag.mean()), "max_px": float(mag.max())})]


class Edges(Analyzer):
    name = "edges"

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        e = cv2.Canny(cv2.GaussianBlur(_gray(img), (3, 3), 0), 60, 160)
        return [Obs("edges", data={"mask": e, "ratio": float((e > 0).mean())})]


class Corners(Analyzer):
    name = "corners"
    defaults = {"max": 100}

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        n = max(1, int(self.opts["max"] * ctx.density))
        pts = cv2.goodFeaturesToTrack(_gray(img), maxCorners=n, qualityLevel=0.01, minDistance=6)
        if pts is None:
            return []
        return [Obs("points", label="corner", points=pts.reshape(-1, 2) * ctx.scale)]


class Orb(Analyzer):
    """ORB keypoints matched against the previous frame: real frame-to-frame displacement vectors."""

    name = "orb"
    defaults = {"max": 150, "max_dist": 48}

    def __init__(self, opts: dict[str, Any]) -> None:
        super().__init__(opts)
        self.orb = cv2.ORB_create(nfeatures=self.opts["max"])
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev: tuple[np.ndarray, np.ndarray] | None = None  # (points, descriptors)

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        self.orb.setMaxFeatures(max(1, int(self.opts["max"] * ctx.density)))
        kps, desc = self.orb.detectAndCompute(_gray(img), None)
        if not kps:
            self.prev = None
            return []
        s = ctx.scale
        pts = np.array([(k.pt[0] * s, k.pt[1] * s, k.size * s, k.angle, k.response) for k in kps], np.float32)
        matches = np.zeros((0, 5), np.float32)  # x0, y0 → x1, y1, hamming
        if self.prev is not None and desc is not None and self.prev[1] is not None:
            ms = [m for m in self.matcher.match(self.prev[1], desc) if m.distance <= self.opts["max_dist"]]
            if ms:
                matches = np.array([(*self.prev[0][m.queryIdx, :2], *pts[m.trainIdx, :2], m.distance) for m in ms], np.float32)
        self.prev = (pts, desc)
        return [Obs("keypoints", label="orb", points=pts, data={"matches": matches})]


class Lines(Analyzer):
    name = "lines"
    defaults = {"max": 60}

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        e = cv2.Canny(_gray(img), 80, 200)
        segs = cv2.HoughLinesP(e, 1, np.pi / 180, threshold=40, minLineLength=25, maxLineGap=6)
        if segs is None:
            return []
        segs = segs.reshape(-1, 4)[: max(1, int(self.opts["max"] * ctx.density))]
        return [Obs("segments", label="hough", points=segs.astype(np.float32) * ctx.scale)]


class Palette(Analyzer):
    name = "palette"
    defaults = {"stride": 6, "k": 6}

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        px = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
        k = self.opts["k"]
        cv2.setRNGSeed(int(ctx.rng.integers(1 << 30)))
        _, labels, centers = cv2.kmeans(
            px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0), 2, cv2.KMEANS_PP_CENTERS
        )
        share = np.bincount(labels.ravel(), minlength=k) / len(labels)
        order = np.argsort(-share)
        return [Obs("palette", data={"colors": centers[order].astype(np.uint8), "share": share[order]})]


class Stats(Analyzer):
    name = "stats"

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        g = _gray(img)
        hist = cv2.calcHist([g], [0], None, [256], [0, 256]).ravel()
        p = hist[hist > 0] / hist.sum()
        b, gr, r = cv2.split(img.astype(np.float32))
        rg, yb = r - gr, 0.5 * (r + gr) - b
        colorfulness = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
        chans = np.stack([cv2.calcHist([img], [c], None, [32], [0, 256]).ravel() for c in range(3)])
        return [Obs("stats", data={
            "luma": float(g.mean() / 255),
            "contrast": float(g.std() / 128),
            "entropy": float(-(p * np.log2(p)).sum()),
            "sharpness": float(cv2.Laplacian(g, cv2.CV_32F).var()),
            "colorfulness": float(colorfulness),
            "hist": chans / chans.max(),
        })]
