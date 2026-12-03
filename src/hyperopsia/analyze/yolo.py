"""YOLO detection + instance segmentation + tracking, and pose."""

from __future__ import annotations

from typing import Any

import numpy as np

from hyperopsia.analyze.base import Analyzer, FrameCtx, Obs
from hyperopsia.device import resolve_device, weights


def _load(name: str):
    from ultralytics import YOLO, settings

    settings.update({"sync": False})  # no telemetry
    return YOLO(weights(name))


def _conf(ctx: FrameCtx, base: float) -> float:
    """hallucination 0 → base threshold, 1 → 0.01 (report everything, mostly wrong)."""
    return base + (0.01 - base) * ctx.hallucination


class YoloSeg(Analyzer):
    name = "yolo"
    # nano seg is faster on M1 CPU than MPS (mask post-processing)
    defaults = {"model": "yolo26n-seg.pt", "imgsz": 640, "conf": 0.25, "track": True, "device": "cpu"}

    def __init__(self, opts: dict[str, Any]) -> None:
        super().__init__(opts)
        self.model = _load(self.opts["model"])
        self.device = resolve_device(self.opts["device"])

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        kw = dict(
            imgsz=self.opts["imgsz"], conf=_conf(ctx, self.opts["conf"]), device=self.device,
            verbose=False, max_det=int(100 + 400 * ctx.hallucination),
        )
        if self.opts["track"]:
            r = self.model.track(img, persist=True, tracker="bytetrack.yaml", **kw)[0]
        else:
            r = self.model.predict(img, **kw)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        s = ctx.scale
        xyxy = r.boxes.xyxy.cpu().numpy() * s
        cls = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [None] * len(cls)
        polys = r.masks.xy if r.masks is not None else [None] * len(cls)
        out = []
        for box, c, conf, tid, poly in zip(xyxy, cls, confs, ids, polys):
            pts = poly * s if poly is not None and len(poly) >= 3 else None
            out.append(Obs("box", label=r.names[c], conf=float(conf), box=tuple(map(float, box)),
                           points=pts, track_id=None if tid is None else int(tid)))
        return out


class YoloPose(Analyzer):
    name = "pose"
    defaults = {"model": "yolo26n-pose.pt", "imgsz": 640, "conf": 0.25, "device": "auto"}

    def __init__(self, opts: dict[str, Any]) -> None:
        super().__init__(opts)
        self.model = _load(self.opts["model"])
        self.device = resolve_device(self.opts["device"])

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        r = self.model.predict(
            img, imgsz=self.opts["imgsz"], conf=_conf(ctx, self.opts["conf"]), device=self.device, verbose=False,
        )[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return []
        kps = r.keypoints.data.cpu().numpy() * np.array([ctx.scale, ctx.scale, 1.0])
        xyxy = r.boxes.xyxy.cpu().numpy() * ctx.scale
        confs = r.boxes.conf.cpu().numpy()
        return [
            Obs("skeleton", label="person", conf=float(c), box=tuple(map(float, b)), points=k)
            for k, b, c in zip(kps, xyxy, confs)
        ]
