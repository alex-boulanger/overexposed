"""Recognition: open-vocabulary detection, per-box classification, CLIP scene tags, faces."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from hyperopsia.analyze.base import Analyzer, FrameCtx, Obs
from hyperopsia.analyze.yolo import _conf, _load
from hyperopsia.device import MODELS_DIR, fetch, resolve_device, weights

YOLOE_PF = "yoloe-26n-seg-pf.pt"  # prompt-free: ~4.6k classes (RAM++ tag list)


class YoloE(Analyzer):
    """Open-vocabulary detector with its built-in vocabulary: names everything it can."""

    name = "yoloe"
    defaults = {"model": YOLOE_PF, "imgsz": 640, "conf": 0.25, "device": "auto", "stride": 2}

    def __init__(self, opts: dict[str, Any]) -> None:
        super().__init__(opts)
        self.model = _load(self.opts["model"])
        self.device = resolve_device(self.opts["device"])

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        r = self.model.predict(img, imgsz=self.opts["imgsz"], conf=_conf(ctx, self.opts["conf"]), device=self.device,
                               verbose=False, max_det=int(100 + 400 * ctx.hallucination))[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy() * ctx.scale
        cls = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        return [Obs("box", label=r.names[c], conf=float(p), box=tuple(map(float, b))) for b, c, p in zip(xyxy, cls, confs)]


class Classify(Analyzer):
    """ImageNet top-k on the whole frame and on every detected box (yolo + yoloe)."""

    name = "cls"
    defaults = {"model": "yolo26n-cls.pt", "imgsz": 224, "device": "auto", "max_boxes": 8, "min_px": 16}

    def __init__(self, opts: dict[str, Any]) -> None:
        super().__init__(opts)
        self.model = _load(self.opts["model"])
        self.device = resolve_device(self.opts["device"])

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        h, w = img.shape[:2]
        boxes = [o for k in ("yolo", "yoloe") for o in ctx.results.get(k, []) if o.box is not None]
        boxes.sort(key=lambda o: -(o.box[2] - o.box[0]) * (o.box[3] - o.box[1]))
        crops, srcs = [img], [None]
        for o in boxes[: max(1, int(self.opts["max_boxes"] * ctx.density))]:
            x1, y1, x2, y2 = (int(round(v / ctx.scale)) for v in o.box)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if min(x2 - x1, y2 - y1) >= self.opts["min_px"]:
                crops.append(img[y1:y2, x1:x2])
                srcs.append(o)
        k = 3 + int(round(7 * ctx.hallucination))
        out = []
        for r, src in zip(self.model.predict(crops, imgsz=self.opts["imgsz"], device=self.device, verbose=False), srcs):
            p = r.probs.data.cpu().numpy()
            top = [(r.names[int(i)], float(p[i])) for i in np.argsort(-p)[:k]]
            out.append(Obs("labels", label=top[0][0], conf=top[0][1], box=None if src is None else src.box,
                           track_id=None if src is None else src.track_id,
                           data={"top": top, "of": "frame" if src is None else src.label}))
        return out


class Clip(Analyzer):
    """Zero-shot: rank the frame against every YOLOE vocabulary tag with CLIP."""

    name = "clip"
    defaults = {"model": "MobileCLIP-S1", "pretrained": "datacompdr", "device": "auto", "stride": 10,
                "top": 8, "prompt": "a photo of {}"}

    def __init__(self, opts: dict[str, Any]) -> None:
        super().__init__(opts)
        import open_clip
        import torch

        self.torch = torch
        self.device = resolve_device(self.opts["device"])
        name = self.opts["model"]
        model, self.pre = _open_clip(name, self.opts["pretrained"])
        self.model = model.eval().to(self.device)
        self.scale = float(model.logit_scale.detach().exp())
        self.tags = list(_load(YOLOE_PF).names.values())
        cache = MODELS_DIR / "clip" / f"tags-{name}-{len(self.tags)}.npy"
        if cache.exists():
            emb = np.load(cache)
        else:
            tok = open_clip.get_tokenizer(name)
            parts = []
            with torch.no_grad():
                for i in range(0, len(self.tags), 256):
                    t = tok([self.opts["prompt"].format(x) for x in self.tags[i : i + 256]]).to(self.device)
                    e = self.model.encode_text(t)
                    parts.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
            emb = np.concatenate(parts).astype(np.float32)
            np.save(cache, emb)
        self.text = torch.from_numpy(emb).to(self.device)

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        from PIL import Image

        torch = self.torch
        x = self.pre(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(self.device)
        with torch.no_grad():
            e = self.model.encode_image(x)
            sim = ((e / e.norm(dim=-1, keepdim=True)) @ self.text.T)[0]
            prob = (self.scale * sim).softmax(-1).cpu().numpy()
        sim = sim.cpu().numpy()
        n = int(self.opts["top"] * max(ctx.density, 0.25) * (1 + 2 * ctx.hallucination))
        idx = np.argsort(-prob)[:n]
        return [Obs("tags", label=self.tags[idx[0]], conf=float(prob[idx[0]]),
                    data={"top": [(self.tags[i], float(prob[i]), float(sim[i])) for i in idx], "vocab": len(self.tags)})]


def _open_clip(name: str, pretrained: str):
    """Load from models/clip without touching the network; download only the first time."""
    import open_clip
    from huggingface_hub import constants

    kw = dict(pretrained=pretrained, cache_dir=str(MODELS_DIR / "clip"))
    online = constants.HF_HUB_OFFLINE
    constants.HF_HUB_OFFLINE = True
    try:
        model, _, pre = open_clip.create_model_and_transforms(name, **kw)
    except Exception:  # not cached yet
        constants.HF_HUB_OFFLINE = online
        model, _, pre = open_clip.create_model_and_transforms(name, **kw)
    finally:
        constants.HF_HUB_OFFLINE = online
    return model, pre


class Faces(Analyzer):
    """YuNet face detector: box, 5 landmarks, score."""

    name = "faces"
    defaults = {"model": "face_detection_yunet_2023mar.onnx", "conf": 0.6,
                "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"}
    LANDMARKS = ("r_eye", "l_eye", "nose", "r_mouth", "l_mouth")

    def __init__(self, opts: dict[str, Any]) -> None:
        super().__init__(opts)
        path = fetch(self.opts["url"], self.opts["model"])
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # "Targets are not supported" noise
        self.det = cv2.FaceDetectorYN.create(path, "", (320, 320), self.opts["conf"])

    def __call__(self, img: np.ndarray, ctx: FrameCtx) -> list[Obs]:
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        self.det.setScoreThreshold(_conf(ctx, self.opts["conf"]))
        _, faces = self.det.detect(img)
        if faces is None:
            return []
        s = ctx.scale
        return [
            Obs("face", label="face", conf=float(f[14]), box=(f[0] * s, f[1] * s, (f[0] + f[2]) * s, (f[1] + f[3]) * s),
                points=f[4:14].reshape(5, 2) * s)
            for f in faces
        ]


__all__ = ["Classify", "Clip", "Faces", "YoloE", "weights"]
