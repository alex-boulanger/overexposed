"""Model weights (in ~/Documents/overexposed/models) and the device to run them on."""

from functools import cache

from core.paths import MODELS as MODELS_DIR


@cache
def best_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(device: str) -> str:
    return best_device() if device == "auto" else device


def weights(name: str) -> str:
    """Local path for a model file; ultralytics downloads it there on first use."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return str(MODELS_DIR / name)


def fetch(url: str, name: str) -> str:
    """Local path for a non-ultralytics model file, downloaded once into models/."""
    path = MODELS_DIR / name
    if not path.exists():
        import urllib.request

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return str(path)


YOLOE_PF = "yoloe-26n-seg-pf.pt"  # prompt-free YOLOE: 4585 words, with masks


def yolo(name: str):
    """An ultralytics model by file name, from models/ (downloaded there on first use). No telemetry."""
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    return YOLO(weights(name))
