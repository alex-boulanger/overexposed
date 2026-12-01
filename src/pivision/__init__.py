import os

__version__ = "0.1.0"

# must be set before torch is imported anywhere
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("YOLO_VERBOSE", "False")
