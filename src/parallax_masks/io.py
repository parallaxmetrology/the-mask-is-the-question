"""Opening pictures."""
from pathlib import Path

import cv2
import numpy as np


def load(path, long_side=1024):
    """Open a picture as RGB uint8, with its long side set to `long_side` pixels (None keeps its own size).

    Several masks work at a fixed scale in pixels, so pictures are only comparable at the same size.
    """
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if img is None:
        raise ValueError(f"not a picture this can open: {path}")
    if img.ndim == 3 and img.shape[2] == 4:  # show transparent areas as white
        top = 65535 if img.dtype == np.uint16 else 255
        a = img[..., 3:].astype(np.float32) / top
        bgr = np.round((img[..., :3].astype(np.float32) / top * a + 1 - a) * 255).astype(np.uint8)
    else:
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if long_side:
        s = long_side / max(bgr.shape[:2])
        size = max(1, round(bgr.shape[1] * s)), max(1, round(bgr.shape[0] * s))
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
