"""Draw the two synthetic test images. Deterministic; the PNGs are kept in tests/reference/."""
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "tests/reference"


def scene(h, w, seed):
    rng = np.random.default_rng(seed)
    a = np.linspace(60, 200, w, dtype=np.float32)[None, :, None] * np.ones((h, 1, 3), np.float32)
    a[..., 0] *= np.linspace(1.1, 0.7, h, dtype=np.float32)[:, None]  # blue fades downwards (BGR)
    a = a.clip(0, 255).astype(np.uint8)
    cv2.rectangle(a, (w // 10, h // 6), (w // 3, h // 2), (30, 40, 190), -1)       # red block
    cv2.circle(a, (int(w * 0.7), int(h * 0.35)), h // 7, (200, 120, 30), -1)       # blue disc
    cv2.ellipse(a, (w // 2, int(h * 0.8)), (w // 4, h // 12), 20, 0, 360, (40, 200, 230), -1)  # yellow ellipse
    cv2.line(a, (0, h - 5), (w - 1, h // 2), (15, 15, 15), 3)
    return (a + rng.normal(0, 3, a.shape)).clip(0, 255).astype(np.uint8)


if __name__ == "__main__":
    cv2.imwrite(str(OUT / "scene.png"), scene(240, 320, 1))
    cv2.imwrite(str(OUT / "odd_size.png"), scene(211, 157, 2))
