"""Clean / skewed / noisy variants. Boxes move with the pixels so labels stay valid.

skewed: rotation by a small random angle (boxes transformed with the same matrix).
noisy:  Augraphy ink/paper/JPEG degradations plus blur (no geometry change, boxes untouched).
"""
from __future__ import annotations

import copy
import random

import cv2
import numpy as np
from augraphy import AugraphyPipeline, BrightnessTexturize, InkBleed, Jpeg, NoiseTexturize
from PIL import Image

VARIANTS = ("clean", "skewed", "noisy")


def _skew(img: np.ndarray, words: list[dict], rng: random.Random) -> tuple[np.ndarray, list[dict], float]:
    angle = rng.choice([-1, 1]) * rng.uniform(1.5, 5.0)
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    new = copy.deepcopy(words)
    for wd in new:
        x0, y0, x1, y1 = wd["box"]
        pts = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], dtype=float) @ m.T
        wd["box"] = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
    return out, new, angle


def _noisy(img: np.ndarray, rng: random.Random) -> np.ndarray:
    random.seed(rng.random())
    np.random.seed(rng.randint(0, 2**31 - 1))
    pipe = AugraphyPipeline(ink_phase=[InkBleed(p=1)],
                            paper_phase=[NoiseTexturize(p=1), BrightnessTexturize(p=1)],
                            post_phase=[Jpeg(p=1)])
    out = pipe(img)
    out = out["output"] if isinstance(out, dict) else out
    return cv2.GaussianBlur(out, (3, 3), rng.uniform(0.6, 1.4))


def make_variants(image: Image.Image, words: list[dict], rng: random.Random) -> dict[str, dict]:
    """Return {variant: {"image": PIL.Image, "words": [...], "angle": float}}."""
    arr = np.array(image)
    skewed, skew_words, angle = _skew(arr, words, rng)
    noisy = _noisy(arr, rng)
    to_pil = lambda a: Image.fromarray(a if a.ndim == 3 else cv2.cvtColor(a, cv2.COLOR_GRAY2RGB))
    return {
        "clean": {"image": image, "words": words, "angle": 0.0},
        "skewed": {"image": to_pil(skewed), "words": skew_words, "angle": angle},
        "noisy": {"image": to_pil(noisy), "words": words, "angle": 0.0},
    }
