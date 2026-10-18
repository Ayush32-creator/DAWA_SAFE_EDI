"""Image degradations for synthetic prescriptions (Phase 5a): clean / medium / hard.

clean   flat-bed scan: no geometric change, faint paper texture, light JPEG
medium  slight tilt (1-3 deg), mild blur, uneven lighting, mild noise, JPEG 70-85
hard    stronger tilt (3-7 deg), strong blur, a shadow, a fold line, low resolution
        (downscale to 40-60% and back), phone noise, JPEG 35-60

Implemented with Pillow + NumPy only (CPU, no extra dependencies). Every random
choice comes from the generator passed in, so images are reproducible.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

DIFFICULTIES = ["clean", "medium", "hard"]


def _lighting(arr: np.ndarray, rng, strength: float) -> np.ndarray:
    h, w = arr.shape[:2]
    gx, gy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    a, b = rng.uniform(-1, 1, 2)
    grad = 1.0 - strength * (0.5 + 0.5 * (a * gx + b * gy) / (abs(a) + abs(b) + 1e-6))
    return arr * grad[..., None]


def _shadow(arr: np.ndarray, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    x0, angle = rng.uniform(0.2, 0.8) * w, rng.uniform(-0.6, 0.6)
    mask = (xx - x0 - angle * (yy - h / 2)) > 0
    dark = rng.uniform(0.55, 0.75)
    out = arr.copy()
    out[mask] *= dark
    return out


def _fold(arr: np.ndarray, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    y0 = int(rng.uniform(0.3, 0.7) * h)
    band = np.exp(-((np.arange(h) - y0) ** 2) / (2 * (rng.uniform(3, 8) ** 2)))
    out = arr * (1 - 0.35 * band)[:, None, None]
    shift = int(rng.integers(2, 6))                     # small misalignment across the fold
    out[y0:] = np.roll(out[y0:], shift, axis=1)
    return out


def _jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def degrade(img: Image.Image, difficulty: str, rng) -> tuple[Image.Image, dict]:
    """Return (degraded image, parameters used)."""
    p = {"difficulty": difficulty}
    if difficulty == "clean":
        arr = np.asarray(img, dtype=np.float32)
        arr += rng.normal(0, 2.0, arr.shape)
        q = int(rng.integers(90, 96))
        p.update(jpeg=q)
        return _jpeg(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), q), p
    hard = difficulty == "hard"
    angle = float(rng.uniform(3, 7) if hard else rng.uniform(1, 3)) * (1 if rng.random() < 0.5 else -1)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(235, 235, 230))
    blur = float(rng.uniform(1.4, 2.2) if hard else rng.uniform(0.5, 1.0))
    img = img.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img, dtype=np.float32)
    arr = _lighting(arr, rng, 0.45 if hard else 0.25)
    if hard:
        arr = _shadow(arr, rng)
        arr = _fold(arr, rng)
    noise = 9.0 if hard else 4.0
    arr += rng.normal(0, noise, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    scale = None
    if hard:
        scale = float(rng.uniform(0.4, 0.6))
        w, h = img.size
        img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    q = int(rng.integers(35, 61) if hard else rng.integers(70, 86))
    p.update(angle=round(angle, 2), blur=round(blur, 2), noise=noise, downscale=scale, jpeg=q,
             shadow=hard, fold=hard)
    return _jpeg(img, q), p
