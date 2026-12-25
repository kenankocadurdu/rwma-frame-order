"""Frame preprocessing: sector cropping -> square padding -> fixed resolution, uint8.

Cropping methods: ``motion`` (the largest region that changes over time; text, the ECG
trace and the gray scale are left out), ``sector`` (pixels that are bright in any
frame), ``none``.

The source text of this module is part of the cache identity; every change here creates
a new cache. ``PREPROCESS_VERSION`` is the human-readable version.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

__all__ = ["PREPROCESS_VERSION", "preprocess_frames", "code_sha256"]

PREPROCESS_VERSION = "1"


def _sector_box(frames: np.ndarray, threshold: int) -> tuple[int, int, int, int]:
    """Box of the pixels that exceed ``threshold`` in at least one frame."""
    active = frames.max(axis=0) > threshold
    ys, xs = np.nonzero(active)
    if ys.size == 0:
        return 0, frames.shape[1], 0, frames.shape[2]
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _motion_box(
    frames: np.ndarray, threshold: float = 6.0, min_area: float = 0.05
) -> tuple[int, int, int, int] | None:
    """Box of the largest region that changes over time (the ultrasound sector).

    Static text, the gray scale bar and the logo do not change; the thin ECG trace is
    removed by morphological opening. None if the component is smaller than the fraction
    ``min_area`` of the frame.
    """
    step = max(1, len(frames) // 32)
    std = frames[::step].astype(np.float32).std(axis=0)
    mask = (std > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = (int(v) for v in stats[i])
    if area < min_area * mask.size:
        return None
    return y, y + h, x, x + w


def preprocess_frames(
    frames: np.ndarray, size: int, crop: str = "sector", threshold: int = 10
) -> tuple[np.ndarray, dict[str, Any]]:
    """uint8 ``[T, H, W]`` -> uint8 ``[T, size, size]`` and the coordinate transform.

    The ``transform`` maps native image coordinates to cache coordinates:
    ``cache = (orig - [y0, x0] + [pad_top, pad_left]) * scale``. Masks are mapped with the
    same transform. There is no flip or rotation that would change the anatomy.
    """
    if frames.ndim != 3:
        raise ValueError(f"frames must be [T, H, W], got {frames.shape}")
    frames = np.asarray(frames, dtype=np.uint8)
    if crop == "motion":
        box = _motion_box(frames)
        y0, y1, x0, x1 = box if box is not None else _sector_box(frames, threshold)
    elif crop == "sector":
        y0, y1, x0, x1 = _sector_box(frames, threshold)
    elif crop == "none":
        y0, y1, x0, x1 = 0, frames.shape[1], 0, frames.shape[2]
    else:
        raise ValueError(f"unknown crop {crop!r}")
    roi = frames[:, y0:y1, x0:x1]
    h, w = roi.shape[1:]
    side = max(h, w)
    pad_top, pad_left = (side - h) // 2, (side - w) // 2
    square = np.zeros((roi.shape[0], side, side), dtype=np.uint8)
    square[:, pad_top : pad_top + h, pad_left : pad_left + w] = roi
    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    out = np.stack([cv2.resize(f, (size, size), interpolation=interp) for f in square])
    transform = {
        "crop_yx": [y0, y1, x0, x1],
        "pad_top_left": [pad_top, pad_left],
        "scale": size / side,
        "size": size,
    }
    return out, transform


def code_sha256() -> str:
    """SHA-256 of the source text of this module (for the cache identity)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
