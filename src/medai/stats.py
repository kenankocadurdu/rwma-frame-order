"""Task-agnostic statistics helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["bootstrap_ci"]


def bootstrap_ci(
    values: list[float],
    n_boot: int,
    seed: int = 0,
    alpha: float = 0.05,
    groups: Sequence | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of ``values``.

    With ``groups`` (one label per value, e.g. the subject of each frame) whole
    groups are resampled: the values of a group are drawn together, so the
    interval reflects sampling of new groups when values within a group are
    dependent. Each replicate is the mean over all values of the drawn groups,
    so the point estimate it brackets stays the plain mean of ``values``.
    """
    if len(values) < 2 or n_boot <= 0:
        m = float(np.mean(values)) if values else 0.0
        return (m, m)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    if groups is None:
        means = [
            float(np.mean(rng.choice(arr, size=arr.size, replace=True)))
            for _ in range(n_boot)
        ]
    else:
        if len(groups) != arr.size:
            raise ValueError(
                f"groups has {len(groups)} labels for {arr.size} values; "
                "one label per value is needed."
            )
        index: dict = {}  # group label -> position, in order of appearance
        inverse = np.array([index.setdefault(g, len(index)) for g in groups])
        sums = np.bincount(inverse, weights=arr)
        counts = np.bincount(inverse)
        k = sums.size
        if k < 2:  # one group: nothing to resample
            m = float(arr.mean())
            return (m, m)
        means = []
        for _ in range(n_boot):
            drawn = rng.integers(0, k, size=k)
            means.append(float(sums[drawn].sum() / counts[drawn].sum()))
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))
