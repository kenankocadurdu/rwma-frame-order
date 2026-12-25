"""Inter-rater agreement and classification-quality metrics.

Supports both integer and string labels. When ``labels`` is not provided the
class order is deterministic (sorted union of observed labels). Empty inputs
and length mismatches raise ``ValueError``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

__all__ = [
    "resolve_labels",
    "cohen_kappa_score_safe",
    "weighted_cohen_kappa",
    "confusion_matrix_safe",
    "per_class_prf",
    "macro_f1",
    "weighted_f1",
    "classification_report_safe",
]


def _validate_pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[NDArray, NDArray]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.size == 0 or yp.size == 0:
        raise ValueError("Inputs must be non-empty.")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true has {yt.shape[0]}, y_pred has {yp.shape[0]}."
        )
    return yt, yp


def resolve_labels(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    labels: Sequence | None = None,
) -> list:
    """Return a deterministic label ordering.

    If ``labels`` is provided it is used verbatim; otherwise the sorted union
    of observed labels is returned.
    """
    if labels is not None:
        return list(labels)
    combined = set(np.asarray(y_true).tolist()) | set(np.asarray(y_pred).tolist())
    return sorted(combined)


def cohen_kappa_score_safe(
    y_true: ArrayLike, y_pred: ArrayLike, labels: Sequence | None = None
) -> float:
    """Cohen's kappa with explicit, deterministic label handling."""
    yt, yp = _validate_pair(y_true, y_pred)
    resolved = resolve_labels(yt, yp, labels)
    return float(cohen_kappa_score(yt, yp, labels=resolved))


def weighted_cohen_kappa(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    labels: Sequence | None = None,
    weights: str = "linear",
) -> float:
    """Weighted Cohen's kappa (``weights`` is ``"linear"`` or ``"quadratic"``)."""
    yt, yp = _validate_pair(y_true, y_pred)
    resolved = resolve_labels(yt, yp, labels)
    return float(cohen_kappa_score(yt, yp, labels=resolved, weights=weights))


def confusion_matrix_safe(
    y_true: ArrayLike, y_pred: ArrayLike, labels: Sequence | None = None
) -> tuple[NDArray, list]:
    """Confusion matrix together with the resolved label order."""
    yt, yp = _validate_pair(y_true, y_pred)
    resolved = resolve_labels(yt, yp, labels)
    cm = confusion_matrix(yt, yp, labels=resolved)
    return cm, resolved


def per_class_prf(
    y_true: ArrayLike, y_pred: ArrayLike, labels: Sequence | None = None
) -> dict:
    """Per-class precision / recall / F1 / support keyed by label."""
    yt, yp = _validate_pair(y_true, y_pred)
    resolved = resolve_labels(yt, yp, labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        yt, yp, labels=resolved, zero_division=0
    )
    report: dict = {}
    for i, label in enumerate(resolved):
        report[label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
    return report


def macro_f1(
    y_true: ArrayLike, y_pred: ArrayLike, labels: Sequence | None = None
) -> float:
    """Unweighted mean of per-class F1 scores."""
    yt, yp = _validate_pair(y_true, y_pred)
    resolved = resolve_labels(yt, yp, labels)
    return float(f1_score(yt, yp, labels=resolved, average="macro", zero_division=0))


def weighted_f1(
    y_true: ArrayLike, y_pred: ArrayLike, labels: Sequence | None = None
) -> float:
    """Support-weighted mean of per-class F1 scores."""
    yt, yp = _validate_pair(y_true, y_pred)
    resolved = resolve_labels(yt, yp, labels)
    return float(f1_score(yt, yp, labels=resolved, average="weighted", zero_division=0))


def classification_report_safe(
    y_true: ArrayLike, y_pred: ArrayLike, labels: Sequence | None = None
) -> dict:
    """Combined agreement report (per-class PRF, macro/weighted F1, kappa)."""
    yt, yp = _validate_pair(y_true, y_pred)
    resolved = resolve_labels(yt, yp, labels)
    return {
        "labels": resolved,
        "per_class": per_class_prf(yt, yp, resolved),
        "macro_f1": macro_f1(yt, yp, resolved),
        "weighted_f1": weighted_f1(yt, yp, resolved),
        "cohen_kappa": cohen_kappa_score_safe(yt, yp, resolved),
    }
