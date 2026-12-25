"""RWMA statistics: metrics and uncertainty from a prediction table.

The prediction table has one row per (study, scheme, unit). Columns used:
``patient_id``, ``study_id``, ``unit``, ``y_true`` (class; NaN if not
evaluable), ``y_pred``, ``p_abnormal`` (1 - P(normal)), ``evaluable``.

* **Pooled macro-F1 (primary):** all predictions on evaluable units are pooled;
  the mean of the class F1 scores (normal and abnormal in the binary task).
* **Unit-mean macro-F1 (secondary):** the mean of the per-unit macro-F1 scores;
  a unit that lacks one of the classes is NA and is left out.
* **Uncertainty:** patient-cluster bootstrap (all studies and units of a patient
  are resampled together). For two models, paired cluster bootstrap: the same
  patient sample is applied to the difference of the two models. DeLong ignores
  clustering, so the AUC difference also uses the cluster bootstrap.
* Undefined values (single-class subset) are NaN; NaN draws are dropped from the
  bootstrap and the number of valid draws is reported.
* **Repeated k-fold:** the out-of-fold predictions of every replicate cover the
  same patients with the same reference labels. Each draw applies the same
  patient sample to all replicates, and the statistic is the mean over
  replicates. A draw is dropped if any replicate is undefined. In the Holm
  correction, m is the whole family; an undefined p counts as 1.
* **Unit prior reference:** pooled AUROC also rewards a model that ignores the
  video and only learns the differences in base rate between units. So a
  reference that gives each unit its prevalence in the training split is
  evaluated on the same test rows; a model has to beat it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from medai_metrics.agreement import cohen_kappa_score_safe, weighted_cohen_kappa

__all__ = [
    "BootstrapResult",
    "pooled_macro_f1",
    "unit_mean_macro_f1",
    "kappa",
    "auroc",
    "auprc",
    "per_unit_table",
    "cluster_bootstrap",
    "paired_cluster_bootstrap",
    "replicate_bootstrap",
    "paired_replicate_bootstrap",
    "confusion",
    "holm",
    "summarize",
    "unit_prior_baseline",
]

NAN = float("nan")


def _ev(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["evaluable"]]


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Mean F1 of both classes in the binary task; mean over the classes present in
    the reference in a graded task. NaN if the reference has a single class."""
    present = sorted(set(y_true.tolist()))
    if len(present) < 2:
        return NAN
    labels = list(range(n_classes)) if n_classes == 2 else present
    return float(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )


def pooled_macro_f1(df: pd.DataFrame, n_classes: int = 2) -> float:
    d = _ev(df)
    return _macro_f1(d["y_true"].to_numpy(int), d["y_pred"].to_numpy(int), n_classes)


def unit_mean_macro_f1(df: pd.DataFrame, n_classes: int = 2) -> tuple[float, int]:
    """``(mean, number of NA units)``."""
    d = _ev(df)
    scores = [
        _macro_f1(g["y_true"].to_numpy(int), g["y_pred"].to_numpy(int), n_classes)
        for _, g in d.groupby("unit", sort=True)
    ]
    valid = [s for s in scores if not math.isnan(s)]
    return (float(np.mean(valid)) if valid else NAN), len(scores) - len(valid)


def kappa(
    df: pd.DataFrame, ordinal: bool = False, n_classes: int | None = None
) -> float:
    """Cohen's κ; linearly weighted κ if ``ordinal``. For weighted κ the class list
    is fixed to ``range(n_classes)``, so that an unobserved middle class does not
    compress the distances."""
    d = _ev(df)
    if len(d) == 0:
        return NAN
    y, p = d["y_true"].to_numpy(int), d["y_pred"].to_numpy(int)
    if len(set(y.tolist()) | set(p.tolist())) < 2:
        return NAN
    if ordinal:
        labels = list(range(n_classes)) if n_classes else None
        return float(weighted_cohen_kappa(y, p, labels=labels))
    return float(cohen_kappa_score_safe(y, p))


def _binary(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    d = _ev(df)
    return (d["y_true"].to_numpy(int) > 0).astype(int), d["p_abnormal"].to_numpy(float)


def auroc(df: pd.DataFrame) -> float:
    y, p = _binary(df)
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else NAN


def auprc(df: pd.DataFrame) -> float:
    y, p = _binary(df)
    return float(average_precision_score(y, p)) if len(set(y.tolist())) == 2 else NAN


def confusion(df: pd.DataFrame, n_classes: int = 2) -> pd.DataFrame:
    """Confusion matrix on evaluable units (rows: reference, columns: prediction)."""
    d = _ev(df)
    labels = list(range(n_classes))
    m = confusion_matrix(
        d["y_true"].to_numpy(int), d["y_pred"].to_numpy(int), labels=labels
    )
    return pd.DataFrame(
        m,
        index=pd.Index(labels, name="y_true"),
        columns=pd.Index(labels, name="y_pred"),
    )


def per_unit_table(df: pd.DataFrame, n_classes: int = 2) -> pd.DataFrame:
    rows = []
    for unit, g in df.groupby("unit", sort=False):
        e = _ev(g)
        y = e["y_true"].to_numpy(int)
        rows.append(
            {
                "unit": unit,
                "n": int(len(e)),
                "n_abnormal": int((y > 0).sum()),
                "n_not_evaluable": int((~g["evaluable"]).sum()),
                "macro_f1": _macro_f1(y, e["y_pred"].to_numpy(int), n_classes),
                "auroc": auroc(g),
                "auprc": auprc(g),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- bootstrap
@dataclass
class BootstrapResult:
    point: float
    lo: float
    hi: float
    n_valid: int
    n_resamples: int

    def as_dict(self, prefix: str) -> dict[str, float]:
        d = asdict(self)
        return {
            prefix: d["point"],
            f"{prefix}_ci95_low": d["lo"],
            f"{prefix}_ci95_high": d["hi"],
            f"{prefix}_boot_valid": d["n_valid"],
        }


def _cluster_positions(
    df: pd.DataFrame, cluster: str
) -> tuple[np.ndarray, list[np.ndarray]]:
    ids = df[cluster].to_numpy()
    uniq = np.array(sorted(pd.unique(ids)))
    return uniq, [np.flatnonzero(ids == c) for c in uniq]


def cluster_bootstrap(
    df: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    cluster: str = "patient_id",
    n_resamples: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> BootstrapResult:
    """Percentile bootstrap that resamples clusters (patients) with replacement."""
    work = df.reset_index(drop=True)
    point = float(statistic(work))
    uniq, positions = _cluster_positions(work, cluster)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_resamples)
    for b in range(n_resamples):
        picks = rng.integers(0, len(uniq), size=len(uniq))
        stats[b] = statistic(work.take(np.concatenate([positions[i] for i in picks])))
    valid = stats[np.isfinite(stats)]
    if valid.size == 0:
        return BootstrapResult(point, NAN, NAN, 0, n_resamples)
    a = (1 - ci) / 2
    lo, hi = np.quantile(valid, [a, 1 - a])
    return BootstrapResult(point, float(lo), float(hi), int(valid.size), n_resamples)


def paired_cluster_bootstrap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    keys: tuple[str, ...] = ("patient_id", "study_id", "unit"),
    cluster: str = "patient_id",
    n_resamples: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict[str, float]:
    """``statistic(b) - statistic(a)``; both models with the same patient sample.

    Rows must match on ``keys`` (same test set); an unmatched row is an error.
    p value: two-sided, from the share of bootstrap differences on each side of zero
    (percentile method).
    """
    a, b = _align_pair(df_a, df_b, keys)
    point_a, point_b = float(statistic(a)), float(statistic(b))
    uniq, positions = _cluster_positions(a, cluster)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        picks = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([positions[j] for j in picks])
        diffs[i] = statistic(b.take(idx)) - statistic(a.take(idx))
    return {
        "a": point_a,
        "b": point_b,
        "diff": point_b - point_a,
        **_diff_interval(diffs, ci),
    }


def _align_pair(
    df_a: pd.DataFrame, df_b: pd.DataFrame, keys: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Order two prediction tables by ``keys``; raise an error unless they have the
    same units, reference labels and evaluability."""
    a = df_a.set_index(list(keys)).sort_index()
    b = df_b.set_index(list(keys)).sort_index()
    if not a.index.equals(b.index):
        raise ValueError(
            "paired comparison: the two prediction tables do not contain the same units"
        )
    # The same units are not enough: reference and evaluability must also match
    # (e.g. two models run with a different view set or exception policy).
    if not _same_truth(a, b):
        raise ValueError(
            "paired comparison: the two tables differ in reference labels or "
            "evaluable units"
        )
    return a.reset_index(), b.reset_index()


def _same_truth(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Whether two identically ordered tables agree on reference and evaluability."""
    return np.array_equal(
        a["y_true"].to_numpy(float), b["y_true"].to_numpy(float), equal_nan=True
    ) and np.array_equal(a["evaluable"].to_numpy(), b["evaluable"].to_numpy())


def _check_replicates(tables: list[pd.DataFrame], keys: tuple[str, ...]) -> None:
    """Require the same units, reference and evaluability in all replicates.

    In repeated k-fold all replicates come from the same data. Whether macro-F1 and
    AUROC are defined in a draw depends only on the reference, so for these metrics
    a draw is defined either in all replicates or in none.
    """
    ref = tables[0].set_index(list(keys)).sort_index()
    for t in tables[1:]:
        other = t.set_index(list(keys)).sort_index()
        if not other.index.equals(ref.index) or not _same_truth(ref, other):
            raise ValueError(
                "the replicates do not contain the same units with the same reference "
                "labels and evaluability"
            )


def _diff_interval(diffs: np.ndarray, ci: float) -> dict[str, float]:
    """Percentile CI and two-sided p from bootstrap differences (NaN draws dropped)."""
    valid = diffs[np.isfinite(diffs)]
    if valid.size == 0:
        return {"lo": NAN, "hi": NAN, "p": NAN, "n_valid": 0}
    q = (1 - ci) / 2
    lo, hi = np.quantile(valid, [q, 1 - q])
    p = min(1.0, 2 * min((valid <= 0).mean(), (valid >= 0).mean()))
    return {"lo": float(lo), "hi": float(hi), "p": float(p), "n_valid": int(valid.size)}


def _replicate_positions(
    tables: list[pd.DataFrame], cluster: str
) -> tuple[np.ndarray, list[list[np.ndarray]]]:
    """Common cluster list of the replicates and row positions per cluster in each."""
    if not tables:
        raise ValueError("at least one replicate is required")
    uniq, positions = None, []
    for t in tables:
        u, pos = _cluster_positions(t, cluster)
        if uniq is None:
            uniq = u
        elif not np.array_equal(u, uniq):
            raise ValueError(
                "the replicates do not contain the same patient set; cannot bootstrap jointly"
            )
        positions.append(pos)
    return uniq, positions


def replicate_bootstrap(
    tables: list[pd.DataFrame],
    statistic: Callable[[pd.DataFrame], float],
    keys: tuple[str, ...] = ("patient_id", "study_id", "unit"),
    cluster: str = "patient_id",
    n_resamples: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict[str, Any]:
    """CI of the replicate mean: each draw uses one patient sample for all replicates.

    The point estimate is the mean of the statistic over the replicates. Replicates
    must contain the same units, reference and evaluability, matched on ``keys``. A
    draw is dropped if any replicate is undefined (NaN). With one replicate the
    result equals :func:`cluster_bootstrap`.
    """
    work = [t.reset_index(drop=True) for t in tables]
    uniq, positions = _replicate_positions(work, cluster)
    _check_replicates(work, keys)
    per_rep = [float(statistic(t)) for t in work]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples)
    for b in range(n_resamples):
        picks = rng.integers(0, len(uniq), size=len(uniq))
        draws[b] = np.mean(
            [
                statistic(t.take(np.concatenate([pos[i] for i in picks])))
                for t, pos in zip(work, positions, strict=True)
            ]
        )
    valid = draws[np.isfinite(draws)]
    out: dict[str, Any] = {
        "point": float(np.mean(per_rep)),
        "replicates": per_rep,
        "n_resamples": n_resamples,
        "n_valid": int(valid.size),
    }
    if valid.size == 0:
        return {**out, "lo": NAN, "hi": NAN}
    q = (1 - ci) / 2
    lo, hi = np.quantile(valid, [q, 1 - q])
    return {**out, "lo": float(lo), "hi": float(hi)}


def paired_replicate_bootstrap(
    tables_a: list[pd.DataFrame],
    tables_b: list[pd.DataFrame],
    statistic: Callable[[pd.DataFrame], float],
    keys: tuple[str, ...] = ("patient_id", "study_id", "unit"),
    cluster: str = "patient_id",
    n_resamples: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Difference of the replicate means of two models, ``mean(b) - mean(a)``.

    Replicate ``r`` uses the same split and seed in both models; rows must match on
    ``keys``. Each draw applies the same patient sample to all replicates of both
    models; a draw is dropped if any replicate is undefined.
    p = 2·min(P(Δ* ≤ 0), P(Δ* ≥ 0)), capped at 1. With one replicate the result
    equals :func:`paired_cluster_bootstrap`.
    """
    if len(tables_a) != len(tables_b):
        raise ValueError("the two models have different numbers of replicates")
    pairs = [_align_pair(a, b, keys) for a, b in zip(tables_a, tables_b, strict=True)]
    uniq, positions = _replicate_positions([a for a, _ in pairs], cluster)
    _check_replicates(
        [a for a, _ in pairs], keys
    )  # the b tables are aligned with the a tables
    rep_a = [float(statistic(a)) for a, _ in pairs]
    rep_b = [float(statistic(b)) for _, b in pairs]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        picks = rng.integers(0, len(uniq), size=len(uniq))
        per_rep = []
        for (a, b), pos in zip(pairs, positions, strict=True):
            idx = np.concatenate([pos[j] for j in picks])
            per_rep.append(statistic(b.take(idx)) - statistic(a.take(idx)))
        diffs[i] = np.mean(per_rep)
    return {
        "a": float(np.mean(rep_a)),
        "b": float(np.mean(rep_b)),
        "diff": float(np.mean(rep_b) - np.mean(rep_a)),
        "replicate_diffs": [b - a for a, b in zip(rep_a, rep_b, strict=True)],
        "n_resamples": n_resamples,
        **_diff_interval(diffs, ci),
    }


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p values; m is the whole family.

    An undefined (NaN) p counts as 1 in the correction: m does not shrink, so the
    other tests are not corrected less strictly. The adjusted p of that test stays
    NaN.
    """
    m = len(pvalues)
    filled = [1.0 if math.isnan(p) else p for p in pvalues]
    order = sorted(range(m), key=lambda i: filled[i])
    adjusted = [NAN] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * filled[i]))
        if not math.isnan(pvalues[i]):
            adjusted[i] = running
    return adjusted


def n_studies(df: pd.DataFrame) -> int:
    """Number of studies: ``(patient_id, study_id)`` pairs, since a ``study_id`` can
    repeat across patients."""
    return int(len(df[["patient_id", "study_id"]].drop_duplicates()))


def summarize(
    df: pd.DataFrame,
    n_classes: int,
    ordinal: bool,
    n_resamples: int,
    seed: int,
) -> dict[str, float]:
    """Summary for one scheme: point estimates + patient-cluster bootstrap CI."""
    ev = _ev(df)
    y = ev["y_true"].to_numpy(int)
    out: dict[str, float] = {
        "n_patients": int(df["patient_id"].nunique()),
        "n_studies": n_studies(df),
        "n_units_evaluable": int(len(ev)),
        "n_units_not_evaluable": int((~df["evaluable"]).sum()),
        "n_abnormal": int((y > 0).sum()),
        "prevalence": float((y > 0).mean()) if len(y) else NAN,
    }
    f1 = cluster_bootstrap(
        df, lambda d: pooled_macro_f1(d, n_classes), n_resamples=n_resamples, seed=seed
    )
    au = cluster_bootstrap(df, auroc, n_resamples=n_resamples, seed=seed)
    out.update(f1.as_dict("macro_f1"))
    out.update(au.as_dict("auroc"))
    out["auprc"] = auprc(df)
    out["kappa"] = kappa(df, ordinal=ordinal, n_classes=n_classes)
    out["unit_mean_macro_f1"], out["unit_mean_na_units"] = unit_mean_macro_f1(
        df, n_classes
    )
    return out


def unit_prior_baseline(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Write the unit's abnormal rate in the training split as the test probability.

    This reference model ignores the video: ``p_abnormal`` = abnormal share among the
    evaluable training rows of that unit; ``y_pred`` = share > 0.5 (binary task). A
    unit not seen in training gets the overall training rate.
    """
    ev = _ev(train)
    y = (ev["y_true"].to_numpy(float) > 0).astype(float)
    overall = float(y.mean()) if len(y) else 0.0
    prev = pd.Series(y, index=ev["unit"].to_numpy()).groupby(level=0).mean()
    out = test.copy()
    out["p_abnormal"] = out["unit"].map(prev).fillna(overall).astype(float)
    out["y_pred"] = (out["p_abnormal"] > 0.5).astype(int)
    return out
