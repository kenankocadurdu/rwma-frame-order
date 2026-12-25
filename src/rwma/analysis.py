"""Repeated k-fold analysis.

The analysis is defined by a YAML file (``configs/analysis/*.yaml``): models, seeds,
number of folds, primary contrast, Holm family and bootstrap settings. The code
fixes no contrast.

* Per model: mean over the replicates; for metrics with a CI, a patient-cluster
  bootstrap shared across replicates; spread across replicates (min, max, SD).
* Contrast: difference of the replicate means of two models, same shared bootstrap;
  the primary test without Holm, Holm within the family; per-replicate differences
  are descriptive.
* The unit prior (``unit_prior``) is reported on the same rows and with the same
  metrics as the models.
* Descriptive: per-replicate summary (with its own CIs), region table, confusion
  matrix.
* Spec without tests (descriptive): ``primary`` and the family may be empty; if
  ``ci_metrics`` is empty, no CI is given either.
* Evaluation with options: a group ``{model, evaluation: {name, options}}`` refers to
  the ``eval_<name>/`` evaluation of the same runs. ``descriptive`` gives differences
  with a CI, without test or p. ``prediction_change`` gives the per-unit prediction
  change between two evaluations of the same runs (label-free): mean, median,
  quartiles and maximum of |ΔP(abnormal)|, per replicate and with the units of all
  replicates pooled. The predictions of the groups in ``same_as_default`` must be
  byte-identical to those in ``eval/`` (order control). Evaluation code and
  environment must match across all groups (``check_consistency``).
* Descriptive subgroups and patient level: ``subgroups`` measures the patients of the
  groups in the run record (inside, outside) separately from the same OOF
  predictions; ``patient_level`` counts a patient as positive if any evaluable unit
  is abnormal (labels and predictions separately). Neither has a CI or a test. The
  reference row of the patient-level table (``all_positive``) is the constant
  prediction that calls every one of the same patients positive; it has the same
  metrics and does not vary across replicates. ``patient_level_outside`` also gives
  the table for the patients outside the named subgroups.
* Equivalence margin: if ``equivalence_margin`` (δ) is given, the CI of the primary
  difference is read in three ways: entirely inside (−δ, δ) (``within_margin``),
  entirely outside, i.e. reaching δ in one direction (``beyond_margin``), or partly
  outside (inconclusive). The two columns are at the end of the contrast table. This
  is a reading rule, not a separate test; p and CI do not change.
* Groups with their own parameters: ``model.params`` of the groups in
  ``distinct_model_params`` may differ from the others (e.g. the video encoder of
  ``rwma_mv_r2plus1d``); the rest of the config must still match, and these groups
  cannot be part of the primary test or the family. Their parameters are in
  ``analysis.json`` (``model_params``), their names in ``summary.md``.

Outputs are written to the ``out`` directory; ``summary.md`` holds only tables of
numbers, without interpretation. Output produced with ``allow_dirty`` carries
``allow_dirty: true`` in ``analysis.json`` and is marked as not reportable at the top
of ``summary.md``.

Synthetic labels: if the ``label_source`` column of the predictions is ``SYNTHETIC``,
the analysis runs only with ``allow_synthetic``; the output carries
``synthetic_labels: true`` in ``analysis.json`` and is marked as not reportable at
the top of ``summary.md``. Runs with synthetic and real labels are not analyzed
together; predictions without a ``label_source`` column are rejected.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from medai.reporting import markdown_table
from medai.reproducibility import capture_run_context, editable_repos, require_clean
from rwma import stats
from rwma.config import parse_task_params
from rwma.cv import (
    KEYS,
    REQUIRED_REPOS,
    CvError,
    CvRun,
    Evaluation,
    build_oof,
    check_consistency,
    check_grid,
    load_run,
    run_model_name,
    unit_prior_oof,
)
from rwma.order_control import ORDER_SCHEME
from rwma.schema import LabelSource

__all__ = [
    "AnalysisSpec",
    "Contrast",
    "ModelRef",
    "Pair",
    "load_spec",
    "run_analysis",
    "synthetic_labels",
    "ALL_PATIENTS",
    "ALL_POSITIVE",
    "BASELINE",
]

SYNTHETIC = LabelSource.SYNTHETIC.value

#: Group name of the unit prior reference (cannot be used as a model name).
BASELINE = "unit_prior"
#: Reference row of the patient-level table: the constant prediction that calls every
#: one of the same patients positive (cannot be used as a model name).
ALL_POSITIVE = "all_positive"
#: ``cohort`` value of the whole-cohort rows in the patient-level table.
ALL_PATIENTS = "all"
#: Metrics for which a bootstrap CI can be given.
CI_METRICS = ("macro_f1", "auroc")
#: Metrics for which the replicate mean is given for every group.
POINT_METRICS = ("macro_f1", "auroc", "auprc", "kappa", "unit_mean_macro_f1")


@dataclass(frozen=True)
class Contrast:
    """Difference ``b − a`` in the metric ``metric``."""

    a: str
    b: str
    metric: str


@dataclass(frozen=True)
class Pair:
    """Two evaluations of the same runs: groups ``a`` and ``b`` (prediction change)."""

    a: str
    b: str


@dataclass(frozen=True)
class ModelRef:
    """Runs of a group: ``model.name`` and, if any, the evaluation with options."""

    model: str
    evaluation: Evaluation | None = None


def _model_ref(label: str, value: Any) -> ModelRef:
    if isinstance(value, str):
        return ModelRef(value)
    if (
        not isinstance(value, dict)
        or set(value) - {"model", "evaluation"}
        or not isinstance(value.get("model"), str)
    ):
        raise ValueError(f"{label}: model.name or {{model, evaluation}} expected")
    ev = value.get("evaluation")
    if ev is None:
        return ModelRef(value["model"])
    if (
        not isinstance(ev, dict)
        or set(ev) != {"name", "options"}
        or not isinstance(ev["name"], str)
        or not isinstance(ev["options"], dict)
        or not ev["options"]
    ):
        raise ValueError(
            f"{label}: evaluation {{name, options}} expected, with non-empty options"
        )
    return ModelRef(value["model"], Evaluation(ev["name"], dict(ev["options"])))


def _ref_key(ref: ModelRef) -> tuple[str, str | None]:
    ev = ref.evaluation
    return ref.model, None if ev is None else json.dumps(asdict(ev), sort_keys=True)


@dataclass
class AnalysisSpec:
    name: str
    #: name in the report -> model.name, or {model, evaluation: {name, options}}
    models: dict[str, Any]
    seeds: list[int]
    n_folds: int
    primary: Contrast | None = None  # None: no primary test (descriptive spec)
    family: list[Contrast] = field(default_factory=list)
    #: differences with a CI, without test or p
    descriptive: list[Contrast] = field(default_factory=list)
    #: prediction change between two evaluations of the same runs
    prediction_change: list[Pair] = field(default_factory=list)
    #: groups whose predictions must be byte-identical to those in eval/
    same_as_default: list[str] = field(default_factory=list)
    ci_metrics: list[str] = field(default_factory=lambda: list(CI_METRICS))
    scheme: str | None = None  # None: the runs' primary_scheme
    n_resamples: int = 2000
    bootstrap_seed: int = 0
    ci: float = 0.95
    require_data_manifest: bool = True
    #: editable packages whose record and commit SHA are required
    required_repos: list[str] = field(default_factory=lambda: list(REQUIRED_REPOS))
    note: str | None = None  # goes to the top of summary.md
    #: descriptive subgroup tables: names of the ``groups`` in the run record
    #: (``task_params.report_groups``); no CI or test
    subgroups: list[str] = field(default_factory=list)
    #: descriptive patient-level table: a patient is positive if any evaluable unit is
    #: abnormal; no CI or test. The reference row (``all_positive``) comes with the table
    patient_level: bool = False
    #: the patient-level table is also given for patients outside the named subgroups
    #: (``groups``); models and predictions are the same, only the patients differ
    patient_level_outside: list[str] = field(default_factory=list)
    #: equivalence margin δ of the primary contrast: if the CI of the difference lies
    #: entirely inside (−δ, δ), no difference larger than δ was observed; None: no margin
    equivalence_margin: float | None = None
    #: groups whose ``model.params`` may differ from the others (e.g. a model with another
    #: encoder); they are not a controlled pair and cannot be part of the primary test or
    #: the family. Empty: all models have the same parameters
    distinct_model_params: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if BASELINE in self.models:
            raise ValueError(f"{BASELINE!r} is a name reserved for the unit prior")
        if ALL_POSITIVE in self.models:
            raise ValueError(
                f"{ALL_POSITIVE!r} is a name reserved for the patient-level reference row"
            )
        refs = self.model_refs()
        if len({_ref_key(r) for r in refs.values()}) != len(refs):
            raise ValueError(
                "each (model.name, evaluation) must be mapped to exactly one name"
            )
        if len(set(self.seeds)) != len(self.seeds) or not self.seeds:
            raise ValueError("seeds must be a non-empty list without duplicates")
        if self.n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        if not self.required_repos:
            raise ValueError("required_repos must not be empty (code identity check)")
        unknown = set(self.ci_metrics) - set(CI_METRICS)
        if unknown:
            raise ValueError(f"no CI available for metric: {sorted(unknown)}")
        tests = [self.primary] if self.primary is not None else []
        for c in [*tests, *self.family, *self.descriptive]:
            if c.a == c.b or {c.a, c.b} - set(self.models):
                raise ValueError(
                    f"invalid contrast {c}: models are {sorted(self.models)}"
                )
            if c.metric not in CI_METRICS:
                raise ValueError(
                    f"contrast metric {c.metric!r}; expected one of {CI_METRICS}"
                )
        for pair in self.prediction_change:
            if pair.a == pair.b or {pair.a, pair.b} - set(self.models):
                raise ValueError(f"invalid prediction change {pair}")
            if refs[pair.a].model != refs[pair.b].model:
                raise ValueError(
                    f"prediction change {pair}: both groups must be runs of the same model"
                )
        for label in self.same_as_default:
            if label not in refs or refs[label].evaluation is None:
                raise ValueError(
                    f"same_as_default {label!r}: expected a group with an evaluation with options"
                )
        for key in ("subgroups", "patient_level_outside"):
            names = getattr(self, key)
            if (
                not isinstance(names, list)
                or not all(isinstance(s, str) and s for s in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError(
                    f"{key} must be a list of subgroup names without duplicates"
                )
        if not isinstance(self.patient_level, bool):
            raise ValueError("patient_level must be true or false")
        if self.patient_level_outside and not self.patient_level:
            raise ValueError(
                "patient_level_outside is only allowed with patient_level: true"
            )
        margin = self.equivalence_margin
        if margin is not None:
            if (
                isinstance(margin, bool)
                or not isinstance(margin, int | float)
                or not math.isfinite(margin)
                or margin <= 0
            ):
                raise ValueError(
                    f"equivalence_margin must be a positive number ({margin!r})"
                )
            if self.primary is None:
                raise ValueError(
                    "equivalence_margin is only allowed with a primary contrast"
                )
        distinct = self.distinct_model_params
        if (
            not isinstance(distinct, list)
            or len(set(distinct)) != len(distinct)
            or set(distinct) - set(self.models)
        ):
            raise ValueError(
                "distinct_model_params must be a list of groups in the spec, without duplicates"
            )
        if distinct:
            if len(
                {refs[d].model for d in distinct}
                & {refs[g].model for g in set(refs) - set(distinct)}
            ):
                raise ValueError(
                    "distinct_model_params: the same model.name cannot be both in a group with "
                    "its own parameters and in a group with shared parameters"
                )
            for c in tests + list(self.family):
                if {c.a, c.b} & set(distinct):
                    raise ValueError(
                        f"distinct_model_params group in a tested contrast ({c}): "
                        "a model with a different encoder is not a controlled pair"
                    )

    @property
    def distinct_models(self) -> set[str]:
        """``model.name`` of the ``distinct_model_params`` groups."""
        refs = self.model_refs()
        return {refs[d].model for d in self.distinct_model_params}

    def model_refs(self) -> dict[str, ModelRef]:
        return {label: _model_ref(label, v) for label, v in self.models.items()}


def load_spec(path: str | Path) -> AnalysisSpec:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(raw) - {f.name for f in fields(AnalysisSpec)}
    if unknown:
        raise ValueError(f"unknown key in analysis spec: {sorted(unknown)}")
    primary = raw.get("primary")
    raw["primary"] = None if primary is None else Contrast(**primary)
    for key, cls in (
        ("family", Contrast),
        ("descriptive", Contrast),
        ("prediction_change", Pair),
    ):
        raw[key] = [cls(**c) for c in raw.get(key) or []]
    return AnalysisSpec(**raw)


# ------------------------------------------------------------------ computation
def _metric_fns(n_classes: int, ordinal: bool) -> dict[str, Any]:
    return {
        "macro_f1": lambda d: stats.pooled_macro_f1(d, n_classes),
        "auroc": stats.auroc,
        "auprc": stats.auprc,
        "kappa": lambda d: stats.kappa(d, ordinal=ordinal, n_classes=n_classes),
        "unit_mean_macro_f1": lambda d: stats.unit_mean_macro_f1(d, n_classes)[0],
    }


def _group_row(
    group: str,
    tables: list[pd.DataFrame],
    spec: AnalysisSpec,
    fns: dict[str, Any],
    n_classes: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {"group": group, "n_replicates": len(tables)}
    for m in POINT_METRICS:
        reps = np.array([fns[m](t) for t in tables], dtype=float)
        row[m] = float(reps.mean())
        if m in spec.ci_metrics:
            res = stats.replicate_bootstrap(
                tables,
                fns[m],
                n_resamples=spec.n_resamples,
                seed=spec.bootstrap_seed,
                ci=spec.ci,
            )
            row.update(
                {
                    f"{m}_ci_low": res["lo"],
                    f"{m}_ci_high": res["hi"],
                    f"{m}_boot_valid": res["n_valid"],
                }
            )
        row[f"{m}_rep_min"] = float(reps.min())
        row[f"{m}_rep_max"] = float(reps.max())
        row[f"{m}_rep_sd"] = float(reps.std(ddof=1)) if len(reps) > 1 else math.nan
    # NA units depend on the reference; OOF covers the same patients in every replicate
    row["unit_mean_na_units"] = stats.unit_mean_macro_f1(tables[0], n_classes)[1]
    return row


CONTRAST_COLUMNS = [
    "role",
    "a",
    "b",
    "metric",
    "mean_a",
    "mean_b",
    "diff",
    "ci_low",
    "ci_high",
    "p",
    "n_valid",
    "n_resamples",
]
#: three-way reading of the margin; at the end of the table, after ``p_holm``
MARGIN_COLUMNS = ["within_margin", "beyond_margin"]


def _within_margin(lo: float, hi: float, margin: float | None) -> bool | float:
    """Whether the CI lies entirely inside (−δ, δ); NaN without a margin or a CI."""
    if margin is None or not (math.isfinite(lo) and math.isfinite(hi)):
        return math.nan
    return bool(-margin < lo and hi < margin)


def _beyond_margin(lo: float, hi: float, margin: float | None) -> bool | float:
    """Whether the CI lies entirely outside (−δ, δ), i.e. reaches δ in one direction;
    NaN without a margin or if the CI is undefined."""
    if margin is None or not (math.isfinite(lo) and math.isfinite(hi)):
        return math.nan
    return bool(lo >= margin or hi <= -margin)


def _contrasts(
    spec: AnalysisSpec, groups: dict[str, list[pd.DataFrame]], fns: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Primary test, family (Holm) and descriptive differences (``p`` NaN, no test)."""
    rows, per_rep = [], []
    roles = [("primary", spec.primary)] if spec.primary is not None else []
    roles += [("family", c) for c in spec.family]
    roles += [("descriptive", c) for c in spec.descriptive]
    for role, c in roles:
        res = stats.paired_replicate_bootstrap(
            groups[c.a],
            groups[c.b],
            fns[c.metric],
            n_resamples=spec.n_resamples,
            seed=spec.bootstrap_seed,
            ci=spec.ci,
        )
        rows.append(
            {
                "role": role,
                "a": c.a,
                "b": c.b,
                "metric": c.metric,
                "mean_a": res["a"],
                "mean_b": res["b"],
                "diff": res["diff"],
                "ci_low": res["lo"],
                "ci_high": res["hi"],
                "p": math.nan if role == "descriptive" else res["p"],
                "n_valid": res["n_valid"],
                "n_resamples": res["n_resamples"],
            }
        )
        per_rep += [
            {"role": role, "a": c.a, "b": c.b, "metric": c.metric, "seed": s, "diff": d}
            for s, d in zip(spec.seeds, res["replicate_diffs"], strict=True)
        ]
    df = pd.DataFrame(rows, columns=CONTRAST_COLUMNS)
    family = df["role"] == "family"
    df["p_holm"] = math.nan
    if family.any():
        df.loc[family, "p_holm"] = stats.holm(df.loc[family, "p"].tolist())
    margins = [spec.equivalence_margin if r == "primary" else None for r in df["role"]]
    for col, read in zip(MARGIN_COLUMNS, (_within_margin, _beyond_margin), strict=True):
        df[col] = [
            read(lo, hi, m)
            for lo, hi, m in zip(df["ci_low"], df["ci_high"], margins, strict=True)
        ]
    reps = pd.DataFrame(per_rep, columns=["role", "a", "b", "metric", "seed", "diff"])
    return df, reps


#: Columns of the |ΔP(abnormal)| distribution; the mean is in ``mean_abs_dp``.
DP_COLUMNS = ["median_abs_dp", "q1_abs_dp", "q3_abs_dp", "max_abs_dp"]


def _dp_stats(dp: pd.Series, changed: pd.Series) -> dict[str, float]:
    """Mean, median, quartiles (linear interpolation) and maximum of the absolute
    P(abnormal) change; fraction of changed predictions. All NaN without units."""
    if dp.empty:
        return dict.fromkeys(["mean_abs_dp", "changed_pred", *DP_COLUMNS], math.nan)
    q = dp.quantile([0.25, 0.5, 0.75])
    return {
        "mean_abs_dp": float(dp.mean()),
        "changed_pred": float(changed.mean()),
        "median_abs_dp": float(q.loc[0.5]),
        "q1_abs_dp": float(q.loc[0.25]),
        "q3_abs_dp": float(q.loc[0.75]),
        "max_abs_dp": float(dp.max()),
    }


def _prediction_change(
    spec: AnalysisSpec, groups: dict[str, list[pd.DataFrame]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Absolute P(abnormal) change and fraction of changed predictions between two
    evaluations of the same runs, on evaluable units. The first table is per replicate;
    the second pools the units of all replicates for each pair (the mean can hide a
    heavy tail, so the distribution is given too)."""
    rows, pooled = [], []
    for pair in spec.prediction_change:
        dps, changes = [], []
        for s, a, b in zip(spec.seeds, groups[pair.a], groups[pair.b], strict=True):
            m = a.merge(b, on=KEYS, suffixes=("_a", "_b"), validate="one_to_one")
            if len(m) != len(a) or len(m) != len(b):
                raise CvError(f"{pair.a} and {pair.b} do not contain the same units")
            if not m["evaluable_a"].equals(m["evaluable_b"]):
                raise CvError(f"{pair.a} and {pair.b} differ in evaluability")
            ev = m[m["evaluable_a"].astype(bool)]
            dp = (ev["p_abnormal_b"] - ev["p_abnormal_a"]).abs()
            changed = ev["y_pred_a"] != ev["y_pred_b"]
            dps.append(dp)
            changes.append(changed)
            rows.append(
                {
                    "a": pair.a,
                    "b": pair.b,
                    "seed": s,
                    "n_units": int(len(ev)),
                    **_dp_stats(dp, changed),
                }
            )
        pooled.append(
            {
                "a": pair.a,
                "b": pair.b,
                "n_units": int(sum(len(d) for d in dps)),
                **_dp_stats(
                    pd.concat(dps, ignore_index=True),
                    pd.concat(changes, ignore_index=True),
                ),
            }
        )
    stats_columns = ["mean_abs_dp", "changed_pred", *DP_COLUMNS]
    return (
        pd.DataFrame(rows, columns=["a", "b", "seed", "n_units", *stats_columns]),
        pd.DataFrame(pooled, columns=["a", "b", "n_units", *stats_columns]),
    )


SUBGROUP_PARTS = ("inside", "outside")


def _group_members(
    names: list[str], task: dict[str, Any] | None
) -> dict[str, set[str]]:
    """Patients of the subgroups. Membership comes from the run record
    (``task_params.report_groups``, the same in all runs, ``check_consistency``); a name
    that is not in the record is an error."""
    members = (task or {}).get("groups") or {}
    missing = [s for s in names if s not in members]
    if missing:
        raise CvError(
            f"subgroup not in the run record: {missing} (task_params.report_groups)"
        )
    return {s: set(members[s]) for s in names}


def _subgroups(
    spec: AnalysisSpec,
    groups: dict[str, list[pd.DataFrame]],
    task: dict[str, Any] | None,
    fns: dict[str, Any],
) -> pd.DataFrame:
    """Descriptive subgroup table: for each group and subgroup, the patients of the
    subgroup (``inside``) and the others (``outside``) are measured separately from the
    same OOF predictions; replicate mean and min–max. No CI or test."""
    members = _group_members(spec.subgroups, task)
    rows = []
    for g, tables in groups.items():
        for name, inside in members.items():
            for part in SUBGROUP_PARTS:
                parts = [
                    t[t["patient_id"].isin(inside) == (part == "inside")]
                    for t in tables
                ]
                ev = parts[0][parts[0]["evaluable"].astype(bool)]
                row: dict[str, Any] = {
                    "group": g,
                    "subgroup": name,
                    "part": part,
                    "n_patients": int(parts[0]["patient_id"].nunique()),
                    "n_units": int(len(ev)),
                    "n_abnormal": int((ev["y_true"] > 0).sum()),
                }
                for m in POINT_METRICS:
                    reps = np.array([fns[m](t) for t in parts], dtype=float)
                    row[m] = float(reps.mean())
                    row[f"{m}_rep_min"] = float(reps.min())
                    row[f"{m}_rep_max"] = float(reps.max())
                rows.append(row)
    return pd.DataFrame(rows)


PATIENT_COLUMNS = [
    "group",
    "cohort",
    "seed",
    "n_patients",
    "n_positive",
    "tp",
    "fp",
    "tn",
    "fn",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "accuracy",
]


def _ratio(num: int, den: int) -> float:
    return num / den if den else math.nan


def _patient_counts(y: pd.Series, p: pd.Series) -> dict[str, Any]:
    """Counts and metrics for per-patient label ``y`` and prediction ``p`` (both
    positive or not); a metric with a zero denominator is NaN."""
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    tn, fn = int((~y & ~p).sum()), int((y & ~p).sum())
    return {
        "n_patients": int(len(y)),
        "n_positive": int(y.sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "precision": _ratio(tp, tp + fp),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": _ratio(tp + tn, len(y)),
    }


def _patient_level(
    spec: AnalysisSpec,
    groups: dict[str, list[pd.DataFrame]],
    task: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Descriptive patient-level table (for comparison with the literature): a patient
    is positive if any evaluable unit is abnormal; labels and predictions are
    aggregated separately (prediction: argmax, no threshold). Per replicate TP, FP, TN,
    FN, sensitivity, specificity, precision, F1 (positive class) and accuracy. No CI
    or test.

    Reference row (``all_positive``): the constant prediction that calls every one of
    the same patients positive, with the same metrics. The patient set and the
    patient-level labels must be the same in all groups and replicates (so the row does
    not vary across replicates); otherwise ``CvError``.

    ``patient_level_outside``: after the whole-cohort rows, the same table for the
    patients outside each named subgroup (``cohort`` column)."""
    cohorts: dict[str, set[str]] = {ALL_PATIENTS: set()}
    for name, members in _group_members(spec.patient_level_outside, task).items():
        cohorts[f"{name} outside"] = members
    rows = []
    for cohort, left_out in cohorts.items():
        rows += _patient_rows(spec, groups, cohort, left_out)
    return pd.DataFrame(rows, columns=PATIENT_COLUMNS)


def _patient_rows(
    spec: AnalysisSpec,
    groups: dict[str, list[pd.DataFrame]],
    cohort: str,
    left_out: set[str],
) -> list[dict[str, Any]]:
    """Rows of ``_patient_level`` for one patient set: the patients not in
    ``left_out``, followed by the reference row of those patients."""
    rows = []
    labels: pd.Series | None = None
    for g, tables in groups.items():
        for s, t in zip(spec.seeds, tables, strict=True):
            ev = t[t["evaluable"].astype(bool) & ~t["patient_id"].isin(left_out)]
            by = ev.groupby("patient_id").agg(
                y=("y_true", lambda v: bool((v > 0).any())),
                p=("y_pred", lambda v: bool((v > 0).any())),
            )
            y, p = by["y"].astype(bool), by["p"].astype(bool)
            if labels is None:
                labels = y
            elif not y.equals(labels):
                # the message carries no patient identifier
                raise CvError(
                    f"patient-level labels or patient set of group {g!r} (seed {s}) differ "
                    "from the others; the reference row is computed on the same patients"
                )
            rows.append(
                {"group": g, "cohort": cohort, "seed": s, **_patient_counts(y, p)}
            )
    if labels is not None:
        reference = _patient_counts(labels, pd.Series(True, index=labels.index))
        rows += [
            {"group": ALL_POSITIVE, "cohort": cohort, "seed": s, **reference}
            for s in spec.seeds
        ]
    return rows


def synthetic_labels(runs: list[CvRun]) -> bool:
    """Whether the runs' predictions use synthetic labels; a mix, or predictions
    without a ``label_source`` column, raise ``CvError``."""
    marks = set()
    for run in runs:
        if "label_source" not in run.predictions:
            raise CvError(f"{run.run_dir}: no label_source column in the predictions")
        marks.add(bool((run.predictions["label_source"] == SYNTHETIC).any()))
    if len(marks) > 1:
        raise CvError("runs with synthetic and real labels are not analyzed together")
    return marks == {True}


def run_analysis(
    spec: AnalysisSpec,
    run_dirs: list[str | Path],
    out_dir: str | Path,
    allow_dirty: bool = False,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Check the grid, build the OOF tables, write the summary and the contrasts."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise CvError(f"output directory is not empty: {out_dir}")
    if not allow_dirty:
        require_clean(editable_repos())  # the analysis code must be committed too

    refs = spec.model_refs()
    model_of = [run_model_name(d) for d in run_dirs]
    unknown = sorted(set(model_of) - {r.model for r in refs.values()})
    if unknown:
        raise CvError(f"runs of a model that is not in the analysis spec: {unknown}")
    by_group = {
        label: [
            load_run(d, spec.scheme, r.evaluation)
            for d, m in zip(run_dirs, model_of, strict=True)
            if m == r.model
        ]
        for label, r in refs.items()
    }
    grids = {
        label: check_grid(runs, [refs[label].model], spec.seeds, spec.n_folds)
        for label, runs in by_group.items()
    }
    runs = [r for group in by_group.values() for r in group]
    synthetic = synthetic_labels(runs)
    if synthetic and not allow_synthetic:
        raise CvError(
            "predictions use synthetic labels; they are analyzed only with "
            "--allow-synthetic, for development, and the output is not reportable"
        )
    # without groups with their own parameters, the argument is not passed
    distinct = (
        {"distinct_params": spec.distinct_models} if spec.distinct_model_params else {}
    )
    identity = check_consistency(
        runs, spec.require_data_manifest, allow_dirty, spec.required_repos, **distinct
    )
    for label in spec.same_as_default:  # order control
        for r in by_group[label]:
            if load_run(r.run_dir, spec.scheme).predictions_sha256 != (
                r.predictions_sha256
            ):
                raise CvError(
                    f"{r.run_dir}: {label!r} predictions are not byte-identical to "
                    "eval/predictions.csv"
                )
    ref = runs[0]
    scheme = spec.scheme or ref.config["task_params"]["anatomy"]["primary_scheme"]
    _, _, grading = parse_task_params(ref.config["task_params"])
    n_classes = len(grading.classes)
    fns = _metric_fns(n_classes, grading.ordinal)

    groups: dict[str, list[pd.DataFrame]] = {
        label: [build_oof(grids[label][(r.model, s)]) for s in spec.seeds]
        for label, r in refs.items()
    }
    first = next(iter(refs))
    groups[BASELINE] = [
        unit_prior_oof(grids[first][(refs[first].model, s)], oof)
        for s, oof in zip(spec.seeds, groups[first], strict=True)
    ]

    models = pd.DataFrame(
        [_group_row(g, t, spec, fns, n_classes) for g, t in groups.items()]
    )
    models.insert(
        1, "model", [refs[g].model if g in refs else BASELINE for g in models["group"]]
    )
    models.insert(
        2, "evaluation", [_evaluation_name(refs.get(g)) for g in models["group"]]
    )
    contrasts, contrast_reps = _contrasts(spec, groups, fns)
    change, change_pooled = _prediction_change(spec, groups)
    subgroup_table = (
        _subgroups(spec, groups, identity.get("task"), fns) if spec.subgroups else None
    )
    patient_table = (
        _patient_level(spec, groups, identity.get("task"))
        if spec.patient_level
        else None
    )
    # without a metric with a CI there is no per-replicate CI either (descriptive spec)
    rep_resamples = spec.n_resamples if spec.ci_metrics else 0

    replicates, per_unit, confusion = [], [], []
    for g, tables in groups.items():
        for s, t in zip(spec.seeds, tables, strict=True):
            summ = stats.summarize(
                t, n_classes, grading.ordinal, rep_resamples, spec.bootstrap_seed
            )
            replicates.append({"group": g, "seed": s, **summ})
            per_unit.append(stats.per_unit_table(t, n_classes).assign(group=g, seed=s))
            cm = stats.confusion(t, n_classes).stack().rename("n").reset_index()
            confusion.append(cm.assign(group=g, seed=s))
    replicates = pd.DataFrame(replicates)
    per_unit = pd.concat(per_unit, ignore_index=True)
    unit_mean = (
        per_unit.groupby(["group", "unit"], sort=False)[
            ["n", "n_abnormal", "macro_f1", "auroc", "auprc"]
        ]
        .mean()
        .reset_index()
    )
    confusion = pd.concat(confusion, ignore_index=True)
    run_table = pd.DataFrame(
        [
            {
                "run_dir": str(r.run_dir),
                "model": r.model,
                "seed": r.seed,
                "fold": r.fold,
                "mlflow_run_id": r.mlflow_run_id,
                "checkpoint_sha256": r.checkpoint_sha256,
                "predictions_sha256": r.predictions_sha256,
                "group": label,
                "evaluation": r.evaluation,
                "split_recorded": r.split_recorded,
            }
            for label, r in sorted(
                ((label, r) for label, group in by_group.items() for r in group),
                key=lambda x: (x[1].key, x[1].evaluation or ""),
            )
        ]
    )
    n_run_dirs = len({r.run_dir for r in runs})

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "oof").mkdir()
    for g, tables in groups.items():
        for s, t in zip(spec.seeds, tables, strict=True):
            t.to_csv(out_dir / "oof" / f"{g}_seed{s}.csv", index=False)
    for name, df in (
        ("models", models),
        ("contrasts", contrasts),
        ("contrast_replicates", contrast_reps),
        ("replicates", replicates),
        ("per_unit", per_unit),
        ("per_unit_mean", unit_mean),
        ("confusion", confusion),
        ("runs", run_table),
        *(
            [
                ("prediction_change", change),
                ("prediction_change_pooled", change_pooled),
            ]
            if spec.prediction_change
            else []
        ),
        *([("subgroups", subgroup_table)] if subgroup_table is not None else []),
        *([("patient_level", patient_table)] if patient_table is not None else []),
    ):
        df.to_csv(out_dir / f"{name}.csv", index=False)
    context = capture_run_context(
        spec.bootstrap_seed, lock_files=ref.config["tracking"].get("lock_files", [])
    )
    (out_dir / "analysis_context.json").write_text(json.dumps(context, indent=2))
    result = {
        "spec": asdict(spec),
        "allow_dirty": allow_dirty,  # True: development output, not reportable
        "synthetic_labels": synthetic,  # True: synthetic labels, not reportable
        "scheme": scheme,
        "n_runs": n_run_dirs,
        "n_evaluations": len(runs),
        "identity": identity,
        "models": models.to_dict(orient="records"),
        "contrasts": contrasts.to_dict(orient="records"),
        "prediction_change": change.to_dict(orient="records"),
        "prediction_change_pooled": change_pooled.to_dict(orient="records"),
        "subgroups": (
            [] if subgroup_table is None else subgroup_table.to_dict(orient="records")
        ),
        "patient_level": (
            [] if patient_table is None else patient_table.to_dict(orient="records")
        ),
        "interpretations": INTERPRETATIONS,
    }
    if spec.distinct_model_params:  # which group was trained with which parameters
        result["model_params"] = {
            label: by_group[label][0].config["model"].get("params") for label in refs
        }
    (out_dir / "analysis.json").write_text(json.dumps(_jsonable(result), indent=2))
    (out_dir / "summary.md").write_text(
        _summary_md(
            spec,
            scheme,
            identity,
            n_run_dirs,
            models,
            contrasts,
            contrast_reps,
            replicates,
            unit_mean,
            allow_dirty,
            change=change,
            change_pooled=change_pooled,
            n_evaluations=len(runs),
            synthetic=synthetic,
            subgroups=subgroup_table,
            patients=patient_table,
            unit_word=(
                "Region"
                if scheme == ref.config["task_params"]["anatomy"]["primary_scheme"]
                else "Unit"
            ),
        )
    )
    return result


def _evaluation_name(ref: ModelRef | None) -> str | None:
    return None if ref is None or ref.evaluation is None else ref.evaluation.name


#: How the implementation resolves points that the analysis spec leaves open.
INTERPRETATIONS = [
    "Unit prior: its training rows are the `train` part of each fold's split "
    "manifest (validation excluded).",
    "Shared bootstrap: a draw is discarded if the statistic of any replicate is "
    "undefined; the mean is always the mean over all replicates.",
    "Holm: a test in the family with undefined p (no valid draw) counts as p = 1; "
    "m remains the family size, and the adjusted p of that test is NA.",
]


def _jsonable(obj: Any) -> Any:
    """NaN -> None; numpy numbers -> Python numbers (valid JSON)."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


# ---------------------------------------------------------------- summary.md
def _span(row: Any, m: str) -> str:
    """Replicate mean and min–max."""
    return f"{_f(row[m])} ({_f(row[f'{m}_rep_min'])}–{_f(row[f'{m}_rep_max'])})"


def _subgroup_lines(table: pd.DataFrame) -> list[str]:
    view = pd.DataFrame(
        {
            "Group": table["group"],
            "Subgroup": table["subgroup"],
            "Part": table["part"],
            "Patients": table["n_patients"],
            "Units": table["n_units"],
            "Abnormal": table["n_abnormal"],
            "Macro-F1": [_span(r, "macro_f1") for _, r in table.iterrows()],
            "AUROC": [_span(r, "auroc") for _, r in table.iterrows()],
            "κ": [_span(r, "kappa") for _, r in table.iterrows()],
        }
    )
    return [
        "## Subgroups (descriptive)",
        "",
        markdown_table(view),
        "",
        "From the same OOF predictions; the patients of the subgroup (inside) and the "
        "others (outside) are measured separately. Value: replicate mean (min–max); NA "
        "if the metric is undefined in any replicate. No CI or test; patient numbers are "
        "small when interpreting subgroup differences.",
        "",
    ]


def _patient_view(table: pd.DataFrame) -> pd.DataFrame:
    metrics = ("sensitivity", "specificity", "precision", "f1", "accuracy")
    rows = []
    for g, part in table.groupby("group", sort=False):
        row: dict[str, Any] = {
            "Group": g,
            "Patients": int(part["n_patients"].iloc[0]),
            "Positive": int(part["n_positive"].iloc[0]),
        }
        names = ("Sensitivity", "Specificity", "Precision", "F1", "Accuracy")
        for m, name in zip(metrics, names, strict=True):
            # an undefined replicate (e.g. precision without positive predictions) propagates
            # NA; same rule as in the subgroup table
            reps = part[m].to_numpy(dtype=float)
            row[name] = (
                f"{_f(float(reps.mean()))} "
                f"({_f(float(reps.min()))}–{_f(float(reps.max()))})"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _patient_lines(table: pd.DataFrame, n_seeds: int) -> list[str]:
    views = {c: _patient_view(part) for c, part in table.groupby("cohort", sort=False)}
    lines = [
        "## Patient level (descriptive)",
        "",
        markdown_table(views.pop(ALL_PATIENTS)),
        "",
        "A patient is positive if any evaluable unit is abnormal (labels and predictions "
        f"separately; prediction by argmax). Value: mean of {n_seeds} replicates "
        "(min–max); NA if the metric is undefined in any replicate (replicate values are "
        "in `patient_level.csv`). For comparison with published results; no CI or test.",
        "",
        f"`{ALL_POSITIVE}`: constant prediction that calls every one of the same patients "
        "positive (reference row); does not vary across replicates.",
        "",
    ]
    for cohort, view in views.items():
        lines += [
            f"### Patient level: {cohort} (descriptive)",
            "",
            markdown_table(view),
            "",
            "From the same OOF predictions, only the patients outside the subgroup; the "
            "reference row uses these patients too. The models were trained with the folds "
            "of the whole cohort.",
            "",
        ]
    return lines


def _f(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{x:.{nd}f}"


def _ci(row: Any, m: str) -> str:
    return f"{_f(row[m])} [{_f(row[f'{m}_ci_low'])}, {_f(row[f'{m}_ci_high'])}]"


def _margin_lines(spec: AnalysisSpec, tests: pd.DataFrame, pct: str) -> list[str]:
    """Reading of the primary difference against the equivalence margin, if any."""
    margin = spec.equivalence_margin
    primary = tests[tests["role"] == "primary"]
    if margin is None or primary.empty:
        return []
    r = primary.iloc[0]
    ci = f"{pct} CI [{_f(r.ci_low, 4)}, {_f(r.ci_high, 4)}]"
    if pd.isna(r.within_margin) or pd.isna(r.beyond_margin):
        verdict = "is undefined; it cannot be read against the margin."
    elif bool(r.within_margin):
        verdict = (
            "lies entirely inside (−δ, +δ): no difference larger than δ was observed."
        )
    elif bool(r.beyond_margin):
        side = "above" if r.ci_low >= margin else "below"
        verdict = (
            f"lies entirely {side} (−δ, +δ): a difference larger than δ was observed in this "
            "direction (descriptive)."
        )
    else:
        verdict = (
            "extends partly outside (−δ, +δ): inconclusive; a difference larger than δ "
            "cannot be ruled out."
        )
    return [
        f"Equivalence margin: δ = {margin:g}. For the primary difference, the {ci} "
        f"{verdict} This is a reading rule, not a separate test.",
        "",
    ]


def _p(p: float, n_valid: int, factor: int = 1) -> str:
    """Bootstrap p has resolution 2/n_valid: zero is written "< limit" (× m for Holm)."""
    if p == 0 and n_valid:
        return f"< {min(1.0, factor * 2 / n_valid):.3g}"
    return _f(p)


def _task_identity(task: dict[str, Any] | None) -> str:
    """Short form of the ontology, label file and cache identities."""
    task = task or {}
    parts = []
    onto = task.get("ontology")
    if onto:
        parts.append(f"ontology `{onto['id']}` (`{onto['sha256'][:12]}`)")
    for path, sha in (task.get("label_files") or {}).items():
        parts.append(f"labels `{Path(path).name}` (`{sha[:12]}`)")
    cache = task.get("cache")
    if cache:
        parts.append(
            f"cache `{cache['key']}` (`index.json` `{cache['index_sha256'][:12]}`)"
        )
    return " · ".join(parts) or "none"


def _environment_line(identity: dict[str, Any]) -> str:
    """Short form of the training and evaluation environment (full: analysis.json)."""

    def show(env: dict[str, Any] | None) -> str:
        env = env or {}
        sha = env.get("environment_sha256") or "none"
        torch = (env.get("packages") or {}).get("torch", "?")
        return f"Python {env.get('python')} · torch {torch} · environment `{sha[:12]}`"

    train, evaluation = (
        identity.get("train_environment"),
        identity.get("eval_environment"),
    )
    if train == evaluation:
        return f"{show(train)} (training and evaluation)"
    return f"training: {show(train)}; evaluation: {show(evaluation)}"


_LABELS = {"macro_f1": "Macro-F1", "auroc": "AUROC"}
#: Mark at the top of a summary.md produced with allow_dirty.
DEV_WARNING = (
    "> **DEVELOPMENT OUTPUT (`--allow-dirty`): code cleanliness, package trees, "
    "required packages and environment record were not checked. Not reportable.**"
)
#: Mark at the top of a summary.md produced from synthetic-label predictions.
SYNTHETIC_WARNING = (
    "> **SYNTHETIC LABELS (`--allow-synthetic`): predictions were evaluated against "
    "synthetic labels; this is a dry run of the pipeline. Not reportable.**"
)


def _change_view(
    change: pd.DataFrame, change_pooled: pd.DataFrame | None
) -> pd.DataFrame:
    """Prediction change table: per-replicate, mean and "all" rows; distribution of the
    absolute ΔP and fraction of changed predictions."""
    pooled = change_pooled.set_index(["a", "b"]) if change_pooled is not None else None

    def dist(r: Any) -> list[str]:
        return [
            _f(r.median_abs_dp, 4),
            f"[{_f(r.q1_abs_dp, 4)}, {_f(r.q3_abs_dp, 4)}]",
            _f(r.max_abs_dp, 4),
        ]

    rows = []
    for (a, b), part in change.groupby(["a", "b"], sort=False):
        name = f"{b} ↔ {a}"
        for r in part.itertuples():
            rows.append(
                [name, r.seed, r.n_units, _f(r.mean_abs_dp, 4), *dist(r)]
                + [_f(r.changed_pred)]
            )
        rows.append(
            [name, "mean", "", _f(part["mean_abs_dp"].mean(), 4)]
            + ["", "", "", _f(part["changed_pred"].mean())]
        )
        if pooled is not None and (a, b) in pooled.index:
            p = pooled.loc[(a, b)]
            rows.append(
                [name, "all", int(p.n_units), _f(p.mean_abs_dp, 4), *dist(p)]
                + [_f(p.changed_pred)]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "Contrast",
            "Seed",
            "Units",
            "Mean absolute ΔP(abnormal)",
            "Median absolute ΔP",
            "Q1–Q3 absolute ΔP",
            "Max absolute ΔP",
            "Fraction of changed predictions",
        ],
    )


def _summary_md(
    spec: AnalysisSpec,
    scheme: str,
    identity: dict[str, Any],
    n_runs: int,
    models: pd.DataFrame,
    contrasts: pd.DataFrame,
    contrast_reps: pd.DataFrame,
    replicates: pd.DataFrame,
    unit_mean: pd.DataFrame,
    allow_dirty: bool = False,
    change: pd.DataFrame | None = None,
    change_pooled: pd.DataFrame | None = None,
    n_evaluations: int | None = None,
    unit_word: str = "Region",
    synthetic: bool = False,
    subgroups: pd.DataFrame | None = None,
    patients: pd.DataFrame | None = None,
) -> str:
    pct = f"{round(spec.ci * 100)}%"
    has_eval = models["evaluation"].notna().any() if "evaluation" in models else False
    model_view = pd.DataFrame(
        {
            "Group": models["group"],
            "Model": models["model"],
            **(
                {"Evaluation": [x or "eval" for x in models["evaluation"]]}
                if has_eval
                else {}
            ),
            **{
                f"{_LABELS[m]} [{pct} CI]": [_ci(r, m) for _, r in models.iterrows()]
                for m in spec.ci_metrics
            },
            **{
                _LABELS[m]: [_f(x) for x in models[m]]
                for m in CI_METRICS
                if m not in spec.ci_metrics
            },
            "AUPRC": [_f(x) for x in models["auprc"]],
            "κ": [_f(x) for x in models["kappa"]],
            "Unit-mean macro-F1": [_f(x) for x in models["unit_mean_macro_f1"]],
        }
    )
    spread: dict[str, list[str]] = {"Group": list(models["group"])}
    for m in spec.ci_metrics or list(CI_METRICS):
        spread[f"{_LABELS[m]} min–max"] = [
            f"{_f(lo)}–{_f(hi)}"
            for lo, hi in zip(
                models[f"{m}_rep_min"], models[f"{m}_rep_max"], strict=True
            )
        ]
        spread[f"{_LABELS[m]} SD"] = [_f(x) for x in models[f"{m}_rep_sd"]]
        if m in spec.ci_metrics:
            spread[f"{_LABELS[m]} valid draws"] = [
                f"{int(n)}/{spec.n_resamples}" for n in models[f"{m}_boot_valid"]
            ]
    spread_view = pd.DataFrame(spread)
    rep_diff = {
        (r.role, r.a, r.b, r.metric, r.seed): r.diff for r in contrast_reps.itertuples()
    }

    def rep_diff_view(rows: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Contrast": [f"{r.b} − {r.a}" for r in rows.itertuples()],
                "Metric": rows["metric"],
                **{
                    f"Seed {s}": [
                        _f(rep_diff[(r.role, r.a, r.b, r.metric, s)])
                        for r in rows.itertuples()
                    ]
                    for s in spec.seeds
                },
            }
        )

    tests = contrasts[contrasts["role"] != "descriptive"]
    described = contrasts[contrasts["role"] == "descriptive"]
    contrast_view = pd.DataFrame(
        {
            "Role": ["primary" if r == "primary" else "family" for r in tests["role"]],
            "Contrast": [f"{r.b} − {r.a}" for r in tests.itertuples()],
            "Metric": tests["metric"],
            f"Difference [{pct} CI]": [
                f"{_f(r.diff)} [{_f(r.ci_low)}, {_f(r.ci_high)}]"
                for r in tests.itertuples()
            ],
            "p": [_p(r.p, r.n_valid) for r in tests.itertuples()],
            "p (Holm)": [
                _p(r.p_holm, r.n_valid, len(spec.family)) for r in tests.itertuples()
            ],
            "Valid draws": [f"{r.n_valid}/{r.n_resamples}" for r in tests.itertuples()],
        }
    )
    described_view = pd.DataFrame(
        {
            "Contrast": [f"{r.b} − {r.a}" for r in described.itertuples()],
            "Metric": described["metric"],
            f"Difference [{pct} CI]": [
                f"{_f(r.diff)} [{_f(r.ci_low)}, {_f(r.ci_high)}]"
                for r in described.itertuples()
            ],
            "Valid draws": [
                f"{r.n_valid}/{r.n_resamples}" for r in described.itertuples()
            ],
        }
    )

    def rep_metric(r: Any, m: str) -> str:
        if not spec.ci_metrics:
            return _f(getattr(r, m))
        low, high = getattr(r, f"{m}_ci95_low"), getattr(r, f"{m}_ci95_high")
        return f"{_f(getattr(r, m))} [{_f(low)}, {_f(high)}]"

    # the per-replicate CI comes from stats.summarize and is always 95%
    rep_ci = " [95% CI]" if spec.ci_metrics else ""
    rep_view = pd.DataFrame(
        {
            "Group": replicates["group"],
            "Seed": replicates["seed"],
            f"Macro-F1{rep_ci}": [
                rep_metric(r, "macro_f1") for r in replicates.itertuples()
            ],
            f"AUROC{rep_ci}": [rep_metric(r, "auroc") for r in replicates.itertuples()],
            "κ": [_f(x) for x in replicates["kappa"]],
        }
    )
    unit_view = pd.DataFrame(
        {
            "Group": unit_mean["group"],
            unit_word: unit_mean["unit"],
            "n": unit_mean["n"].map(lambda x: _f(x, 0)),
            "Abnormal": unit_mean["n_abnormal"].map(lambda x: _f(x, 0)),
            "Macro-F1": unit_mean["macro_f1"].map(_f),
            "AUROC": unit_mean["auroc"].map(_f),
            "AUPRC": unit_mean["auprc"].map(_f),
        }
    )
    if has_eval:
        grid = (
            f"{len(spec.models)} groups × {len(spec.seeds)} seeds × {spec.n_folds} folds, "
            f"{n_evaluations} evaluations"
        )
    else:
        grid = f"{len(spec.models)} models × {len(spec.seeds)} seeds × {spec.n_folds} folds"
    if spec.ci_metrics or len(contrasts):
        boot = f"patient-cluster bootstrap with {spec.n_resamples} draws, shared across replicates."
    else:
        boot = "no bootstrap (descriptive spec)."
    lines = [
        f"# {spec.name}: repeated k-fold analysis (exploratory)",
        "",
        *([SYNTHETIC_WARNING, ""] if synthetic else []),
        *([DEV_WARNING, ""] if allow_dirty else []),
        f"Dataset `{identity['dataset']}` · data version "
        f"`{identity['data_version']}` · {n_runs} runs ({grid}) · level `{scheme}` · "
        f"{boot}",
        "",
        *([f"Note: {spec.note}", ""] if spec.note else []),
        *(
            [
                "Groups with their own parameters (model.params differ from the others; not a "
                f"controlled pair, descriptive only): "
                f"{', '.join(spec.distinct_model_params)}.",
                "",
            ]
            if spec.distinct_model_params
            else []
        ),
        f"Task identities: {_task_identity(identity.get('task'))}.",
        "",
        f"Environment: {_environment_line(identity)}.",
        "",
        "This file contains only numbers, without interpretation. Overlapping "
        "confidence intervals are not evidence of equivalence.",
        "",
        f"## Groups (mean of {len(spec.seeds)} replicates)",
        "",
        markdown_table(model_view),
        "",
        f"`{BASELINE}`: unit prior reference; it does not look at the video and "
        + (
            "gives every example the fraction of shuffled examples in the fold's `train` "
            "part (0.5 by construction)."
            if scheme == ORDER_SCHEME
            else "gives every region the abnormal fraction of the fold's `train` part."
        ),
        "",
        (
            "## Spread across replicates and valid draws"
            if spec.ci_metrics
            else "## Spread across replicates"
        ),
        "",
        markdown_table(spread_view),
        "",
        f"SD: standard deviation of the {len(spec.seeds)} replicates; replicates are not "
        "independent samples."
        + (
            " Valid draws: draws with a defined statistic, used for the CI."
            if spec.ci_metrics
            else ""
        ),
        "",
    ]
    if len(tests):
        lines += [
            "## Contrasts",
            "",
            markdown_table(contrast_view),
            "",
            "Difference = difference of the replicate means. The primary test has no Holm "
            f"correction; Holm applies only within the family (m = {len(spec.family)}).",
            "",
            *_margin_lines(spec, tests, pct),
            "### Per-replicate differences (descriptive)",
            "",
            markdown_table(rep_diff_view(tests)),
            "",
        ]
    else:
        lines += [
            "## Tests",
            "",
            "This spec has no test (no primary test or family defined); the results are "
            "descriptive.",
            "",
        ]
    if len(described):
        lines += [
            "## Descriptive differences (no test)",
            "",
            markdown_table(described_view),
            "",
            "Difference = difference of the replicate means; CI from a patient-cluster "
            "bootstrap shared across replicates. No p is given; these differences are not "
            "tests.",
            "",
            "### Per-replicate differences (descriptive)",
            "",
            markdown_table(rep_diff_view(described)),
            "",
        ]
    if change is not None and len(change):
        change_view = _change_view(change, change_pooled)
        lines += [
            "## Prediction change (descriptive)",
            "",
            markdown_table(change_view),
            "",
            "Two evaluations of the same runs, on evaluable units; labels are not used. "
            "Mean row: mean over replicates. All row: units of all replicates pooled "
            "(distribution). Q1–Q3: first and third quartile (linear interpolation).",
            "",
        ]
    if subgroups is not None:
        lines += _subgroup_lines(subgroups)
    if patients is not None:
        lines += _patient_lines(patients, len(spec.seeds))
    lines += [
        "## Per replicate (descriptive)",
        "",
        markdown_table(rep_view),
        "",
        f"## Per {unit_word} (replicate mean, descriptive)",
        "",
        markdown_table(unit_view),
        "",
        f"NA: the {unit_word.lower()} lacks one of the classes.",
        "",
        "## Implementation notes",
        "",
        *[f"- {t}" for t in INTERPRETATIONS],
    ]
    return "\n".join(lines) + "\n"
