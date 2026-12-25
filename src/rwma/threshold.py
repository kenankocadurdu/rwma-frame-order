"""Decision threshold chosen on the validation split (class imbalance; descriptive).

The analysis spec is a YAML file with ``kind: threshold``
(``configs/analysis/*.yaml``):

* ``models``: name in the report -> ``model.name``.
* ``validation``: evaluation of the validation split ``{name, options}`` (medai
  ``evaluate_run(subset="val")``, ``medai-evaluate --subset val``; options may be
  empty); ``test``: evaluation of the test split ``{name, options}``. Both must come
  from the same code and environment (``rwma.cv.check_consistency``);
  ``same_as_default`` checks that the test predictions are byte-identical to those
  in ``eval/``.
* ``criterion``: ``macro_f1`` (pooled macro-F1) or ``youden``
  (sensitivity + specificity − 1; abnormal vs normal).
* ``thresholds``: ``{start, stop, step}``, candidate thresholds on a closed interval
  (0 < start ≤ stop < 1).

Computation (per model, seed and fold; rows of ``scheme``):

* The threshold is the candidate that maximizes the criterion on the evaluable
  units of the fold's validation predictions; ties go to the one closest to 0.5,
  then to the smaller one. The distance to 0.5 is measured in integers on the
  candidate grid (10 decimals), so symmetric candidates such as 0.43 and 0.57 are
  equally distant regardless of floating point. Ties of the criterion use the
  ``TIE_TOLERANCE`` margin: different confusion matrices can give the same value
  with a different last digit. If the criterion is undefined at every threshold on
  validation (single class), no threshold is chosen: the fold keeps its argmax
  prediction and is counted as ``fallback``.
* The threshold is applied to the test predictions of the same fold: abnormal if
  P(abnormal) > t (in a multiclass task, the most likely abnormal class), else
  normal. In the binary task t = 0.5 is argmax (ties aside). The test split is not
  used to choose the threshold.
* OOF metrics per seed (argmax and thresholded; macro-F1, κ, unit-mean macro-F1)
  and their differences; for ``ci_metrics``, a paired patient-cluster bootstrap CI
  shared across replicates (no p). AUROC and AUPRC do not depend on the threshold
  and are not reported here.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from medai.reporting import markdown_table
from medai.reproducibility import capture_run_context, editable_repos, require_clean
from rwma import stats
from rwma.analysis import DEV_WARNING, SYNTHETIC_WARNING, _jsonable, synthetic_labels
from rwma.config import parse_task_params
from rwma.cv import (
    REQUIRED_REPOS,
    CvError,
    CvRun,
    Evaluation,
    build_oof,
    check_consistency,
    check_grid,
    load_run,
    run_model_name,
)

__all__ = [
    "CRITERIA",
    "THRESHOLD_METRICS",
    "ThresholdSpec",
    "apply_threshold",
    "load_threshold_spec",
    "run_threshold_analysis",
    "select_threshold",
]

#: threshold selection criteria
CRITERIA = ("macro_f1", "youden")
#: decimals of the candidate thresholds; distance to 0.5 is compared in integers here
GRID_DECIMALS = 10
_GRID_UNITS = 10**GRID_DECIMALS
#: tie margin of the criterion. Floating point error of one value is a few 1e-16. Two
#: truly different binary macro-F1 values (TP/b₁ + TN/b₂; b₁ + b₂ = 2n) on n units
#: differ by at least 1/n⁴: 4e-12 at n = 700, above the margin up to n ≈ 3100; for
#: Youden the gap is larger
TIE_TOLERANCE = 1e-14
#: metrics that depend on the threshold (AUROC and AUPRC do not)
THRESHOLD_METRICS = ("macro_f1", "kappa", "unit_mean_macro_f1")
RULES = ("argmax", "threshold")


def _check_entry(label: str, entry: Any) -> dict[str, Any]:
    if (
        not isinstance(entry, dict)
        or set(entry) != {"name", "options"}
        or not isinstance(entry["name"], str)
        or not isinstance(entry["options"], dict)
    ):
        raise ValueError(f"{label}: expected {{name, options}}")
    return entry


@dataclass
class ThresholdSpec:
    name: str
    models: dict[str, str]
    seeds: list[int]
    n_folds: int
    validation: dict[str, Any]
    test: dict[str, Any]
    criterion: str = "macro_f1"
    thresholds: dict[str, float] = field(
        default_factory=lambda: {"start": 0.01, "stop": 0.99, "step": 0.01}
    )
    same_as_default: bool = True
    ci_metrics: list[str] = field(default_factory=lambda: ["macro_f1"])
    scheme: str | None = None
    n_resamples: int = 2000
    bootstrap_seed: int = 0
    ci: float = 0.95
    require_data_manifest: bool = True
    required_repos: list[str] = field(default_factory=lambda: list(REQUIRED_REPOS))
    note: str | None = None
    kind: str = "threshold"

    def __post_init__(self) -> None:
        if self.kind != "threshold":
            raise ValueError(f"kind must be 'threshold' ({self.kind!r})")
        if not self.models or not all(isinstance(v, str) for v in self.models.values()):
            raise ValueError("models must map name in the report -> model.name")
        if len(set(self.models.values())) != len(self.models):
            raise ValueError("each model.name must be mapped to a single name")
        if len(set(self.seeds)) != len(self.seeds) or not self.seeds:
            raise ValueError("seeds must be a non-empty list without duplicates")
        if self.n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        if not self.required_repos:
            raise ValueError("required_repos must not be empty (code identity check)")
        _check_entry("validation", self.validation)
        _check_entry("test", self.test)
        if not self.test["options"]:
            raise ValueError(
                "test: the test evaluation without options is eval/; give an evaluation "
                "with a name and options (same code as validation)"
            )
        if self.validation["name"] == self.test["name"]:
            raise ValueError(
                "the validation and test evaluations must have different names"
            )
        if self.criterion not in CRITERIA:
            raise ValueError(
                f"criterion {self.criterion!r}; expected one of {CRITERIA}"
            )
        unknown = set(self.ci_metrics) - set(THRESHOLD_METRICS)
        if unknown:
            raise ValueError(f"no CI available for metric: {sorted(unknown)}")
        self.candidates()  # checks the range

    def candidates(self) -> np.ndarray:
        """Candidate thresholds: from ``start`` to ``stop`` (inclusive) in steps of ``step``."""
        t = self.thresholds
        if not isinstance(t, dict) or set(t) != {"start", "stop", "step"}:
            raise ValueError("thresholds must be {start, stop, step}")
        start, stop, step = (t[k] for k in ("start", "stop", "step"))
        if not all(
            isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)
            for x in (start, stop, step)
        ):
            raise ValueError("thresholds must be numbers")
        if not (0 < start <= stop < 1) or step <= 0:
            raise ValueError("thresholds: need 0 < start ≤ stop < 1 and step > 0")
        n = int(math.floor((stop - start) / step + 1e-9)) + 1
        return np.round(start + step * np.arange(n), GRID_DECIMALS)


def load_threshold_spec(path: str | Path) -> ThresholdSpec:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(raw) - set(ThresholdSpec.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown key in analysis spec: {sorted(unknown)}")
    return ThresholdSpec(**raw)


# ------------------------------------------------------------------ computation
def apply_threshold(
    df: pd.DataFrame, threshold: float, classes: tuple[str, ...]
) -> np.ndarray:
    """Abnormal if ``P(abnormal) > threshold`` (in multiclass, the most likely
    abnormal class), else normal (0)."""
    abnormal = df["p_abnormal"].to_numpy(float) > threshold
    if len(classes) == 2:
        return abnormal.astype(int)
    cols = [f"p_{c}" for c in classes[1:]]
    worst = 1 + np.argmax(df[cols].to_numpy(float), axis=1)
    return np.where(abnormal, worst, 0)


def _youden(df: pd.DataFrame) -> float:
    ev = df[df["evaluable"]]
    y = ev["y_true"].to_numpy(int) > 0
    pred = ev["y_pred"].to_numpy(int) > 0
    if y.all() or not y.any():
        return math.nan
    return float(pred[y].mean() + (~pred[~y]).mean() - 1)


def _criterion(name: str, n_classes: int):
    if name == "macro_f1":
        return lambda d: stats.pooled_macro_f1(d, n_classes)
    return _youden


def select_threshold(
    val: pd.DataFrame,
    candidates: np.ndarray,
    criterion,
    classes: tuple[str, ...],
) -> tuple[float | None, float]:
    """Candidate threshold that maximizes the criterion on validation predictions, and
    the criterion value; ties go to the one closest to 0.5, then to the smaller one.
    Candidates within ``TIE_TOLERANCE`` of the maximum are tied (5/12 can differ in the
    last digit between two confusion matrices). The distance is measured in integers on
    a grid with ``GRID_DECIMALS`` decimals (``abs(t - 0.5)`` does not treat symmetric
    pairs such as 0.43 and 0.57 as equal in floating point). ``(None, NaN)`` if the
    criterion is undefined for every candidate."""
    values = np.array(
        [
            criterion(val.assign(y_pred=apply_threshold(val, t, classes)))
            for t in candidates
        ],
        dtype=float,
    )
    if np.isnan(values).all():
        return None, math.nan
    best = np.nanmax(values)
    tied = np.asarray(candidates, dtype=float)[values >= best - TIE_TOLERANCE]
    grid = np.rint(tied * _GRID_UNITS).astype(np.int64)
    order = np.lexsort((grid, np.abs(grid - _GRID_UNITS // 2)))
    return float(tied[order[0]]), float(best)


def _metric_fns(n_classes: int, ordinal: bool) -> dict[str, Any]:
    return {
        "macro_f1": lambda d: stats.pooled_macro_f1(d, n_classes),
        "kappa": lambda d: stats.kappa(d, ordinal=ordinal, n_classes=n_classes),
        "unit_mean_macro_f1": lambda d: stats.unit_mean_macro_f1(d, n_classes)[0],
    }


def run_threshold_analysis(
    spec: ThresholdSpec,
    run_dirs: list[str | Path],
    out_dir: str | Path,
    allow_dirty: bool = False,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Load and check the validation and test evaluations; choose and apply thresholds."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise CvError(f"output directory is not empty: {out_dir}")
    if not allow_dirty:
        require_clean(editable_repos())  # the analysis code must be committed too
    model_of = [run_model_name(d) for d in run_dirs]
    unknown = sorted(set(model_of) - set(spec.models.values()))
    if unknown:
        raise CvError(f"runs of a model that is not in the analysis spec: {unknown}")
    val_ev = Evaluation(
        spec.validation["name"], dict(spec.validation["options"]), subset="val"
    )
    test_ev = Evaluation(spec.test["name"], dict(spec.test["options"]))
    loaded: dict[str, dict[str, list[CvRun]]] = {}
    for label, model in spec.models.items():
        dirs = [d for d, m in zip(run_dirs, model_of, strict=True) if m == model]
        loaded[label] = {
            "val": [load_run(d, spec.scheme, val_ev) for d in dirs],
            "test": [load_run(d, spec.scheme, test_ev) for d in dirs],
        }
    runs = [r for parts in loaded.values() for group in parts.values() for r in group]
    synthetic = synthetic_labels(runs)
    if synthetic and not allow_synthetic:
        raise CvError(
            "the predictions have synthetic labels; analyze them with --allow-synthetic "
            "for development only, the output is not reportable"
        )
    identity = check_consistency(
        runs, spec.require_data_manifest, allow_dirty, spec.required_repos
    )
    if spec.same_as_default:  # test predictions are byte-identical to eval/
        for parts in loaded.values():
            for r in parts["test"]:
                default = load_run(r.run_dir, spec.scheme)
                if default.predictions_sha256 != r.predictions_sha256:
                    raise CvError(
                        f"{r.run_dir}: test predictions are not byte-identical to "
                        "eval/predictions.csv"
                    )
    ref = runs[0]
    scheme = spec.scheme or ref.config["task_params"]["anatomy"]["primary_scheme"]
    _, _, grading = parse_task_params(ref.config["task_params"])
    classes, n_classes = grading.classes, len(grading.classes)
    criterion = _criterion(spec.criterion, n_classes)
    fns = _metric_fns(n_classes, grading.ordinal)
    candidates = spec.candidates()

    threshold_rows, replicate_rows, contrast_rows, run_rows = [], [], [], []
    for label, parts in loaded.items():
        model = spec.models[label]
        val_grid = check_grid(parts["val"], [model], spec.seeds, spec.n_folds)
        test_grid = check_grid(parts["test"], [model], spec.seeds, spec.n_folds)
        argmax_tables, threshold_tables = [], []
        for s in spec.seeds:
            chosen: dict[int, float | None] = {}
            for v in val_grid[(model, s)]:
                t, value = select_threshold(
                    v.predictions, candidates, criterion, classes
                )
                ev = v.predictions[v.predictions["evaluable"]]
                chosen[v.fold] = t
                threshold_rows.append(
                    {
                        "group": label,
                        "model": model,
                        "seed": s,
                        "fold": v.fold,
                        "threshold": math.nan if t is None else t,
                        "criterion_value": value,
                        "fallback": t is None,
                        "n_val_units": int(len(ev)),
                        "val_prevalence": (
                            float((ev["y_true"] > 0).mean()) if len(ev) else math.nan
                        ),
                    }
                )
            oof = build_oof(test_grid[(model, s)])
            adjusted = oof.copy()
            for fold, t in chosen.items():
                if t is None:
                    continue  # criterion undefined on validation: argmax stays
                rows = adjusted["fold"] == fold
                adjusted.loc[rows, "y_pred"] = apply_threshold(
                    adjusted[rows], t, classes
                )
            argmax_tables.append(oof)
            threshold_tables.append(adjusted)
            for rule, table in zip(RULES, (oof, adjusted), strict=True):
                replicate_rows.append(
                    {
                        "group": label,
                        "seed": s,
                        "rule": rule,
                        **{m: float(fn(table)) for m, fn in fns.items()},
                    }
                )
        for m, fn in fns.items():
            if m in spec.ci_metrics:
                res = stats.paired_replicate_bootstrap(
                    argmax_tables,
                    threshold_tables,
                    fn,
                    n_resamples=spec.n_resamples,
                    seed=spec.bootstrap_seed,
                    ci=spec.ci,
                )
                row = {
                    "mean_argmax": res["a"],
                    "mean_threshold": res["b"],
                    "diff": res["diff"],
                    "ci_low": res["lo"],
                    "ci_high": res["hi"],
                    "n_valid": res["n_valid"],
                }
            else:
                a = float(np.mean([fn(t) for t in argmax_tables]))
                b = float(np.mean([fn(t) for t in threshold_tables]))
                row = {
                    "mean_argmax": a,
                    "mean_threshold": b,
                    "diff": b - a,
                    "ci_low": math.nan,
                    "ci_high": math.nan,
                    "n_valid": math.nan,
                }
            contrast_rows.append({"group": label, "metric": m, **row})
        for part in ("val", "test"):
            run_rows += [
                {
                    "group": label,
                    "subset": part,
                    "run_dir": str(r.run_dir),
                    "seed": r.seed,
                    "fold": r.fold,
                    "evaluation": r.evaluation,
                    "checkpoint_sha256": r.checkpoint_sha256,
                    "predictions_sha256": r.predictions_sha256,
                    "mlflow_run_id": r.mlflow_run_id,
                }
                for r in sorted(parts[part], key=lambda r: (r.seed, r.fold))
            ]
    frames = {
        "thresholds": pd.DataFrame(threshold_rows),
        "replicates": pd.DataFrame(replicate_rows),
        "contrasts": pd.DataFrame(contrast_rows),
        "runs": pd.DataFrame(run_rows),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    context = capture_run_context(
        spec.bootstrap_seed, lock_files=ref.config["tracking"].get("lock_files", [])
    )
    (out_dir / "analysis_context.json").write_text(json.dumps(context, indent=2))
    n_run_dirs = len({r.run_dir for r in runs})
    result = {
        "kind": "threshold",
        "spec": asdict(spec),
        "allow_dirty": allow_dirty,
        "synthetic_labels": synthetic,
        "scheme": scheme,
        "n_runs": n_run_dirs,
        "n_evaluations": len(runs),
        "identity": identity,
        **{
            name: df.to_dict(orient="records")
            for name, df in frames.items()
            if name != "runs"
        },
    }
    (out_dir / "analysis.json").write_text(json.dumps(_jsonable(result), indent=2))
    (out_dir / "summary.md").write_text(
        _summary_md(spec, scheme, identity, n_run_dirs, frames, allow_dirty, synthetic)
    )
    return result


def _f(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{x:.{nd}f}"


def _summary_md(
    spec: ThresholdSpec,
    scheme: str,
    identity: dict[str, Any],
    n_runs: int,
    frames: dict[str, pd.DataFrame],
    allow_dirty: bool,
    synthetic: bool,
) -> str:
    pct = f"{round(spec.ci * 100)}%"
    th = frames["thresholds"]
    th_view = pd.DataFrame(
        [
            {
                "Group": name,
                "Threshold median [min, max]": (
                    f"{_f(g['threshold'].median(), 2)} [{_f(g['threshold'].min(), 2)}, "
                    f"{_f(g['threshold'].max(), 2)}]"
                ),
                "Folds without threshold": int(g["fallback"].sum()),
                "Validation prevalence (mean)": _f(g["val_prevalence"].mean()),
            }
            for name, g in th.groupby("group", sort=False)
        ]
    )
    c = frames["contrasts"]
    c_view = pd.DataFrame(
        {
            "Group": c["group"],
            "Metric": c["metric"],
            "Argmax": [_f(x) for x in c["mean_argmax"]],
            "Thresholded": [_f(x) for x in c["mean_threshold"]],
            f"Difference (thresholded − argmax) [{pct} CI]": [
                (
                    f"{_f(r.diff)} [{_f(r.ci_low)}, {_f(r.ci_high)}]"
                    if not math.isnan(r.ci_low)
                    else _f(r.diff)
                )
                for r in c.itertuples()
            ],
        }
    )
    t = spec.thresholds
    lines = [
        f"# {spec.name}: threshold chosen on validation (exploratory, descriptive)",
        "",
        *([SYNTHETIC_WARNING, ""] if synthetic else []),
        *([DEV_WARNING, ""] if allow_dirty else []),
        f"Dataset `{identity['dataset']}` · data version "
        f"`{identity['data_version']}` · {n_runs} runs · level `{scheme}` · criterion "
        f"`{spec.criterion}` · thresholds {t['start']}–{t['stop']} (step {t['step']}).",
        "",
        *([f"Note: {spec.note}", ""] if spec.note else []),
        "This file contains numbers only. The threshold is chosen on the validation "
        "split of each fold and applied only to the test split of that fold; no tests "
        "and no p.",
        "",
        "## Chosen thresholds",
        "",
        markdown_table(th_view),
        "",
        f"## Metrics (mean of {len(spec.seeds)} replicates)",
        "",
        markdown_table(c_view),
        "",
    ]
    return "\n".join(lines)
