"""Frame order sensitivity and epoch curves (descriptive: no tests and no p).

The analysis spec is a YAML file with ``kind: order`` (``configs/analysis/*.yaml``):

* ``model``: a single model (``model.name``); every run in the run list must be of
  this model.
* ``reference``: reference evaluation ``{name, options}`` (e.g. ``frame_order:
  original, logits: true``); each perturbation is measured against it.
* ``perturbations``: name in the report -> evaluation ``{name, options}``. Either a
  single order (``frame_order: reversed`` or one permutation) or ``permutations: K``
  (K permutations in one evaluation, predictions in ``permutations.csv``;
  ``rwma.task``). With perturbations, the reference and the perturbations must be
  evaluated with ``logits: true``.
* ``epochs``: if given, the same computation is done for every epoch: evaluation
  names carry an ``{epoch}`` placeholder (e.g. ``ep{epoch:03d}_ordered``), the
  checkpoint is ``epoch_NNN`` (medai ``train.checkpoint_epochs``; ``medai-evaluate
  --checkpoint``). A spec without perturbations (reference only) gives the metric
  curve over epochs (e.g. the AUROC of the positive control).

Computation (at each epoch; rows of ``scheme``, OOF: ``rwma.cv``):

* Metrics: group rows of the reference and of single-order perturbations are the
  same as in ``rwma.analysis`` (replicate mean of 5 metrics, patient-cluster
  bootstrap CI shared across replicates for ``ci_metrics``); with K permutations,
  per-seed metrics of every permutation.
* Difference (perturbation − reference) for ``ci_metrics``: for a single-order
  perturbation, difference of replicate means with a paired bootstrap CI (no p);
  with K permutations, the replicate-mean difference of each permutation and the
  distribution of these over K (mean, SD, min, median, max).
* Logit change on evaluable units: Δz = z(perturbation) − z(reference),
  ``z_abnormal = log P(abnormal) − log P(normal)``; mean, median, quartiles (linear
  interpolation) and maximum of |Δz|, mean and median of |ΔP(abnormal)|, share of
  changed predictions; per seed (with K permutations, per seed and permutation) and
  all together. With K permutations also the median and mean of the per-unit SD of
  z across permutations (ddof 1): how much the result depends on the permutation.

The checks are the same as in ``rwma.analysis`` (grid, code, environment, data and
task identity; synthetic label flag; ``allow_dirty`` for development only); the hash
of extra outputs must match the record in ``metrics.json``
(``rwma.cv.read_output``). ``same_as_default`` compares the reference predictions
with those in ``eval/``, and ``same_predictions_as`` compares the predictions of a
perturbation (with K permutations, those of the first one) with those of an earlier
evaluation, both byte for byte.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from medai.reporting import markdown_table
from medai.reproducibility import (
    capture_run_context,
    editable_repos,
    require_clean,
    sha256_file,
)
from medai.train.trainer import epoch_checkpoint_name
from rwma import stats
from rwma.analysis import (
    CI_METRICS,
    DEV_WARNING,
    POINT_METRICS,
    SYNTHETIC_WARNING,
    _group_row,
    _jsonable,
    _metric_fns,
    synthetic_labels,
)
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
    read_output,
    run_model_name,
)
from rwma.task import Z_COLUMN

__all__ = ["OrderSpec", "load_order_spec", "run_order_analysis", "REFERENCE"]

#: name of the reference group in the tables (cannot be used as a perturbation name)
REFERENCE = "reference"
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
#: columns of the |Δz| distribution
DZ_COLUMNS = [
    "n_units",
    "mean_abs_dz",
    "median_abs_dz",
    "q1_abs_dz",
    "q3_abs_dz",
    "max_abs_dz",
    "mean_abs_dp",
    "median_abs_dp",
    "changed_pred",
]
PERM_COLUMNS = ["n_permutations", "diff_sd", "diff_min", "diff_median", "diff_max"]


def _check_entry(label: str, entry: Any) -> dict[str, Any]:
    if (
        not isinstance(entry, dict)
        or set(entry) != {"name", "options"}
        or not isinstance(entry["name"], str)
        or not isinstance(entry["options"], dict)
    ):
        raise ValueError(f"{label}: expected {{name, options}}")
    return entry


def _k(entry: dict[str, Any]) -> int:
    """Number of permutations of the evaluation (1 for a single order)."""
    return int(entry["options"].get("permutations", 1))


@dataclass
class OrderSpec:
    name: str
    model: str
    seeds: list[int]
    n_folds: int
    reference: dict[str, Any]
    perturbations: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: if given, one pass per epoch: {epoch} in the names, checkpoint epoch_NNN
    epochs: list[int] | None = None
    #: reference predictions must be byte-identical to eval/ (only without epochs)
    same_as_default: bool = False
    #: perturbation -> earlier evaluation name: predictions must be byte-identical
    same_predictions_as: dict[str, str] = field(default_factory=dict)
    ci_metrics: list[str] = field(default_factory=lambda: list(CI_METRICS))
    scheme: str | None = None  # None: the primary_scheme of the runs
    n_resamples: int = 2000
    bootstrap_seed: int = 0
    ci: float = 0.95
    require_data_manifest: bool = True
    required_repos: list[str] = field(default_factory=lambda: list(REQUIRED_REPOS))
    note: str | None = None
    kind: str = "order"

    def __post_init__(self) -> None:
        if self.kind != "order":
            raise ValueError(f"kind must be 'order' ({self.kind!r})")
        if len(set(self.seeds)) != len(self.seeds) or not self.seeds:
            raise ValueError("seeds must be a non-empty list without duplicates")
        if self.n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        if not self.required_repos:
            raise ValueError("required_repos must not be empty (code identity check)")
        unknown = set(self.ci_metrics) - set(CI_METRICS)
        if unknown:
            raise ValueError(f"no CI available for metric: {sorted(unknown)}")
        entries = {REFERENCE: _check_entry("reference", self.reference)}
        if REFERENCE in self.perturbations:
            raise ValueError(
                f"{REFERENCE!r} is a reserved name for the reference group"
            )
        for label, entry in self.perturbations.items():
            entries[label] = _check_entry(label, entry)
        names = [e["name"] for e in entries.values()]
        if len(set(names)) != len(names):
            raise ValueError("each evaluation must have a different name")
        if self.epochs is not None:
            if (
                not isinstance(self.epochs, list)
                or not self.epochs
                or any(
                    isinstance(e, bool) or not isinstance(e, int) for e in self.epochs
                )
                or self.epochs[0] < 1
                or any(
                    b <= a for a, b in zip(self.epochs, self.epochs[1:], strict=False)
                )
            ):
                raise ValueError(
                    "epochs must be a list of increasing positive integers"
                )
            if self.same_as_default or self.same_predictions_as:
                raise ValueError(
                    "same_as_default and same_predictions_as only in a spec without epochs"
                )
        for label, entry in entries.items():
            templated = "{epoch" in entry["name"]
            if templated != (self.epochs is not None):
                raise ValueError(
                    f"{label}: an {{epoch}} placeholder in the evaluation name is allowed (and "
                    "required) only when epochs is given"
                )
            for epoch in self.epochs or [None]:
                name = entry["name"].format(epoch=epoch) if templated else entry["name"]
                if not _NAME.fullmatch(name):
                    raise ValueError(f"{label}: invalid evaluation name {name!r}")
            if self.epochs is None and not entry["options"]:
                raise ValueError(
                    f"{label}: without epochs, the evaluation without options is eval/; "
                    "give an evaluation with a name and options"
                )
        if self.perturbations:
            missing = [
                label for label, e in entries.items() if not e["options"].get("logits")
            ]
            if missing:
                raise ValueError(
                    f"logit change requires logits: true; missing: {missing}"
                )
        for label, entry in self.perturbations.items():
            if _k(entry) > 1 and entry["options"].get("frame_order") != "shuffled":
                raise ValueError(
                    f"{label}: permutations only with frame_order: shuffled"
                )
        unknown = set(self.same_predictions_as) - set(self.perturbations)
        if unknown:
            raise ValueError(
                f"same_predictions_as: unknown perturbation {sorted(unknown)}"
            )

    def evaluation(self, label: str, epoch: int | None) -> Evaluation:
        """Evaluation of the group (with its name and checkpoint in epoch mode)."""
        entry = self.reference if label == REFERENCE else self.perturbations[label]
        if epoch is None:
            return Evaluation(entry["name"], dict(entry["options"]))
        return Evaluation(
            entry["name"].format(epoch=epoch),
            dict(entry["options"]),
            checkpoint=epoch_checkpoint_name(epoch),
        )

    def shuffle_seeds(self, label: str) -> list[int]:
        entry = self.perturbations[label]
        first = int(entry["options"].get("shuffle_seed", 0))
        return list(range(first, first + _k(entry)))


def load_order_spec(path: str | Path) -> OrderSpec:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    known = set(OrderSpec.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown key in analysis spec: {sorted(unknown)}")
    return OrderSpec(**raw)


# ------------------------------------------------------------------ computation
def _oof_with(runs: list[CvRun], tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Join the fold tables (``tables[i]`` belongs to ``runs[i]``) into an OOF table;
    the patient checks of ``build_oof`` run on the prediction rows."""
    build_oof(runs)  # every patient exactly once, same universe
    out = pd.concat(
        [t.assign(seed=r.seed, fold=r.fold) for r, t in zip(runs, tables, strict=True)],
        ignore_index=True,
    )
    if out.duplicated(KEYS).any():
        raise CvError("duplicate (patient, study, unit) row in OOF")
    return out.sort_values(KEYS).reset_index(drop=True)


def _with_z(runs: list[CvRun], scheme: str) -> pd.DataFrame:
    """OOF predictions and the z of ``logits.csv`` (same rows)."""
    oof = build_oof(runs)
    z = pd.concat(
        [read_output(r, "logits.csv", scheme)[[*KEYS, Z_COLUMN]] for r in runs],
        ignore_index=True,
    )
    merged = oof.merge(z, on=KEYS, how="left", validate="one_to_one")
    if merged[Z_COLUMN].isna().any() or len(z) != len(oof):
        raise CvError("the rows of logits.csv differ from the prediction rows")
    return merged


def _permutation_tables(
    runs: list[CvRun], scheme: str, seeds: list[int]
) -> dict[int, pd.DataFrame]:
    """Per-permutation OOF tables (with z) of an evaluation with K permutations."""
    per_run = []
    for r in runs:
        df = read_output(r, "permutations.csv", scheme)
        found = sorted(set(df["shuffle_seed"].astype(int)))
        if found != seeds:
            raise CvError(
                f"{r.eval_dir}: shuffle_seed {found} in permutations.csv, expected {seeds}"
            )
        first = df[df["shuffle_seed"] == seeds[0]].reset_index(drop=True)
        mine = r.predictions
        if not (
            first[KEYS].equals(mine[KEYS])
            and first["y_pred"].equals(mine["y_pred"])
            and np.array_equal(
                first["p_abnormal"].to_numpy(float), mine["p_abnormal"].to_numpy(float)
            )
        ):
            raise CvError(
                f"{r.eval_dir}: the first permutation differs from predictions.csv"
            )
        per_run.append(df)
    tables = {}
    for s in seeds:
        parts = [
            df[df["shuffle_seed"] == s].drop(columns="shuffle_seed") for df in per_run
        ]
        for part, r in zip(parts, runs, strict=True):
            if not part[KEYS].reset_index(drop=True).equals(r.predictions[KEYS]):
                raise CvError(
                    f"{r.eval_dir}: rows of permutation {s} differ from the prediction rows"
                )
        tables[s] = _oof_with(runs, [p.reset_index(drop=True) for p in parts])
    return tables


def _dz(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Difference of two tables on evaluable units: Δz, ΔP(abnormal), prediction."""
    m = a.merge(b, on=KEYS, suffixes=("_a", "_b"), validate="one_to_one")
    if len(m) != len(a) or len(m) != len(b):
        raise CvError("reference and perturbation do not contain the same units")
    if not m["evaluable_a"].equals(m["evaluable_b"]):
        raise CvError("reference and perturbation differ in evaluability")
    ev = m[m["evaluable_a"].astype(bool)]
    return pd.DataFrame(
        {
            **{k: ev[k].to_numpy() for k in KEYS},
            "dz": (ev[f"{Z_COLUMN}_b"] - ev[f"{Z_COLUMN}_a"]).to_numpy(float),
            "dp": (ev["p_abnormal_b"] - ev["p_abnormal_a"]).to_numpy(float),
            "changed": (ev["y_pred_a"] != ev["y_pred_b"]).to_numpy(bool),
        }
    )


def _dz_stats(d: pd.DataFrame) -> dict[str, float]:
    if d.empty:
        return {"n_units": 0, **dict.fromkeys(DZ_COLUMNS[1:], math.nan)}
    adz, adp = d["dz"].abs(), d["dp"].abs()
    q = adz.quantile([0.25, 0.5, 0.75])
    return {
        "n_units": int(len(d)),
        "mean_abs_dz": float(adz.mean()),
        "median_abs_dz": float(q.loc[0.5]),
        "q1_abs_dz": float(q.loc[0.25]),
        "q3_abs_dz": float(q.loc[0.75]),
        "max_abs_dz": float(adz.max()),
        "mean_abs_dp": float(adp.mean()),
        "median_abs_dp": float(adp.median()),
        "changed_pred": float(d["changed"].mean()),
    }


def _replicate_rows(
    epoch, group, shuffle_seed, seeds, tables, fns
) -> list[dict[str, Any]]:
    return [
        {
            "epoch": epoch,
            "group": group,
            "shuffle_seed": shuffle_seed,
            "seed": s,
            **{m: float(fns[m](t)) for m in POINT_METRICS},
        }
        for s, t in zip(seeds, tables, strict=True)
    ]


def _epoch_tables(
    spec: OrderSpec,
    epoch: int | None,
    ref: list[pd.DataFrame],
    singles: dict[str, list[pd.DataFrame]],
    perms: dict[str, dict[int, list[pd.DataFrame]]],
    fns: dict[str, Any],
    n_classes: int,
) -> dict[str, list[dict[str, Any]]]:
    """Rows of one epoch (or of a spec without epochs)."""
    out: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("groups", "replicates", "contrasts", "dz", "dz_pooled")
    }
    for label, tables in [(REFERENCE, ref), *singles.items()]:
        row = _group_row(label, tables, spec, fns, n_classes)
        out["groups"].append({"epoch": epoch, **row})
        out["replicates"] += _replicate_rows(
            epoch, label, None, spec.seeds, tables, fns
        )
    for label, by_seed in perms.items():
        for s, tables in by_seed.items():
            out["replicates"] += _replicate_rows(
                epoch, label, s, spec.seeds, tables, fns
            )
    for label, tables in singles.items():
        for m in spec.ci_metrics:
            res = stats.paired_replicate_bootstrap(
                ref,
                tables,
                fns[m],
                n_resamples=spec.n_resamples,
                seed=spec.bootstrap_seed,
                ci=spec.ci,
            )
            out["contrasts"].append(
                {
                    "epoch": epoch,
                    "perturbation": label,
                    "metric": m,
                    "mean_reference": res["a"],
                    "mean_perturbed": res["b"],
                    "diff": res["diff"],
                    "ci_low": res["lo"],
                    "ci_high": res["hi"],
                    "n_valid": res["n_valid"],
                    **dict.fromkeys(PERM_COLUMNS, math.nan),
                }
            )
        parts = []
        for s, a, b in zip(spec.seeds, ref, tables, strict=True):
            d = _dz(a, b)
            parts.append(d)
            out["dz"].append(
                {"epoch": epoch, "perturbation": label, "shuffle_seed": None, "seed": s}
                | _dz_stats(d)
            )
        out["dz_pooled"].append(
            {"epoch": epoch, "perturbation": label}
            | _dz_stats(pd.concat(parts, ignore_index=True))
            | {"perm_sd_z_median": math.nan, "perm_sd_z_mean": math.nan}
        )
    for label, by_seed in perms.items():
        for m in spec.ci_metrics:
            ref_mean = float(np.mean([fns[m](t) for t in ref]))
            means = np.array(
                [np.mean([fns[m](t) for t in tables]) for tables in by_seed.values()],
                dtype=float,
            )
            diffs = means - ref_mean
            out["contrasts"].append(
                {
                    "epoch": epoch,
                    "perturbation": label,
                    "metric": m,
                    "mean_reference": ref_mean,
                    "mean_perturbed": float(means.mean()),
                    "diff": float(diffs.mean()),
                    "ci_low": math.nan,
                    "ci_high": math.nan,
                    "n_valid": math.nan,
                    "n_permutations": len(diffs),
                    "diff_sd": float(diffs.std(ddof=1)) if len(diffs) > 1 else math.nan,
                    "diff_min": float(diffs.min()),
                    "diff_median": float(np.median(diffs)),
                    "diff_max": float(diffs.max()),
                }
            )
        parts, sds = [], []
        for i, s in enumerate(spec.seeds):
            per_perm = []
            for shuffle_seed, tables in by_seed.items():
                d = _dz(ref[i], tables[i])
                per_perm.append(d.assign(shuffle_seed=shuffle_seed))
                out["dz"].append(
                    {
                        "epoch": epoch,
                        "perturbation": label,
                        "shuffle_seed": shuffle_seed,
                        "seed": s,
                    }
                    | _dz_stats(d)
                )
            both = pd.concat(per_perm, ignore_index=True)
            parts.append(both)
            if len(by_seed) > 1:  # SD of each unit's z across permutations
                sds.append(both.groupby(KEYS)["dz"].std(ddof=1))
        sd = pd.concat(sds) if sds else pd.Series(dtype=float)
        out["dz_pooled"].append(
            {"epoch": epoch, "perturbation": label}
            | _dz_stats(pd.concat(parts, ignore_index=True))
            | {
                "perm_sd_z_median": float(sd.median()) if len(sd) else math.nan,
                "perm_sd_z_mean": float(sd.mean()) if len(sd) else math.nan,
            }
        )
    return out


def run_order_analysis(
    spec: OrderSpec,
    run_dirs: list[str | Path],
    out_dir: str | Path,
    allow_dirty: bool = False,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Load and check the evaluations; write metric, difference and logit change tables."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise CvError(f"output directory is not empty: {out_dir}")
    if not allow_dirty:
        require_clean(editable_repos())  # the analysis code must be committed too
    others = sorted({run_model_name(d) for d in run_dirs} - {spec.model})
    if others:
        raise CvError(f"runs of a model that is not in the analysis spec: {others}")
    labels = [REFERENCE, *spec.perturbations]
    loaded: dict[int | None, dict[str, list[CvRun]]] = {}
    for epoch in spec.epochs or [None]:
        loaded[epoch] = {
            label: [
                load_run(d, spec.scheme, spec.evaluation(label, epoch))
                for d in run_dirs
            ]
            for label in labels
        }
    runs = [
        r for by_label in loaded.values() for group in by_label.values() for r in group
    ]
    synthetic = synthetic_labels(runs)
    if synthetic and not allow_synthetic:
        raise CvError(
            "the predictions have synthetic labels; analyze them with --allow-synthetic "
            "for development only, the output is not reportable"
        )
    identity = check_consistency(
        runs, spec.require_data_manifest, allow_dirty, spec.required_repos
    )
    ref = runs[0]
    scheme = spec.scheme or ref.config["task_params"]["anatomy"]["primary_scheme"]
    if spec.same_as_default:  # reference is byte-identical to eval/
        for r in loaded[None][REFERENCE]:
            if (
                load_run(r.run_dir, spec.scheme).predictions_sha256
                != r.predictions_sha256
            ):
                raise CvError(
                    f"{r.run_dir}: reference predictions are not byte-identical to "
                    "eval/predictions.csv"
                )
    for label, other in spec.same_predictions_as.items():
        for r in loaded[None][label]:
            prior = r.run_dir / f"eval_{other}"
            if not (prior / "metrics.json").is_file():
                raise CvError(f"{prior}: evaluation not found (same_predictions_as)")
            metrics = json.loads((prior / "metrics.json").read_text())
            recorded = metrics["provenance"]["outputs_sha256"]["predictions.csv"]
            if sha256_file(prior / "predictions.csv") != recorded:
                raise CvError(f"{prior}: predictions.csv does not match its record")
            if recorded != r.predictions_sha256:
                raise CvError(
                    f"{r.run_dir}: {label!r} predictions are not byte-identical to "
                    f"eval_{other}/predictions.csv"
                )
    _, _, grading = parse_task_params(ref.config["task_params"])
    n_classes = len(grading.classes)
    fns = _metric_fns(n_classes, grading.ordinal)

    tables: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("groups", "replicates", "contrasts", "dz", "dz_pooled")
    }
    run_rows = []
    for epoch, by_label in loaded.items():
        grids = {
            label: check_grid(group, [spec.model], spec.seeds, spec.n_folds)
            for label, group in by_label.items()
        }
        need_z = bool(spec.perturbations)

        def oof(label: str, s: int, grids=grids, need_z=need_z) -> pd.DataFrame:
            fold_runs = grids[label][(spec.model, s)]
            return _with_z(fold_runs, scheme) if need_z else build_oof(fold_runs)

        ref_tables = [oof(REFERENCE, s) for s in spec.seeds]
        singles = {
            label: [oof(label, s) for s in spec.seeds]
            for label in spec.perturbations
            if _k(spec.perturbations[label]) == 1
        }
        perms: dict[str, dict[int, list[pd.DataFrame]]] = {}
        for label in spec.perturbations:
            if _k(spec.perturbations[label]) == 1:
                continue
            seeds_k = spec.shuffle_seeds(label)
            by_seed = [
                _permutation_tables(grids[label][(spec.model, s)], scheme, seeds_k)
                for s in spec.seeds
            ]
            perms[label] = {k: [b[k] for b in by_seed] for k in seeds_k}
        part = _epoch_tables(spec, epoch, ref_tables, singles, perms, fns, n_classes)
        for k, rows in part.items():
            tables[k] += rows
        for label, group in by_label.items():
            run_rows += [
                {
                    "epoch": epoch,
                    "group": label,
                    "run_dir": str(r.run_dir),
                    "seed": r.seed,
                    "fold": r.fold,
                    "evaluation": r.evaluation,
                    "checkpoint": r.checkpoint,
                    "checkpoint_sha256": r.checkpoint_sha256,
                    "predictions_sha256": r.predictions_sha256,
                    "mlflow_run_id": r.mlflow_run_id,
                }
                for r in sorted(group, key=lambda r: (r.seed, r.fold))
            ]
    frames = {
        "groups": pd.DataFrame(tables["groups"]),
        "replicates": pd.DataFrame(tables["replicates"]),
        "contrasts": pd.DataFrame(
            tables["contrasts"],
            columns=[
                "epoch",
                "perturbation",
                "metric",
                "mean_reference",
                "mean_perturbed",
                "diff",
                "ci_low",
                "ci_high",
                "n_valid",
                *PERM_COLUMNS,
            ],
        ),
        "logit_change": pd.DataFrame(
            tables["dz"],
            columns=["epoch", "perturbation", "shuffle_seed", "seed", *DZ_COLUMNS],
        ),
        "logit_change_pooled": pd.DataFrame(
            tables["dz_pooled"],
            columns=[
                "epoch",
                "perturbation",
                *DZ_COLUMNS,
                "perm_sd_z_median",
                "perm_sd_z_mean",
            ],
        ),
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
        "kind": "order",
        "spec": asdict(spec),
        "allow_dirty": allow_dirty,  # True: development output, not reportable
        "synthetic_labels": synthetic,  # True: synthetic labels, not reportable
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
        _summary_md(
            spec,
            scheme,
            identity,
            n_run_dirs,
            len(runs),
            frames,
            allow_dirty,
            synthetic,
        )
    )
    return result


# ------------------------------------------------------------------ summary
def _f(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{x:.{nd}f}"


def _epoch_label(epoch: Any) -> str:
    return (
        "—"
        if epoch is None or (isinstance(epoch, float) and math.isnan(epoch))
        else str(int(epoch))
    )


def _summary_md(
    spec: OrderSpec,
    scheme: str,
    identity: dict[str, Any],
    n_runs: int,
    n_evaluations: int,
    frames: dict[str, pd.DataFrame],
    allow_dirty: bool,
    synthetic: bool,
) -> str:
    pct = f"{round(spec.ci * 100)}%"
    groups = frames["groups"]
    group_view = pd.DataFrame(
        {
            "Epoch": [_epoch_label(e) for e in groups["epoch"]],
            "Group": groups["group"],
            **{
                f"{m} [{pct} CI]": [
                    (
                        f"{_f(r[m])} [{_f(r[f'{m}_ci_low'])}, {_f(r[f'{m}_ci_high'])}]"
                        if m in spec.ci_metrics
                        else _f(r[m])
                    )
                    for _, r in groups.iterrows()
                ]
                for m in CI_METRICS
            },
            "AUPRC": [_f(x) for x in groups["auprc"]],
            "κ": [_f(x) for x in groups["kappa"]],
        }
    )
    lines = [
        f"# {spec.name}: frame order sensitivity (exploratory, descriptive)",
        "",
        *([SYNTHETIC_WARNING, ""] if synthetic else []),
        *([DEV_WARNING, ""] if allow_dirty else []),
        f"Dataset `{identity['dataset']}` · data version "
        f"`{identity['data_version']}` · model `{spec.model}` · {n_runs} runs, "
        f"{n_evaluations} evaluations · level `{scheme}` · {len(spec.seeds)} replicates.",
        "",
        *([f"Note: {spec.note}", ""] if spec.note else []),
        "This file contains numbers only. No tests and no p; the CIs are from a "
        "patient-cluster bootstrap shared across replicates.",
        "",
        f"## Metrics (mean of {len(spec.seeds)} replicates)",
        "",
        markdown_table(group_view),
        "",
    ]
    contrasts = frames["contrasts"]
    if len(contrasts):
        view = pd.DataFrame(
            {
                "Epoch": [_epoch_label(e) for e in contrasts["epoch"]],
                "Perturbation": contrasts["perturbation"],
                "Metric": contrasts["metric"],
                "Difference (perturbation − reference)": [
                    (
                        f"{_f(r.diff)} [{_f(r.ci_low)}, {_f(r.ci_high)}]"
                        if not math.isnan(r.ci_low)
                        else _f(r.diff)
                    )
                    for r in contrasts.itertuples()
                ],
                "Permutations: SD; min–max": [
                    (
                        f"{_f(r.diff_sd)}; {_f(r.diff_min)}–{_f(r.diff_max)} "
                        f"(K = {int(r.n_permutations)})"
                        if not math.isnan(r.n_permutations)
                        else "—"
                    )
                    for r in contrasts.itertuples()
                ],
            }
        )
        lines += [
            "## Difference (perturbation − reference)",
            "",
            "Single-order perturbation: difference of replicate means with paired CI. K "
            "permutations: mean and distribution of the permutations' replicate-mean "
            "differences (no CI).",
            "",
            markdown_table(view),
            "",
        ]
    pooled = frames["logit_change_pooled"]
    if len(pooled):
        view = pd.DataFrame(
            {
                "Epoch": [_epoch_label(e) for e in pooled["epoch"]],
                "Perturbation": pooled["perturbation"],
                "Units": [int(x) for x in pooled["n_units"]],
                "|Δz| mean": [_f(x) for x in pooled["mean_abs_dz"]],
                "|Δz| median [Q1, Q3]": [
                    f"{_f(r.median_abs_dz)} [{_f(r.q1_abs_dz)}, {_f(r.q3_abs_dz)}]"
                    for r in pooled.itertuples()
                ],
                "|Δz| max": [_f(x) for x in pooled["max_abs_dz"]],
                "|ΔP| mean": [_f(x, 4) for x in pooled["mean_abs_dp"]],
                "Changed predictions": [_f(x) for x in pooled["changed_pred"]],
                "Permutation SD of z (median)": [
                    _f(x) for x in pooled["perm_sd_z_median"]
                ],
            }
        )
        lines += [
            "## Logit change (units of all replicates and permutations together)",
            "",
            "z = log P(abnormal) − log P(normal); Δz = z(perturbation) − z(reference), "
            "on evaluable units. Does not depend on the labels.",
            "",
            markdown_table(view),
            "",
        ]
    return "\n".join(lines)
