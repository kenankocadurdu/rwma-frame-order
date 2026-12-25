#!/usr/bin/env python3
"""Numbers of the paper that the analyses of scripts/analyze.py do not give.

    python scripts/supplement.py hmcqu

Reads the finished runs and writes ``runs/<dataset>/analysis/supplement/``:

``unit_prior.csv``
    Model minus unit prior in pooled AUROC and AUPRC, with a paired CI. In this table and
    the next two, pooling, BiGRU and single frame come from the experiment ``main``,
    R(2+1)D-18 from ``video``; both use the same splits.
``within_region.csv``, ``within_region_cells.csv``
    AUROC within one region and one fold, averaged over the folds of a region and then
    over the regions; model minus unit prior with a paired CI. Only cells (region x
    fold) with both classes count. The unit prior is constant in a cell: 0.5.
``abnormal_calls.csv``
    Fraction of the evaluable units that a model calls abnormal.
``matched_calls.csv`` (not for SegRWMA)
    BiGRU minus pooling in macro-F1, with a paired CI, when both models call the same
    number of units abnormal: in every replicate the K units with the highest
    P(abnormal), K being the number of abnormal units. The labels give K, so this is a
    comparison and not a decision rule.
``replicate_scale.csv``
    Median |z| difference of the same unit between two replicates (all pairs of seeds),
    the scale for the |dz| of the frame-order controls. z = log P(abnormal) - log
    P(normal).
``probability_change.csv``
    The same comparison for P(abnormal) under one shuffle, and the rank correlation of
    the selected epoch with the mean change over the runs.
``selected_epochs.csv``
    Selected epoch of the runs (median, range) and how many selected epochs of the BiGRU
    lie at or after e*, the first kept epoch at which the order task is passed (lower
    limit of the 95% CI of the AUROC above 0.5). ``order`` is the order task (one seed).
``saturation.csv``
    Fraction of the units with P(abnormal) below 0.01 or above 0.99, for the BiGRU after
    100 epochs and for the early-stopped BiGRU and R(2+1)D-18 with the same seed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from reproduce import CONFIGS, ROOT, cells, finished_runs, load, run_folder
from rwma import stats
from rwma.analysis import BASELINE, _dp_stats
from rwma.cv import (
    KEYS,
    REQUIRED_REPOS,
    CvRun,
    Evaluation,
    _data_version,
    _task_identity,
    build_oof,
    check_consistency,
    check_grid,
    load_run,
    unit_prior_oof,
)
from rwma.order_control import ORDER_SCHEME
from rwma.sensitivity import _dz, _with_z

RESAMPLES, SEED, CI = 2000, 0, 0.95
SATURATED = (0.01, 0.99)
#: what runs of two experiments with the same seed and fold must have in common
SAME_DATA = {
    "split": lambda run: [run.manifest[part] for part in ("train", "val", "test")],
    "data version": lambda run: _data_version(run.run_context),
    "task identity": lambda run: _task_identity(run.run_context),
}


class Runs:
    """Finished runs of a dataset, as out-of-fold tables per replicate."""

    def __init__(
        self,
        dataset: str,
        runs: Path,
        repos: tuple[str, ...],
        allow_dirty: bool = False,
    ) -> None:
        self.dataset, self.runs, self.repos = dataset, runs, repos
        self.allow_dirty = allow_dirty
        self.base, self.experiments = load(dataset)
        anatomy = self.base["task_params"]["anatomy"]
        self.scheme = anatomy.get("primary_scheme") or anatomy["eval_schemes"][0]

    def evaluation(self, analysis: str, group: str) -> Evaluation:
        """Evaluation that an analysis definition uses for a group."""
        path = CONFIGS / self.dataset / "analysis" / f"{analysis}.yaml"
        spec = yaml.safe_load(path.read_text())
        if group == "reference":
            entry = spec["reference"]
        elif "perturbations" in spec:
            entry = spec["perturbations"][group]
        else:
            entry = spec["models"][group]["evaluation"]
        return Evaluation(entry["name"], dict(entry["options"]))

    def load(
        self, experiment: str, model: str, evaluation: Evaluation | None = None
    ) -> list[list[CvRun]]:
        """Checked runs of a model: one list of folds per replicate."""
        spec = self.experiments[experiment]
        done = finished_runs(run_folder(self.runs, self.dataset, experiment))
        wanted = [c for c in cells(self.base, spec) if c[0] == model]
        missing = [c for c in wanted if c not in done]
        if missing:
            raise SystemExit(
                f"{experiment}: {len(missing)} runs of {model} are missing; train first"
            )
        order = (spec.get("changes") or {}).get("task_params.order_control")
        scheme = ORDER_SCHEME if order else self.scheme
        runs = [load_run(done[c], scheme, evaluation) for c in wanted]
        manifest = self.dataset != "synthetic"  # generated data has no files to hash
        check_consistency(runs, manifest, self.allow_dirty, self.repos)
        n_folds = self.base["data"]["split"]["n_folds"]
        grid = check_grid(runs, [runs[0].model], spec["seeds"], n_folds)
        return [grid[runs[0].model, s] for s in spec["seeds"]]


def require_same(
    a: list[list[CvRun]], b: list[list[CvRun]], checks: dict[str, Callable] = SAME_DATA
) -> None:
    """Stop unless the runs of two experiments agree, seed by seed and fold by fold."""
    for x, y in zip(itertools.chain(*a), itertools.chain(*b), strict=True):
        different = [name for name, value in checks.items() if value(x) != value(y)]
        if different:
            raise SystemExit(
                f"{x.run_dir} and {y.run_dir} differ in: {', '.join(different)}"
            )


def evaluable(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["evaluable"].astype(bool)]


def interval(draws: np.ndarray) -> tuple[float, float, int]:
    valid = draws[np.isfinite(draws)]
    low, high = np.quantile(valid, [(1 - CI) / 2, 1 - (1 - CI) / 2])
    return float(low), float(high), int(valid.size)


def unit_prior(models: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for model, tables in models.items():
        if model == BASELINE:
            continue
        for metric, statistic in (("auroc", stats.auroc), ("auprc", stats.auprc)):
            r = stats.paired_replicate_bootstrap(
                models[BASELINE],
                tables,
                statistic,
                n_resamples=RESAMPLES,
                seed=SEED,
                ci=CI,
            )
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "value": r["b"],
                    "unit_prior": r["a"],
                    "diff": r["diff"],
                    "ci_low": r["lo"],
                    "ci_high": r["hi"],
                    "n_valid": r["n_valid"],
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------------- within-region AUROC
def region_cells(table: pd.DataFrame, patients: np.ndarray) -> list[dict[str, Any]]:
    """Row positions of the two classes in every region x fold cell with both."""
    order = {p: i for i, p in enumerate(patients)}
    patient = table["patient_id"].map(order).to_numpy()
    use = table["evaluable"].to_numpy(bool)
    positive = table["y_true"].to_numpy(float) > 0
    out = []
    for unit in sorted(table["unit"].unique()):
        for fold in sorted(table["fold"].unique()):
            here = (table["unit"] == unit).to_numpy() & (
                table["fold"] == fold
            ).to_numpy()
            pos = np.flatnonzero(here & use & positive)
            neg = np.flatnonzero(here & use & ~positive)
            if len(pos) and len(neg):
                out.append(
                    {
                        "unit": unit,
                        "pos": pos,
                        "neg": neg,
                        "pos_patient": patient[pos],
                        "neg_patient": patient[neg],
                    }
                )
    return out


def within_region_auroc(
    score: np.ndarray, region: list[dict[str, Any]], weight: np.ndarray
) -> np.ndarray:
    """One value per row of ``weight`` (draws x patients: how often a patient is drawn).

    The AUROC of a cell is the weighted share of correctly ordered pairs, ties count one
    half. Cells without a pair in a draw are left out of that draw.
    """
    total: dict[str, np.ndarray] = {}
    count: dict[str, np.ndarray] = {}
    for c in region:
        pos, neg = score[c["pos"]][:, None], score[c["neg"]][None, :]
        won = (pos > neg) + 0.5 * (pos == neg)
        w_pos, w_neg = weight[:, c["pos_patient"]], weight[:, c["neg_patient"]]
        pairs = w_pos.sum(axis=1) * w_neg.sum(axis=1)
        wins = ((w_pos @ won) * w_neg).sum(axis=1)
        auc = np.divide(wins, pairs, out=np.zeros(len(weight)), where=pairs > 0)
        total[c["unit"]] = total.get(c["unit"], 0.0) + auc
        count[c["unit"]] = count.get(c["unit"], 0) + (pairs > 0)
    means = np.stack(
        [
            np.divide(
                total[u], count[u], out=np.full(len(weight), np.nan), where=count[u] > 0
            )
            for u in total
        ]
    )
    defined = np.isfinite(means)
    summed = np.where(defined, means, 0.0).sum(axis=0)
    n = defined.sum(axis=0)
    return np.divide(summed, n, out=np.full(len(weight), np.nan), where=n > 0)


def within_region(
    models: dict[str, list[pd.DataFrame]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    first = models[BASELINE]
    patients = np.array(sorted(first[0]["patient_id"].unique()))
    rng = np.random.default_rng(SEED)
    draws = [
        np.bincount(
            rng.integers(0, len(patients), size=len(patients)), minlength=len(patients)
        )
        for _ in range(RESAMPLES)
    ]
    weight = np.vstack([np.ones(len(patients)), *draws]).astype(float)
    regions = [region_cells(t, patients) for t in first]
    values = {
        model: np.stack(
            [
                within_region_auroc(t["p_abnormal"].to_numpy(float), r, weight)
                for t, r in zip(tables, regions, strict=True)
            ]
        )
        for model, tables in models.items()
    }
    rows = []
    for model, v in values.items():
        row = {"model": model, "value": v[:, 0].mean()}
        if model != BASELINE:
            diff = (v - values[BASELINE]).mean(axis=0)
            low, high, n = interval(diff[1:])
            row |= {"diff": diff[0], "ci_low": low, "ci_high": high, "n_valid": n}
        rows.append(row)
    cells_table = pd.DataFrame(
        [
            {
                "replicate": i,
                "cells": t["unit"].nunique() * t["fold"].nunique(),
                "cells_with_both_classes": len(r),
                "of_these_with_one_abnormal_unit": sum(len(c["pos"]) == 1 for c in r),
            }
            for i, (t, r) in enumerate(zip(first, regions, strict=True))
        ]
    )
    return pd.DataFrame(rows), cells_table


# --------------------------------------------------------------- the other numbers
def abnormal_calls(models: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for model, tables in models.items():
        shares = [float((evaluable(t)["y_pred"] > 0).mean()) for t in tables]
        rows.append(
            {
                "model": model,
                "mean": np.mean(shares),
                "min": min(shares),
                "max": max(shares),
                "true_fraction": float((evaluable(tables[0])["y_true"] > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def replicate_scale(source: Runs, changes: Path) -> pd.DataFrame:
    rows = []
    for experiment, model, analysis in (
        ("main", "gru", "frame_order"),
        ("video", "gru", "video_frame_order_gru"),
        ("video", "r2p1d", "video_frame_order_r2p1d"),
    ):
        reference = source.evaluation(analysis, "reference")
        tables = [
            _with_z(folds, source.scheme)
            for folds in source.load(experiment, model, reference)
        ]
        pairs = [_dz(a, b)["dz"].abs() for a, b in itertools.combinations(tables, 2)]
        q1, median, q3 = pd.concat(pairs).quantile([0.25, 0.5, 0.75])
        row = {
            "experiment": experiment,
            "model": model,
            "seed_pairs": len(pairs),
            "units": len(pairs[0]),
            "median_abs_z_difference": median,
            "q1": q1,
            "q3": q3,
        }
        pooled = pd.read_csv(changes / analysis / "logit_change_pooled.csv")
        for r in pooled.itertuples():
            row[f"{r.perturbation}_median_abs_dz"] = r.median_abs_dz
            row[f"{r.perturbation}_ratio"] = r.median_abs_dz / median
        rows.append(row)
    return pd.DataFrame(rows)


def _dp(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """|difference of P(abnormal)| on the evaluable units."""
    m = a.merge(b, on=["patient_id", "study_id", "unit"], validate="one_to_one")
    m = m[m["evaluable_x"].astype(bool)]
    return (m["p_abnormal_y"] - m["p_abnormal_x"]).abs()


def probability_change(source: Runs) -> pd.DataFrame:
    original, shuffled = (
        source.load("main", "gru", source.evaluation("shuffled", g))
        for g in ("original", "shuffled")
    )
    tables = [build_oof(folds) for folds in original]
    change = pd.concat(
        [_dp(a, build_oof(b)) for a, b in zip(tables, shuffled, strict=True)]
    )
    between = pd.concat([_dp(a, b) for a, b in itertools.combinations(tables, 2)])
    runs = [
        (selected_epoch(a), _dp(a.predictions, b.predictions).mean())
        for fa, fb in zip(original, shuffled, strict=True)
        for a, b in zip(fa, fb, strict=True)
    ]
    return pd.DataFrame(
        [
            {
                "median_abs_dp": change.median(),
                "max_abs_dp": change.max(),
                "between_replicates_median_abs_dp": between.median(),
                "ratio": change.median() / between.median(),
                "spearman_epoch_and_mean_abs_dp": spearmanr(*zip(*runs, strict=True))[
                    0
                ],
            }
        ]
    )


def call_highest(table: pd.DataFrame) -> pd.DataFrame:
    """As many units called abnormal as there are: those with the highest P(abnormal).

    Ties go to the first unit in the order of the keys.
    """
    out = table.sort_values(KEYS, kind="stable").reset_index(drop=True)
    use = out["evaluable"].to_numpy(bool)
    score = out.loc[use, "p_abnormal"].to_numpy(float)
    calls = np.zeros(len(score), dtype=int)
    n = int((out.loc[use, "y_true"] > 0).sum())
    calls[np.argsort(-score, kind="stable")[:n]] = 1
    out.loc[use, "y_pred"] = calls
    return out


def matched_calls(models: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    pool, gru = ([call_highest(t) for t in models[m]] for m in ("pool", "gru"))
    r = stats.paired_replicate_bootstrap(
        pool,
        gru,
        stats.pooled_macro_f1,
        n_resamples=RESAMPLES,
        seed=SEED,
        ci=CI,
    )
    return pd.DataFrame(
        [
            {
                "a": "pool",
                "b": "gru",
                "metric": "macro_f1",
                "calls": int(evaluable(pool[0])["y_pred"].sum()),
                "mean_a": r["a"],
                "mean_b": r["b"],
                "diff": r["diff"],
                "ci_low": r["lo"],
                "ci_high": r["hi"],
                "diff_rep_min": min(r["replicate_diffs"]),
                "diff_rep_max": max(r["replicate_diffs"]),
                "n_valid": r["n_valid"],
            }
        ]
    )


def selected_epoch(run: CvRun) -> int:
    return int(json.loads((run.run_dir / "summary.json").read_text())["best_epoch"])


def selected_epochs(source: Runs, curves: Path) -> pd.DataFrame:
    groups = pd.read_csv(curves / "order_epoch_curve" / "groups.csv").sort_values(
        "epoch"
    )
    passed = groups[groups["auroc_ci_low"] > 0.5]["epoch"]
    e_star = int(passed.min()) if len(passed) else None
    rows = []
    for experiment, models in (
        ("main", ("pool", "gru", "frame")),
        ("video", ("r2p1d",)),
        ("order", ("gru", "r2p1d")),
    ):
        for model in models:
            epochs = [
                selected_epoch(r) for f in source.load(experiment, model) for r in f
            ]
            row = {
                "experiment": experiment,
                "model": model,
                "runs": len(epochs),
                "median": float(np.median(epochs)),
                "min": min(epochs),
                "max": max(epochs),
            }
            if (experiment, model) == ("main", "gru"):
                row["e_star"] = e_star
                row["at_or_after_e_star"] = (
                    sum(e >= e_star for e in epochs) if e_star else math.nan
                )
            rows.append(row)
    return pd.DataFrame(rows)


def saturation(source: Runs) -> pd.DataFrame:
    rows = []
    for model, label, experiment, analysis in (
        ("gru", "100 epochs", "long", "long_shuffled"),
        ("gru", "early stopping, same seed", "main", "shuffled"),
        ("r2p1d", "early stopping, same seed", "video", "video_shuffled_r2p1d"),
    ):
        original, shuffled = (
            build_oof(source.load(experiment, model, source.evaluation(analysis, g))[0])
            for g in ("original", "shuffled")
        )
        p = evaluable(original)["p_abnormal"].to_numpy(float)
        a, b = evaluable(original), evaluable(shuffled)
        changed = pd.Series(a["y_pred"].to_numpy() != b["y_pred"].to_numpy())
        dp = _dp_stats(_dp(original, shuffled), changed)
        rows.append(
            {
                "model": f"{model}, {label}",
                "units": len(p),
                "saturated": float(((p < SATURATED[0]) | (p > SATURATED[1])).mean()),
                "median_abs_dp": dp["median_abs_dp"],
                "changed_pred": dp["changed_pred"],
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", choices=("hmcqu", "segrwma"))
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--required-repo", action="append", help=argparse.SUPPRESS, default=None
    )
    args = parser.parse_args()
    analyses = args.runs / args.dataset / "analysis"
    out = analyses / "supplement"
    out.mkdir(parents=True, exist_ok=True)
    source = Runs(args.dataset, args.runs, tuple(args.required_repo or REQUIRED_REPOS))

    folds = {m: source.load("main", m) for m in ("pool", "gru", "frame")}
    folds["r2p1d"] = source.load("video", "r2p1d")
    require_same(folds["pool"], folds["r2p1d"])  # one unit prior for all models
    models = {m: [build_oof(r) for r in replicates] for m, replicates in folds.items()}
    models[BASELINE] = [
        unit_prior_oof(r, t) for r, t in zip(folds["pool"], models["pool"], strict=True)
    ]
    within, counts = within_region(models)
    tables = {
        "unit_prior": unit_prior(models),
        "within_region": within,
        "within_region_cells": counts,
        "abnormal_calls": abnormal_calls(models),
        "replicate_scale": replicate_scale(source, analyses),
        "probability_change": probability_change(source),
        "selected_epochs": selected_epochs(source, analyses),
        "saturation": saturation(source),
    }
    if args.dataset != "segrwma":
        tables["matched_calls"] = matched_calls(models)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.to_string(index=False)}")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
