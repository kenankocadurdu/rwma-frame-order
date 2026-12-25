#!/usr/bin/env python3
"""Training on shuffled frames: is the result also reached without frame order?

    python scripts/shuffled_training.py hmcqu

Compares the runs of the experiment ``shuffled_training`` with those of ``video``, which
differ only in the frame order of the training and validation clips. Nothing is trained or
evaluated here. Writes ``runs/<dataset>/analysis/shuffled_training/``:

``groups.csv``
    Macro-F1 and AUROC with a CI. ``r2p1d``: trained and tested on ordered frames.
    ``r2p1d_shuffled``: trained on shuffled frames and tested on the 20 shuffles of the
    evaluation ``shuffled20``; the values are means over seeds and permutations.
    ``r2p1d_shuffled_ordered_test``: the same runs on ordered test frames, which they never
    saw in training. ``gru``: the BiGRU, trained and tested on ordered frames.
``contrasts.csv``
    ``r2p1d_shuffled`` minus ``r2p1d`` and minus ``gru``, with a paired CI.
``replicates.csv``
    The same metrics per seed; on shuffled test frames the mean over the permutations.
``selected_epochs.csv``
    Selected epoch (median, range) of the runs trained on ordered and on shuffled frames.
``bootstrap_seeds.csv``, ``bootstrap_seeds_summary.csv``
    The CI of the first difference in macro-F1 with 200 other bootstrap seeds, and with all
    their draws taken together: how far its limits depend on the random draws. The summary
    counts the seeds with a lower limit below -0.03, the margin of the HMC-QU analysis.

On synthetic data the script takes the BiGRU for R(2+1)D-18, pooling for the BiGRU, and the
experiment ``main`` for ``video``. Those numbers mean nothing.
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from reproduce import ROOT
from rwma import stats
from rwma.cv import (
    KEYS,
    REQUIRED_REPOS,
    CvRun,
    _environment,
    _normalized_config,
    build_oof,
)
from rwma.sensitivity import _permutation_tables
from supplement import (
    RESAMPLES,
    SAME_DATA,
    SEED,
    Runs,
    evaluable,
    interval,
    require_same,
    selected_epoch,
)

EXPERIMENT = "shuffled_training"
#: experiment with ordered training frames, model of both trainings, model next to it
ORDERED = {"hmcqu": ("video", "r2p1d", "gru"), "synthetic": ("main", "gru", "pool")}
MARGIN = 0.03  # equivalence_margin of configs/hmcqu/analysis/main.yaml
METRICS = {"macro_f1": stats.pooled_macro_f1, "auroc": stats.auroc}


def mean_metric(metric: str, tables: list[pd.DataFrame]) -> float:
    return float(np.mean([METRICS[metric](t) for t in tables]))


# ----------------------------------------------------------------------- bootstrap
@dataclass
class Score:
    """Mean of a metric over some tables: its value, and its value in every draw."""

    value: float
    draws: np.ndarray

    def __sub__(self, other: Score) -> Score:
        return Score(self.value - other.value, self.draws - other.draws)


def patient_counts(table: pd.DataFrame, patients: np.ndarray) -> np.ndarray:
    """True negatives, false positives, false negatives and true positives per patient."""
    t = evaluable(table)
    y, called = t["y_true"].to_numpy(int) > 0, t["y_pred"].to_numpy(int) > 0
    counts = np.zeros((len(patients), 4))
    row = np.searchsorted(patients, t["patient_id"].to_numpy(str))
    np.add.at(counts, (row, 2 * y + called), 1)
    return counts


def macro_f1_draws(counts: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Mean macro-F1 of the tables in every draw; NaN if a draw has only one class."""
    tn, fp, fn, tp = np.moveaxis(np.stack([weights @ c for c in counts]), -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        abnormal, normal = (2 * t / (2 * t + fp + fn) for t in (tp, tn))
    f1 = np.where((tp + fn) * (tn + fp) > 0, (abnormal + normal) / 2, np.nan)
    return f1.mean(axis=0)


def auroc_draws(
    table: pd.DataFrame, patients: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """AUROC in every draw: weighted share of correctly ordered pairs, ties count half."""
    t = evaluable(table)
    weight = weights[:, np.searchsorted(patients, t["patient_id"].to_numpy(str))]
    y, p = t["y_true"].to_numpy(int) > 0, t["p_abnormal"].to_numpy(float)
    pos, neg = weight[:, y], weight[:, ~y]
    won = (p[y][:, None] > p[~y]) + 0.5 * (p[y][:, None] == p[~y])
    with np.errstate(invalid="ignore"):
        return ((pos @ won) * neg).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))


class Bootstrap:
    """Patient draws shared by many tables.

    They are the draws of ``rwma.stats`` with the same seed. A draw is kept as the number of
    times each patient is drawn; these numbers weight the units of the patient, which is
    much faster than copying rows.
    """

    def __init__(
        self, tables: Iterable[pd.DataFrame], seed: int = SEED, n_draws: int = RESAMPLES
    ) -> None:
        tables = list(tables)
        stats._check_replicates(tables, tuple(KEYS))  # same units and reference labels
        self.patients = np.unique(tables[0]["patient_id"].to_numpy(str))
        self.n_draws = n_draws
        self.weights = self.draw(seed)

    def draw(self, seed: int) -> np.ndarray:
        """Draws x patients: how often a patient is drawn."""
        rng, n = np.random.default_rng(seed), len(self.patients)
        picks = [rng.integers(0, n, size=n) for _ in range(self.n_draws)]
        return np.stack([np.bincount(p, minlength=n) for p in picks]).astype(float)

    def scores(self, tables: list[pd.DataFrame]) -> dict[str, Score]:
        """Both metrics, averaged over the tables."""
        counts = [patient_counts(t, self.patients) for t in tables]
        auroc = [auroc_draws(t, self.patients, self.weights) for t in tables]
        draws = {
            "macro_f1": macro_f1_draws(counts, self.weights),
            "auroc": np.mean(auroc, axis=0),
        }
        return {m: Score(mean_metric(m, tables), draws[m]) for m in METRICS}


def score_columns(scores: dict[str, Score]) -> dict[str, float]:
    """Value and CI of every metric, as columns of one row."""
    row = {}
    for metric, score in scores.items():
        low, high, n_valid = interval(score.draws)
        row |= {metric: score.value, f"{metric}_ci_low": low, f"{metric}_ci_high": high}
        row[f"{metric}_boot_valid"] = n_valid
    return row


def difference_rows(a: dict[str, Score], b: dict[str, Score]) -> list[dict[str, float]]:
    """One row per metric for ``b - a``; a draw has the same patients in both."""
    rows = []
    for metric in a:
        diff = b[metric] - a[metric]
        low, high, n_valid = interval(diff.draws)
        rows.append(
            {
                "metric": metric,
                "mean_a": a[metric].value,
                "mean_b": b[metric].value,
                "diff": diff.value,
                "ci_low": low,
                "ci_high": high,
                "n_valid": n_valid,
            }
        )
    return rows


# ------------------------------------------------------------------- the two trainings
@dataclass
class Group:
    """Runs of one training, scored on ordered or on shuffled test frames."""

    runs: list[list[CvRun]]  # per seed: the folds
    tables: list[list[pd.DataFrame]]  # per seed: one table, or one per permutation

    @property
    def all_tables(self) -> list[pd.DataFrame]:
        return [t for tables in self.tables for t in tables]

    @property
    def epochs(self) -> list[int]:
        return [selected_epoch(run) for folds in self.runs for run in folds]

    @property
    def training_order(self) -> str:
        found = {
            run.config["task_params"].get("train_frame_order", "original")
            for folds in self.runs
            for run in folds
        }
        if len(found) > 1:
            raise SystemExit("the runs of a group differ in their training")
        return found.pop()


def other_settings(run: CvRun) -> dict:
    """Config without seed, fold, name, tracking and the frame order in training."""
    config = copy.deepcopy(run.config)
    config["task_params"].pop("train_frame_order", None)
    config.pop("tracking", None)
    return {"model": run.model} | _normalized_config(config)


def load_groups(source: Runs) -> dict[str, Group]:
    """The four groups; the two trainings must differ in the frame order only."""
    experiment, model, other = ORDERED[source.dataset]
    evaluation = source.evaluation(f"{EXPERIMENT}_frame_order", "shuffled")
    first = evaluation.options["shuffle_seed"]
    seeds = list(range(first, first + evaluation.options["permutations"]))

    def plain(name: str, model: str) -> Group:
        runs = source.load(name, model)
        return Group(runs, [[build_oof(folds)] for folds in runs])

    shuffled = source.load(EXPERIMENT, model, evaluation)
    tables = [_permutation_tables(f, source.scheme, seeds) for f in shuffled]
    groups = {
        model: plain(experiment, model),
        f"{model}_shuffled": Group(shuffled, [list(t.values()) for t in tables]),
        f"{model}_shuffled_ordered_test": plain(EXPERIMENT, model),
        other: plain(experiment, other),
    }
    orders = [g.training_order for g in groups.values()]
    if orders != ["original", "shuffled", "shuffled", "original"]:
        raise SystemExit(f"frame orders in training: {orders}")
    checks = {
        "environment": lambda run: _environment(run.run_context),
        "config": other_settings,
    }
    require_same(groups[model].runs, shuffled, SAME_DATA | checks)
    return groups


# -------------------------------------------------------------------------- tables
def group_table(groups: dict[str, Group], bootstrap: Bootstrap) -> pd.DataFrame:
    rows = []
    for name, group in groups.items():
        per_seed = replicate_table({name: group})
        row = {
            "group": name,
            "trained_on": group.training_order.replace("original", "ordered"),
            "tested_on": "shuffled" if len(group.tables[0]) > 1 else "ordered",
            "n_replicates": len(group.tables),
            "n_tables": len(group.all_tables),
            **score_columns(bootstrap.scores(group.all_tables)),
        }
        for metric in METRICS:
            row[f"{metric}_rep_min"] = per_seed[metric].min()
            row[f"{metric}_rep_max"] = per_seed[metric].max()
        rows.append(row)
    return pd.DataFrame(rows)


def replicate_table(groups: dict[str, Group]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"group": name, "seed": folds[0].seed}
            | {metric: mean_metric(metric, tables) for metric in METRICS}
            for name, group in groups.items()
            for folds, tables in zip(group.runs, group.tables, strict=True)
        ]
    )


def epoch_table(groups: dict[str, Group]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "group": name,
                "runs": len(group.epochs),
                "median": float(np.median(group.epochs)),
                "min": min(group.epochs),
                "max": max(group.epochs),
            }
            for name, group in groups.items()
        ]
    )


def bootstrap_seed_tables(
    a: Group, b: Group, bootstrap: Bootstrap, n_seeds: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CI of the macro-F1 difference ``b - a`` for the seeds 1, 2, ..., and a summary."""
    counts = [
        [patient_counts(t, bootstrap.patients) for t in g.all_tables] for g in (a, b)
    ]
    rows, draws = [], []
    for seed in range(1, n_seeds + 1):
        weights = bootstrap.draw(seed)
        of_a, of_b = (macro_f1_draws(c, weights) for c in counts)
        low, high, _ = interval(of_b - of_a)
        rows.append({"bootstrap_seed": seed, "ci_low": low, "ci_high": high})
        draws.append(of_b - of_a)
    table = pd.DataFrame(rows)
    low, high, n_draws = interval(np.concatenate(draws))
    summary = {"seeds": n_seeds}
    for limit in ("ci_low", "ci_high"):
        for name in ("min", "median", "max"):
            summary[f"{limit}_{name}"] = table[limit].agg(name)
    summary["seeds_with_ci_low_below_margin"] = int((table["ci_low"] < -MARGIN).sum())
    summary |= {"pooled_draws": n_draws, "pooled_ci_low": low, "pooled_ci_high": high}
    return table, pd.DataFrame([summary])


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", choices=list(ORDERED))
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--bootstrap-seeds", type=int, default=200, help="number of other seeds"
    )
    parser.add_argument(
        "--allow-dirty", action="store_true", help="accept runs of uncommitted code"
    )
    parser.add_argument(
        "--required-repo", action="append", help=argparse.SUPPRESS, default=None
    )
    args = parser.parse_args()
    repos = tuple(args.required_repo or REQUIRED_REPOS)
    groups = load_groups(Runs(args.dataset, args.runs, repos, args.allow_dirty))
    bootstrap = Bootstrap(t for group in groups.values() for t in group.all_tables)
    ordered, shuffled, _, other = groups
    b = bootstrap.scores(groups[shuffled].all_tables)
    contrasts = [
        {"a": a, "b": shuffled} | row
        for a in (ordered, other)
        for row in difference_rows(bootstrap.scores(groups[a].all_tables), b)
    ]
    seeds, seeds_summary = bootstrap_seed_tables(
        groups[ordered], groups[shuffled], bootstrap, args.bootstrap_seeds
    )
    tables = {
        "groups": group_table(groups, bootstrap),
        "contrasts": pd.DataFrame(contrasts),
        "replicates": replicate_table(groups),
        "selected_epochs": epoch_table({g: groups[g] for g in (ordered, shuffled)}),
        "bootstrap_seeds": seeds,
        "bootstrap_seeds_summary": seeds_summary,
    }
    out = args.runs / args.dataset / "analysis" / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        if name != "bootstrap_seeds":
            print(f"\n{name}\n{table.to_string(index=False)}")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
