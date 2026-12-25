#!/usr/bin/env python3
"""The RWMA models with and without the colored ECG trace (HMC-QU).

    python scripts/mask_trace.py hmcqu

Scores the BiGRU and R(2+1)D-18 runs of the experiment ``video`` again, with the colored ECG
trace visible and set to black, on ordered test frames and on the 20 shuffles of the
evaluation ``shuffled20``. Nothing is retrained. The mask is the arm ``trace_masked`` of
scripts/mask_regions.py. Patients with a color-mapped video leave every table: their trace
cannot be told from the image by its color. With the trace visible, the stored predictions
must come out, or the script stops.

Two limits: the models saw no masked images in training, and the mask also covers a little
of the image around the trace.

Writes ``runs/hmcqu/analysis/masked_trace/``:

``groups.csv``
    Macro-F1 and AUROC with a CI, by model, trace and order of the test frames; on shuffled
    frames means over seeds and permutations.
``contrasts.csv``
    Trace masked minus visible on ordered frames, with a paired CI.
``shuffling.csv``
    Response to shuffling with the trace visible and masked: share of changed predictions,
    |dz| (median, quartiles), and macro-F1 on shuffled minus ordered frames (mean, SD and
    range over the 20 permutations; the range is not a CI).
``predictions.csv.gz``, ``info.json``
    Every prediction (``shuffle_seed`` -1: ordered frames), and the share of the image that
    is masked.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mask_regions import (
    MAX_DIFFERENCE,
    MaskedSource,
    Masks,
    build_masks,
    input_identity,
    open_run,
    trained_model,
)
from reproduce import ROOT
from rwma.cv import KEYS, REQUIRED_REPOS, CvRun, read_output
from rwma.sensitivity import _dz, _dz_stats
from rwma.task import Z_COLUMN
from shuffled_training import Bootstrap, difference_rows, mean_metric, score_columns
from supplement import RESAMPLES, Runs

EXPERIMENT, MODELS = "video", ("gru", "r2p1d")
TRACES = {"visible": "full", "masked": "trace_masked"}  # arms of mask_regions.py
IN_ORDER = -1  # shuffle_seed of the ordered frames
COLUMNS = [*KEYS, "y_true", "y_pred", "p_abnormal", "evaluable", Z_COLUMN]


# --------------------------------------------------------------------- predictions
def stored_evaluations(source: Runs, model: str) -> list[tuple[CvRun, CvRun]]:
    """Every run of a model, evaluated on ordered and on shuffled test frames."""
    analysis = f"video_frame_order_{model}"
    ordered, shuffled = (
        source.load(EXPERIMENT, model, source.evaluation(analysis, group))
        for group in ("reference", "shuffled")
    )
    return [
        pair
        for a, b in zip(ordered, shuffled, strict=True)
        for pair in zip(a, b, strict=True)
    ]


@torch.no_grad()
def predict(
    run: CvRun, prepared: tuple, masks: dict[str, Masks], seeds: list[int], device: str
) -> pd.DataFrame:
    """Rows of the test split with the trace visible and masked, ordered and shuffled."""
    task, refs, cache = prepared
    model, test = trained_model(run.run_dir, task, refs, device)
    scheme = run.predictions["scheme"].iloc[0]
    orders = [("original", None), *(("shuffled", seed) for seed in seeds)]
    parts = []
    for trace, arm in TRACES.items():
        loader = task._loader(test, MaskedSource(cache, masks[arm]), train=False)
        outputs = task._predict(model, loader, device, orders)
        for seed, out in zip([IN_ORDER, *seeds], outputs, strict=True):
            rows = task._prediction_rows(out, test)
            rows = rows.loc[rows["scheme"] == scheme, COLUMNS]
            parts.append(rows.assign(trace=trace, shuffle_seed=seed))
    return pd.concat(parts, ignore_index=True)


def require_stored(
    rows: pd.DataFrame, ordered: CvRun, shuffled: CvRun, device: str
) -> None:
    """Stop unless P(abnormal) with the trace visible is that of the stored predictions."""
    scheme = ordered.predictions["scheme"].iloc[0]
    permuted = read_output(shuffled, "permutations.csv", scheme)
    stored = pd.concat([ordered.predictions.assign(shuffle_seed=IN_ORDER), permuted])
    a, b = (
        t.set_index(["shuffle_seed", *KEYS])["p_abnormal"].sort_index()
        for t in (rows[rows["trace"] == "visible"], stored)
    )
    if not a.index.equals(b.index):
        raise SystemExit(
            f"{ordered.run_dir}: other test samples than in the evaluation"
        )
    difference = float((a - b).abs().max())
    if not difference <= MAX_DIFFERENCE[device]:
        raise SystemExit(
            f"{ordered.run_dir}: with the trace visible, the output differs from the "
            f"stored predictions by {difference:.1e}"
        )


# -------------------------------------------------------------------------- tables
def response_to_shuffling(
    ordered: list[pd.DataFrame], shuffled: list[list[pd.DataFrame]]
) -> dict[str, float]:
    """``ordered`` has one table per seed, ``shuffled`` the same for each permutation."""
    changes = [_dz(a, b) for ts in shuffled for a, b in zip(ordered, ts, strict=True)]
    size = _dz_stats(pd.concat(changes, ignore_index=True))
    columns = ("n_units", "changed_pred", "median_abs_dz", "q1_abs_dz", "q3_abs_dz")
    f1 = np.array([mean_metric("macro_f1", ts) for ts in shuffled])
    diff = f1 - mean_metric("macro_f1", ordered)
    return {c: size[c] for c in columns} | {
        "macro_f1_diff": diff.mean(),
        "macro_f1_diff_sd": diff.std(ddof=1),
        "macro_f1_diff_min": diff.min(),
        "macro_f1_diff_median": np.median(diff),
        "macro_f1_diff_max": diff.max(),
    }


def summarize(rows: pd.DataFrame, n_draws: int = RESAMPLES) -> dict[str, pd.DataFrame]:
    """The three tables from the rows of the patients that stay in."""
    tables = {
        key: [t.reset_index(drop=True) for _, t in group.groupby("seed")]
        for key, group in rows.groupby(["model", "trace", "shuffle_seed"])
    }
    bootstrap = Bootstrap(itertools.chain(*tables.values()), n_draws=n_draws)
    seeds = sorted(set(rows["shuffle_seed"]) - {IN_ORDER})
    groups, contrasts, shuffling = [], [], []
    for model in MODELS:
        on_ordered = {}
        for trace in TRACES:
            state = {"model": model, "trace": trace}
            ordered = tables[model, trace, IN_ORDER]
            shuffled = [tables[model, trace, seed] for seed in seeds]
            on_ordered[trace] = bootstrap.scores(ordered)
            for tested_on, scores in (
                ("ordered", on_ordered[trace]),
                ("shuffled", bootstrap.scores(list(itertools.chain(*shuffled)))),
            ):
                size = {
                    "patients": len(bootstrap.patients),
                    "units": int(ordered[0]["evaluable"].sum()),
                }
                row = state | {"tested_on": tested_on} | size | score_columns(scores)
                groups.append(row)
            shuffling.append(state | response_to_shuffling(ordered, shuffled))
        contrasts += [
            {"model": model, "a": "visible", "b": "masked"} | row
            for row in difference_rows(on_ordered["visible"], on_ordered["masked"])
        ]
    return {
        "groups": pd.DataFrame(groups),
        "contrasts": pd.DataFrame(contrasts),
        "shuffling": pd.DataFrame(shuffling),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", choices=["hmcqu"])
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=list(MAX_DIFFERENCE), default="cuda")
    parser.add_argument(
        "--allow-dirty", action="store_true", help="accept runs of uncommitted code"
    )
    args = parser.parse_args()
    out = args.runs / args.dataset / "analysis" / "masked_trace"
    if (out / "groups.csv").exists():
        raise SystemExit(f"finished: {out}")
    source = Runs(args.dataset, args.runs, REQUIRED_REPOS, args.allow_dirty)
    runs = [(m, *pair) for m in MODELS for pair in stored_evaluations(source, m)]

    parts, masks, left_out, seen = [], None, set(), None
    for model, ordered, shuffled in runs:
        prepared = open_run(ordered.run_dir)
        if masks is None:  # data, clip and cache are the same in all runs
            masks, left_out = build_masks(*prepared, colored=True)
            seen = input_identity(*prepared)
        elif input_identity(*prepared) != seen:
            raise SystemExit("the runs differ in cache or clip settings")
        permuted = read_output(shuffled, "permutations.csv")
        seeds = sorted(set(permuted["shuffle_seed"].astype(int)))
        rows = predict(ordered, prepared, masks, seeds, args.device)
        require_stored(rows, ordered, shuffled, args.device)
        cell = {"model": model, "seed": ordered.seed, "fold": ordered.fold}
        parts.append(rows.assign(**cell))
        print(f"{model} seed {ordered.seed} fold {ordered.fold} done", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    rows["left_out"] = rows["patient_id"].isin(left_out)
    tables = summarize(rows[~rows["left_out"]])

    task, refs, _ = prepared
    shares = [
        masks["trace_masked"][ref.payload.loops_for(view)[0].loop_id].mean()
        for ref in refs
        for view in task.spec.views
        if ref.payload.patient_id not in left_out
    ]
    info = {
        "patients_left_out": len(left_out),
        "mean_masked_share": float(np.mean(shares)),
        "device": args.device,
        "torch": torch.__version__,
    }
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "predictions.csv.gz", index=False)
    (out / "info.json").write_text(json.dumps(info, indent=2))
    for name in ("shuffling", "contrasts", "groups"):  # groups.csv last: then finished
        tables[name].to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name}\n{tables[name].round(4).to_string(index=False)}")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
