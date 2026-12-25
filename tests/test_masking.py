"""Masks of scripts/mask_regions.py and tables of scripts/mask_trace.py."""

import numpy as np
import pandas as pd
import pytest
from test_statistics import random_table

from mask_regions import lower_quarter, trace
from mask_trace import IN_ORDER, MODELS, TRACES, summarize
from rwma import stats

# a 200 x 100 crop at (10, 20), padded to 200 x 200 and scaled to 100 x 100
TRANSFORM = {
    "crop_yx": [10, 210, 20, 120],
    "pad_top_left": [0, 50],
    "scale": 0.5,
    "size": 100,
}


def test_lower_quarter_of_the_crop():
    mask = lower_quarter(TRANSFORM)
    assert not mask[:75].any() and mask[75:].all()


def test_lower_quarter_ignores_the_padding():
    wide = {**TRANSFORM, "crop_yx": [0, 100, 0, 200], "pad_top_left": [50, 0]}
    mask = lower_quarter(wide)
    # the crop fills the rows 25 to 75 of the scaled image
    assert not mask[:62].any() and mask[62:].all()


def test_the_trace_is_where_any_frame_is_colored():
    rgb = np.full((3, 240, 160, 3), 90, np.uint8)
    rgb[0, 200:204, 30:60] = (20, 200, 20)  # the marker moves from left to right
    rgb[2, 200:204, 60:90] = (20, 200, 20)
    mask = trace(rgb, TRANSFORM)
    assert mask[95:97, 30:60].all()
    assert not mask[:90].any()
    assert mask.sum() < 32 * 5 + 1


def test_a_color_map_is_not_a_trace():
    rgb = np.full((2, 240, 160, 3), (40, 90, 90), np.uint8)
    assert trace(rgb, TRANSFORM) is None


# ------------------------------------------------------------ the models and the trace
PERMUTATIONS = [0, 1, 2]


def predictions() -> pd.DataFrame:
    """Two seeds. The BiGRU gives the same output with and without the trace."""
    parts = []
    for m, model in enumerate(MODELS):
        for t, trace_ in enumerate(TRACES):
            for seed in range(2):
                for k in (IN_ORDER, *PERMUTATIONS):
                    number = 10 * seed + k + 1 + 100 * m * (1 + t)
                    table = random_table(number, patients=12)
                    p = table["p_abnormal"]
                    table["z_abnormal"] = np.log(p / (1 - p))
                    keys = {"model": model, "trace": trace_, "seed": seed}
                    parts.append(table.assign(**keys, shuffle_seed=k))
    return pd.concat(parts, ignore_index=True)


def test_the_tables_of_the_masked_trace():
    rows = predictions()
    tables = summarize(rows, n_draws=100)

    def replicates(model: str, trace_: str, k: int) -> list[pd.DataFrame]:
        wanted = (rows["model"] == model) & (rows["trace"] == trace_)
        group = rows[wanted & (rows["shuffle_seed"] == k)]
        return [t.reset_index(drop=True) for _, t in group.groupby("seed")]

    def f1(model: str, trace_: str, k: int) -> float:
        return np.mean([stats.pooled_macro_f1(t) for t in replicates(model, trace_, k)])

    groups = tables["groups"].set_index(["model", "trace", "tested_on"])["macro_f1"]
    contrasts = tables["contrasts"].set_index(["model", "metric"])
    shuffling = tables["shuffling"].set_index(["model", "trace"])
    for model in MODELS:
        for trace_ in TRACES:
            ordered = f1(model, trace_, IN_ORDER)
            shuffled = [f1(model, trace_, k) for k in PERMUTATIONS]
            assert groups[model, trace_, "ordered"] == pytest.approx(ordered)
            assert groups[model, trace_, "shuffled"] == pytest.approx(np.mean(shuffled))
            row = shuffling.loc[(model, trace_)]
            assert row["macro_f1_diff"] == pytest.approx(np.mean(shuffled) - ordered)
            assert row["macro_f1_diff_min"] == pytest.approx(min(shuffled) - ordered)
            changed = [
                (a["y_pred"] != b["y_pred"]).mean()
                for k in PERMUTATIONS
                for a, b in zip(
                    replicates(model, trace_, IN_ORDER),
                    replicates(model, trace_, k),
                    strict=True,
                )
            ]
            assert row["changed_pred"] == pytest.approx(np.mean(changed))
        r = stats.paired_replicate_bootstrap(
            replicates(model, "visible", IN_ORDER),
            replicates(model, "masked", IN_ORDER),
            stats.auroc,
            n_resamples=100,
        )
        found = contrasts.loc[(model, "auroc"), ["diff", "ci_low", "ci_high"]]
        assert found.tolist() == pytest.approx([r["diff"], r["lo"], r["hi"]])
    assert (contrasts.loc["gru", ["diff", "ci_low", "ci_high"]] == 0).all(axis=None)
    assert (contrasts.loc["r2p1d", "diff"] != 0).all()
