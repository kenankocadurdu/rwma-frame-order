"""Statistics on examples small enough to check by hand."""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from rwma import stats
from rwma.threshold import apply_threshold, select_threshold
from supplement import call_highest, matched_calls, region_cells, within_region_auroc


def table(rows) -> pd.DataFrame:
    columns = ["patient_id", "study_id", "unit", "y_true", "y_pred", "p_abnormal"]
    df = pd.DataFrame(rows, columns=columns)
    df["evaluable"] = df["y_true"].notna()
    return df


def random_table(seed: int, patients: int = 30, noise: float = 0.3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    truth = np.random.default_rng(0)
    rows = []
    for i in range(patients):
        for unit in ("Anterior", "Inferior", "Apex"):
            y = int(truth.random() < 0.4)
            p = float(np.clip(0.3 + 0.3 * y + noise * rng.normal(), 0.01, 0.99))
            rows.append((f"p{i:02d}", "s", unit, y, int(p > 0.5), p))
    df = table(rows)
    df["fold"] = df["patient_id"].str[1:].astype(int) % 5
    return df


def test_pooled_macro_f1_leaves_out_units_that_cannot_be_evaluated():
    df = table(
        [
            ("p1", "s", "Anterior", 1, 1, 0.9),
            ("p2", "s", "Anterior", 0, 0, 0.1),
            ("p1", "s", "Apex", 0, 1, 0.6),
            ("p2", "s", "Apex", 0, 0, 0.2),
            ("p3", "s", "Apex", None, 1, 0.9),
        ]
    )
    # TP 1, FP 1, TN 2, FN 0: F1 of abnormal 2/3, of normal 4/5
    assert stats.pooled_macro_f1(df) == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_auroc_is_undefined_with_one_class():
    df = table([("p1", "s", "Apex", 0, 0, 0.1), ("p2", "s", "Apex", 0, 1, 0.7)])
    assert math.isnan(stats.auroc(df))


def test_a_model_does_not_differ_from_itself():
    df = random_table(1)
    r = stats.paired_cluster_bootstrap(df, df, stats.auroc, n_resamples=50)
    assert (r["diff"], r["lo"], r["hi"]) == (0, 0, 0)


def test_replicates_share_the_patient_resample():
    """Two replicates with the same predictions give the CI of one replicate."""
    a, b = random_table(1), random_table(2)
    one, two = (
        stats.paired_replicate_bootstrap([a] * n, [b] * n, stats.auroc, n_resamples=200)
        for n in (1, 2)
    )
    assert two["diff"] == pytest.approx(one["diff"])
    assert two["lo"] == pytest.approx(one["lo"])
    assert two["hi"] == pytest.approx(one["hi"])


def test_matched_calls_take_the_highest_scores():
    df = table(
        [
            ("p1", "s", "Anterior", 1, 0, 0.4),
            ("p2", "s", "Anterior", 0, 0, 0.3),
            ("p1", "s", "Apex", 1, 0, 0.2),
            ("p2", "s", "Apex", 0, 0, 0.1),
            ("p3", "s", "Apex", None, 0, 0.9),
        ]
    )
    called = call_highest(df).set_index(["patient_id", "unit"])["y_pred"]
    # two units are abnormal, so two are called: the row without a label does not count
    assert called[called == 1].index.tolist() == [
        ("p1", "Anterior"),
        ("p2", "Anterior"),
    ]


def test_matched_calls_break_ties_in_the_order_of_the_keys():
    rows = [
        ("p1", "s", "Anterior", 0, 0, 0.9),
        ("p1", "s", "Apex", 1, 0, 0.5),
        ("p2", "s", "Anterior", 1, 0, 0.5),
    ]
    called = call_highest(table(rows[::-1])).set_index(["patient_id", "unit"])["y_pred"]
    # two calls: the highest score, then the first of the two units with 0.5
    assert called[called == 1].index.tolist() == [("p1", "Anterior"), ("p1", "Apex")]


def test_matched_calls_give_the_bigru_minus_pooling():
    truth = [int(i % 2 == 0) for i in range(12)]
    good = [0.9 if y else 0.1 for y in truth]
    swapped = [good[1], good[0], *good[2:]]
    pool, gru = (
        table(
            [
                (f"p{i:02d}", "s", "Apex", y, 0, p)
                for i, (y, p) in enumerate(zip(truth, scores, strict=True))
            ]
        )
        for scores in (swapped, good)
    )
    row = matched_calls({"pool": [pool], "gru": [gru]}).iloc[0]
    assert (row["a"], row["b"], row["calls"]) == ("pool", "gru", 6)
    # pooling misses one of the six abnormal units and calls one normal unit abnormal
    assert row["mean_a"] == pytest.approx(5 / 6)
    assert row["mean_b"] == 1
    assert row["diff"] == pytest.approx(1 / 6)


def test_a_shifted_score_is_no_difference_with_matched_calls():
    df = random_table(1)
    shifted = df.assign(p_abnormal=df["p_abnormal"] ** 0.5)
    shifted["y_pred"] = (shifted["p_abnormal"] > 0.5).astype(int)
    assert stats.pooled_macro_f1(shifted) != stats.pooled_macro_f1(df)
    row = matched_calls({"pool": [df], "gru": [shifted]}).iloc[0]
    assert (row["diff"], row["ci_low"], row["ci_high"]) == (0, 0, 0)


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_the_unit_prior_uses_the_training_part_only():
    train = table(
        [(f"p{i}", "s", "Apex", int(i < 6), 0, 0.5) for i in range(10)]
        + [(f"p{i}", "s", "Anterior", int(i < 2), 0, 0.5) for i in range(10)]
    )
    test = table([("q", "s", "Apex", 0, 0, 0.5), ("q", "s", "Anterior", 1, 0, 0.5)])
    prior = stats.unit_prior_baseline(train, test).set_index("unit")
    assert prior["p_abnormal"].to_dict() == {"Apex": 0.6, "Anterior": 0.2}
    assert prior["y_pred"].to_dict() == {"Apex": 1, "Anterior": 0}


def test_the_threshold_is_the_best_one_and_ties_go_to_the_one_closest_to_half():
    rows = [("p1", "s", "Apex", 1, 0, 0.45), ("p2", "s", "Apex", 0, 0, 0.20)]
    df = table(rows)
    candidates = np.round(np.arange(1, 100) / 100, 2)
    threshold, value = select_threshold(
        df, candidates, stats.pooled_macro_f1, ("normal", "abnormal")
    )
    assert (threshold, value) == (0.44, 1.0)
    assert apply_threshold(df, 0.44, ("normal", "abnormal")).tolist() == [1, 0]


def test_within_region_auroc_is_a_mean_over_folds_and_then_regions():
    df = random_table(3, patients=60)
    patients = np.array(sorted(df["patient_id"].unique()))
    regions = []
    for _, unit in df.groupby("unit"):
        folds = [
            roc_auc_score(f["y_true"], f["p_abnormal"])
            for _, f in unit.groupby("fold")
            if f["y_true"].nunique() == 2
        ]
        regions.append(np.mean(folds))
    cells = region_cells(df, patients)
    weight = np.ones((1, len(patients)))
    value = within_region_auroc(df["p_abnormal"].to_numpy(), cells, weight)
    assert value[0] == pytest.approx(np.mean(regions))
