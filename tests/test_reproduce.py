"""The whole chain on synthetic data (CPU): train, evaluate, analyze."""

import subprocess
import sys

import pandas as pd
import pytest

from reproduce import ROOT, load
from rwma.cv import REQUIRED_REPOS
from supplement import Runs, selected_epoch


def start(runs, experiment) -> subprocess.Popen:
    command = [sys.executable, str(ROOT / "scripts" / "reproduce.py"), "all"]
    command += ["synthetic", experiment, "--runs", str(runs), "--allow-dirty"]
    return subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    """Analyses of all experiments; a second start must find everything finished."""
    runs = tmp_path_factory.mktemp("runs")
    for attempt in range(2):
        processes = [start(runs, name) for name in load("synthetic")[1]]
        for process in processes:
            text = process.communicate()[0]
            assert process.returncode == 0, text
            assert ("\n--- " in text) == (attempt == 0), text
    return runs / "synthetic" / "analysis"


def test_all_analyses_are_written(output):
    names = {p.parent.name for p in output.glob("*/summary.md")}
    _, experiments = load("synthetic")
    assert names == {name for spec in experiments.values() for name in spec["analyses"]}


def test_one_shuffle_is_the_first_of_the_twenty(output):
    one = pd.read_csv(output / "shuffled" / "contrasts.csv").set_index("metric")
    all_ = pd.read_csv(output / "frame_order" / "replicates.csv")
    first = all_[(all_["group"] == "shuffled") & (all_["shuffle_seed"] == 0)]
    assert one.loc["macro_f1", "mean_b"] == pytest.approx(first["macro_f1"].mean())


def test_pooling_and_gru_are_compared_on_the_same_units(output):
    models = pd.read_csv(output / "main" / "models.csv").set_index("group")
    assert set(models.index) == {"pool", "gru", "unit_prior"}


def test_order_task_runs_have_selected_epochs(output):
    """scripts/supplement.py reads these runs in the scheme of the order task."""
    source = Runs("synthetic", output.parents[1], REQUIRED_REPOS, allow_dirty=True)
    (folds,) = source.load("order", "gru")
    assert len(folds) == source.base["data"]["split"]["n_folds"]
    assert all(selected_epoch(run) >= 1 for run in folds)


def test_both_trainings_are_compared(output):
    """scripts/shuffled_training.py agrees with the analyses that read the same runs."""
    command = [sys.executable, str(ROOT / "scripts" / "shuffled_training.py")]
    command += ["synthetic", "--runs", str(output.parents[1]), "--allow-dirty"]
    done = subprocess.run(
        [*command, "--bootstrap-seeds", "2"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    folder = output / "shuffled_training"
    groups = pd.read_csv(folder / "groups.csv").set_index("group")
    contrasts = pd.read_csv(folder / "contrasts.csv").set_index(["a", "metric"])
    ordered = pd.read_csv(output / "main" / "models.csv").set_index("group")
    order = "shuffled_training_frame_order"
    permutations = (
        pd.read_csv(output / order / "replicates.csv").groupby("group").mean()
    )
    plain = pd.read_csv(output / "shuffled_training_ordered_test" / "models.csv")
    for metric in ("macro_f1", "auroc"):
        value = groups[metric]
        assert value["gru"] == pytest.approx(ordered.loc["gru", metric])
        assert value["pool"] == pytest.approx(ordered.loc["pool", metric])
        assert value["gru_shuffled"] == pytest.approx(
            permutations.loc["shuffled", metric]
        )
        assert value["gru_shuffled_ordered_test"] == pytest.approx(plain[metric][0])
        assert contrasts.loc[("gru", metric), "diff"] == pytest.approx(
            value["gru_shuffled"] - value["gru"]
        )
