"""Training on shuffled frames: the option, and the statistics of the comparison."""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from test_statistics import random_table

from medai.config import ExperimentConfig
from medai.plugins import load_plugins
from medai.tasks import build_task
from reproduce import cells, load, run_config
from rwma import stats
from rwma.config import parse_task_params
from rwma.data.dataset import sample_indices
from rwma.task import frame_permutation
from shuffled_training import Bootstrap, Group, bootstrap_seed_tables, difference_rows
from supplement import interval, require_same

OPTION = "train_frame_order"
RUN_SEED = 3


def data(order: str | None = None, train: bool = True, **changes) -> SimpleNamespace:
    """Task, references and dataset on synthetic data; random loop and temporal jitter."""
    base, experiments = load("synthetic")
    config = run_config(base, "main", experiments["main"], "gru", RUN_SEED, fold=0)
    config = copy.deepcopy(config)
    config["task_params"] |= {"loop_policy": "random_train"} | changes
    if order is not None:
        config["task_params"][OPTION] = order
    cfg = ExperimentConfig.from_dict(config)
    load_plugins(cfg.plugins)
    task = build_task(cfg)
    refs, source = task.build_data()
    loader = task._loader(refs, source, train=train)
    return SimpleNamespace(
        task=task, refs=refs, source=source, loader=loader, items=loader.dataset
    )


def draw(items, index: int, seed: int) -> dict:
    torch.manual_seed(seed)
    return items[index]


def order_of(shuffled: np.ndarray, ordered: np.ndarray) -> list[int]:
    """Positions of the shuffled frames in the ordered clip; both must hold the same frames.
    The synthetic frames are noisy, so no two are equal."""
    a, b = ([f.tobytes() for f in clip] for clip in (ordered, shuffled))
    assert len(set(a)) == len(a) and sorted(a) == sorted(b)
    return [a.index(f) for f in b]


# ---------------------------------------------------------------------- the option
def test_the_option_is_off_by_default_and_then_not_part_of_the_config():
    params = load("synthetic")[0]["task_params"]
    off = parse_task_params(params)[0]
    assert off.train_frame_order == "original"
    assert OPTION not in off.to_dict()
    explicit = parse_task_params({**params, OPTION: "original"})[0]
    assert explicit.to_dict() == off.to_dict()
    on = parse_task_params({**params, OPTION: "shuffled"})[0].to_dict()
    assert on == {**off.to_dict(), OPTION: "shuffled"}
    assert parse_task_params(on)[0].to_dict() == on


@pytest.mark.parametrize(
    "changes, message",
    [
        ({OPTION: "reversed"}, "must be one of"),
        ({OPTION: True}, "must be one of"),
        ({OPTION: None}, "must be one of"),
        ({OPTION: "shuffled", "order_control": True}, "cannot be combined"),
        ({OPTION: "shuffled", "clip": {"n_frames": 1}}, "at least two frames"),
    ],
)
def test_invalid_settings_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        parse_task_params({**load("synthetic")[0]["task_params"], **changes})


@pytest.mark.parametrize("order", [None, "original"])
@pytest.mark.parametrize("n_frames", [6, 40])  # 40: some clips are padded
def test_without_the_option_an_example_is_sampled_as_before(order, n_frames):
    """One seed from torch, then loop and frames per view from one numpy generator."""
    d = data(order, clip={"n_frames": n_frames})
    for i, ref in enumerate(d.refs):
        torch.manual_seed(100 + i)
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        state = torch.get_rng_state()
        item, study = draw(d.items, i, 100 + i), d.source(ref)
        assert torch.equal(torch.get_rng_state(), state)
        for v, view in enumerate(d.task.spec.views):
            n = 0
            if loops := study.loops_for(view):
                loop = loops[int(rng.integers(len(loops)))]
                frames = d.source.read_frames(study, loop)
                index = sample_indices(len(frames), d.task.spec.cfg.clip, rng=rng)
                n = len(index)
                assert np.array_equal(item["clips"][v, :n], frames[index])
            assert item["time_mask"][v].tolist() == [t < n for t in range(n_frames)]
            assert not item["clips"][v, n:].any()


@pytest.mark.parametrize("n_frames", [12, 64])  # 64: every clip is padded
def test_the_option_changes_nothing_but_the_order_of_the_frames(n_frames):
    plain, shuffled = (data(o, clip={"n_frames": n_frames}) for o in (None, "shuffled"))
    for i in range(len(plain.refs)):
        a, state = draw(plain.items, i, i), torch.get_rng_state()
        b = draw(shuffled.items, i, i)
        assert torch.equal(torch.get_rng_state(), state)  # same batches, augmentation
        assert a["meta"] == b["meta"]
        for key in ("view_mask", "time_mask", "labels", "label_mask"):
            assert np.array_equal(a[key], b[key])
        for v, n in enumerate(a["time_mask"].sum(axis=1)):
            order = order_of(b["clips"][v, :n], a["clips"][v, :n])
            assert n == 0 or order != sorted(order)
            assert n < n_frames or n_frames == 12
            assert not b["clips"][v, n:].any()  # the padding stays at the end


def test_every_draw_and_every_view_gets_a_new_permutation():
    fixed = {
        "clip": {"n_frames": 12, "temporal_jitter": False},
        "loop_policy": "first",
    }
    ordered, shuffled = (
        data(train=False, **fixed).items,
        data("shuffled", **fixed).items,
    )

    def orders() -> list[tuple[int, ...]]:
        torch.manual_seed(0)
        out = []
        for i in [0, 2] * 4:  # two patients with all three views, drawn four times
            a, b = ordered[i], shuffled[i]
            out += [tuple(order_of(b["clips"][v], a["clips"][v])) for v in range(3)]
        return out

    first = orders()
    assert len(set(first)) == len(first) == 24
    assert orders() == first  # the same seed gives the same training


# ------------------------------------------------------- validation and test clips
class Recorder(torch.nn.Module):
    """Keeps the clips that it gets, as [batch, view, frame, height, width]."""

    def __init__(self, task) -> None:
        super().__init__()
        self.views, self.shape = task.spec.views, (len(task.units), task.spec.n_classes)
        self.seen: list[torch.Tensor] = []

    def forward(self, views, view_mask, time_mask):
        clips = torch.stack([views[v][:, :, 0] for v in self.views], dim=1)
        self.seen.append((clips * 255).round().to(torch.uint8))
        return torch.zeros(len(view_mask), *self.shape)

    @property
    def clips(self) -> np.ndarray:
        return torch.cat(self.seen).numpy()


def test_validation_uses_the_fixed_permutation_of_shuffle_seed_0():
    clip = {"n_frames": 40}  # some clips are padded
    for order in (None, "shuffled"):
        d = data(order, train=False, clip=clip)
        expected = np.stack([d.items[i]["clips"] for i in range(len(d.refs))])
        for i in range(len(d.refs) if order else 0):
            meta, mask = d.items[i]["meta"], d.items[i]["time_mask"]
            for v, view in enumerate(d.task.spec.views):
                key = (0, RUN_SEED, meta["patient_id"], meta["study_id"], view)
                n = int(mask[v].sum())
                permutation = frame_permutation(n, *key)
                expected[i, v, :n] = expected[i, v][permutation]
        for _ in range(2):  # the same in every epoch
            model = Recorder(d.task)
            d.task.validate(model, d.loader, "cpu")
            assert np.array_equal(model.clips, expected)


@pytest.mark.parametrize(
    "options", [{}, {"frame_order": "shuffled", "shuffle_seed": 0}]
)
def test_the_test_clips_do_not_depend_on_the_option(tmp_path, options):
    seen = []
    for order in ("original", "shuffled"):
        d = data(order, train=False)
        d.task.set_eval_options(options)
        model = Recorder(d.task)
        (tmp_path / order).mkdir()
        d.task.evaluate(model, d.refs, d.source, tmp_path / order, "cpu", 10)
        seen.append(model.clips)
    assert np.array_equal(*seen)
    stored = np.stack([d.items[i]["clips"] for i in range(len(d.refs))])
    assert np.array_equal(seen[0], stored) == (not options)


# ------------------------------------------------------------------- the experiment
def test_the_runs_differ_from_those_on_ordered_frames_in_the_option_only():
    base, experiments = load("hmcqu")
    video, shuffled = experiments["video"], experiments["shuffled_training"]
    assert shuffled["models"] == {"r2p1d": video["models"]["r2p1d"]}
    assert shuffled["seeds"] == video["seeds"]
    assert shuffled["evaluations"]["r2p1d"] == video["evaluations"]["r2p1d"]
    for cell in cells(base, shuffled):
        a = run_config(base, "video", video, *cell)
        b = run_config(base, "shuffled_training", shuffled, *cell)
        assert b.pop("name") == "shuffled_training" and a.pop("name") == "video"
        assert b["task_params"].pop(OPTION) == "shuffled"
        assert a == b


def test_runs_with_another_split_are_not_compared():
    def runs(test: list[str]):
        run = SimpleNamespace(
            run_dir="run",
            manifest={"train": ["a"], "val": ["b"], "test": test},
            run_context={"data": {"manifest_sha256": "1"}, "task": {}},
        )
        return [[run]]

    require_same(runs(["c"]), runs(["c"]))
    with pytest.raises(SystemExit, match="split"):
        require_same(runs(["c"]), runs(["d"]))


# -------------------------------------------------------------------- the bootstrap
def tables(first: int, n: int) -> list[pd.DataFrame]:
    """Replicates with the same patients and labels, but other predictions."""
    return [random_table(first + i, patients=12) for i in range(n)]


def test_the_shared_draws_give_the_intervals_of_the_statistics_module():
    a, b = tables(1, 2), tables(5, 2)
    bootstrap = Bootstrap([*a, *b], seed=4, n_draws=60)
    of_a, of_b = bootstrap.scores(a), bootstrap.scores(b)
    difference = {row["metric"]: row for row in difference_rows(of_a, of_b)}
    for metric, statistic in (
        ("macro_f1", stats.pooled_macro_f1),
        ("auroc", stats.auroc),
    ):
        one = stats.replicate_bootstrap(a, statistic, n_resamples=60, seed=4)
        found = (of_a[metric].value, *interval(of_a[metric].draws))
        expected = (one["point"], one["lo"], one["hi"], one["n_valid"])
        assert found == pytest.approx(expected, abs=1e-12)
        two = stats.paired_replicate_bootstrap(a, b, statistic, n_resamples=60, seed=4)
        found = [difference[metric][k] for k in ("diff", "ci_low", "ci_high")]
        assert found == pytest.approx([two["diff"], two["lo"], two["hi"]], abs=1e-12)


def test_draws_with_one_class_only_are_left_out():
    # three patients, one of them without an abnormal unit: some draws take only that one
    few = [t[t["patient_id"] < "p03"].reset_index(drop=True) for t in tables(1, 2)]
    scores = Bootstrap(few, n_draws=60).scores(few)
    for metric, statistic in (
        ("macro_f1", stats.pooled_macro_f1),
        ("auroc", stats.auroc),
    ):
        r = stats.replicate_bootstrap(few, statistic, n_resamples=60, seed=0)
        assert interval(scores[metric].draws)[2] == r["n_valid"] < 60


def test_other_bootstrap_seeds_repeat_the_same_difference():
    a, b = tables(1, 2), tables(5, 2)
    bootstrap = Bootstrap([*a, *b], n_draws=60)
    groups = [Group(runs=[], tables=[[t] for t in ts]) for ts in (a, b)]
    table, summary = bootstrap_seed_tables(*groups, bootstrap, n_seeds=3)
    assert table["bootstrap_seed"].tolist() == [1, 2, 3]
    for row in table.itertuples():
        r = stats.paired_replicate_bootstrap(
            a, b, stats.pooled_macro_f1, n_resamples=60, seed=row.bootstrap_seed
        )
        assert (row.ci_low, row.ci_high) == pytest.approx((r["lo"], r["hi"]), abs=1e-12)
    summary = summary.iloc[0]
    assert summary["ci_low_min"] == table["ci_low"].min()
    assert summary["seeds_with_ci_low_below_margin"] == (table["ci_low"] < -0.03).sum()
    assert summary["pooled_draws"] == 180
