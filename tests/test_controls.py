"""Frame-order controls: what they change and what they must leave alone."""

import copy

import numpy as np
import pytest
import torch
from torch import nn

from medai.config import ExperimentConfig
from medai.plugins import load_plugins
from medai.tasks import build_task
from reproduce import load, run_config
from rwma.models import MaskedGRU, MaskedMeanPool, MultiViewUnitNet, fill_padding
from rwma.task import frame_permutation, reverse_frames, shuffle_frames

VIEWS = ["A4C", "A2C"]
LENGTHS = [[6, 4], [6, 6]]  # frames per clip and view; the rest is padding


def batch() -> dict:
    """Two clips with two views; every frame has its own value, padding is zero."""
    clips = torch.zeros(2, 2, 6, 16, 16)
    mask = torch.zeros(2, 2, 6, dtype=torch.bool)
    for b, lengths in enumerate(LENGTHS):
        for v, n in enumerate(lengths):
            brightness = torch.arange(1, n + 1).view(n, 1, 1)
            clips[b, v, :n] = brightness * torch.rand(n, 16, 16)
            mask[b, v, :n] = True
    meta = [{"patient_id": f"p{b}", "study_id": f"s{b}"} for b in range(2)]
    return {"clips": clips, "time_mask": mask, "meta": meta}


def frames(clip: torch.Tensor) -> set:
    return {tuple(f.flatten().tolist()) for f in clip}


def test_the_permutation_depends_only_on_its_key():
    a = frame_permutation(16, 0, 3, "patient", "study", "A4C")
    assert sorted(a) == list(range(16))
    assert (a == frame_permutation(16, 0, 3, "patient", "study", "A4C")).all()
    assert (a != frame_permutation(16, 1, 3, "patient", "study", "A4C")).any()
    assert (a != frame_permutation(16, 0, 3, "patient", "study", "A2C")).any()


def test_shuffling_moves_frames_and_leaves_the_padding_in_place():
    original = batch()
    shuffled = {**original, "clips": original["clips"].clone()}
    shuffle_frames(shuffled, VIEWS, shuffle_seed=0, run_seed=0)
    assert not torch.equal(original["clips"], shuffled["clips"])
    for b, lengths in enumerate(LENGTHS):
        for v, n in enumerate(lengths):
            before, after = original["clips"][b, v], shuffled["clips"][b, v]
            assert frames(before[:n]) == frames(after[:n])
            assert not after[n:].any()


def test_reversing_twice_gives_the_original_clip():
    original = batch()
    clip = {**original, "clips": original["clips"].clone()}
    reverse_frames(clip, VIEWS)
    n = LENGTHS[0][1]
    assert torch.equal(clip["clips"][0, 1, :n], original["clips"][0, 1, :n].flip(0))
    assert not clip["clips"][0, 1, n:].any()
    reverse_frames(clip, VIEWS)
    assert torch.equal(clip["clips"], original["clips"])


@pytest.mark.parametrize("temporal", ["mean", "gru"])
def test_only_the_order_free_model_ignores_the_frame_order(temporal):
    torch.manual_seed(0)
    net = MultiViewUnitNet(VIEWS, num_units=3, num_classes=2, temporal=temporal).eval()
    original = batch()
    shuffled = {**original, "clips": original["clips"].clone()}
    shuffle_frames(shuffled, VIEWS, shuffle_seed=0, run_seed=0)

    def logits(b):
        views = {v: b["clips"][:, i].unsqueeze(2) for i, v in enumerate(VIEWS)}
        return net(views, torch.ones(2, 2, dtype=torch.bool), b["time_mask"])

    with torch.no_grad():
        change = (logits(original) - logits(shuffled)).abs().max().item()
    assert change < 1e-7 if temporal == "mean" else change > 1e-5


def test_a_short_clip_is_resampled_in_order_for_the_video_encoder():
    clip = torch.arange(1, 7, dtype=torch.float32).view(1, 6, 1)
    mask = torch.tensor([[True, True, True, True, False, False]])
    filled = fill_padding(clip * mask.unsqueeze(-1), mask)
    assert filled.flatten().tolist() == [1, 1, 2, 3, 3, 4]


# ---------------------------------------------------------------- positive control
def order_task(**changes):
    base, experiments = load("synthetic")
    config = run_config(base, "order", experiments["order"], "gru", seed=0, fold=0)
    config = copy.deepcopy(config)
    config["task_params"].update(changes)
    cfg = ExperimentConfig.from_dict(config)
    load_plugins(cfg.plugins)
    return build_task(cfg)


def test_every_study_gives_an_ordered_and_a_shuffled_sample_of_the_same_frames():
    task = order_task()
    refs, source = task.build_data()
    data = task._loader(refs, source, train=False).dataset
    assert len(data) == 2 * len(refs)
    for i in range(len(refs)):
        ordered, shuffled = data[2 * i], data[2 * i + 1]
        assert (ordered["labels"], shuffled["labels"]) == ([0], [1])
        assert ordered["meta"]["patient_id"] == shuffled["meta"]["patient_id"]
        assert (ordered["clips"] != shuffled["clips"]).any()
        a = np.sort(ordered["clips"].reshape(*ordered["clips"].shape[:2], -1), axis=1)
        b = np.sort(shuffled["clips"].reshape(*a.shape), axis=1)
        assert (a == b).all()
        again = data[2 * i + 1]
        assert (again["clips"] == shuffled["clips"]).all()  # fixed in evaluation


def sequences(n: int, generator: torch.Generator):
    """n sets of vectors, each once in rising (0) and once in falling order (1)."""
    x = torch.randn(n, 8, 8, generator=generator)
    order = x[:, :, :1].argsort(dim=1).expand_as(x)
    rising = x.gather(1, order)
    data = torch.cat([rising, rising.flip(1)])
    labels = torch.cat([torch.zeros(n), torch.ones(n)]).long()
    return data, torch.ones(2 * n, 8, dtype=torch.bool), labels


@pytest.mark.parametrize("module", [MaskedMeanPool, MaskedGRU])
def test_the_gru_can_learn_an_order_that_pooling_cannot_see(module):
    torch.manual_seed(0)
    temporal = module(8)
    head = nn.Linear(temporal.out_dim, 2)
    parameters = [*temporal.parameters(), *head.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=0.01)
    generator = torch.Generator().manual_seed(1)
    for _ in range(200):
        x, mask, y = sequences(32, generator)
        loss = nn.functional.cross_entropy(head(temporal(x, mask)), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x, mask, y = sequences(128, torch.Generator().manual_seed(2))
    with torch.no_grad():
        predicted = head(temporal(x, mask)).argmax(1)
    accuracy = (predicted == y).float().mean().item()
    if module is MaskedMeanPool:  # both samples of a pair get the same prediction
        assert accuracy == 0.5
    else:
        assert accuracy > 0.9
