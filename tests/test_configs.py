"""Experiment lists, configs and analysis definitions fit together."""

import pytest
import yaml

from analyze import KINDS
from medai.config import ExperimentConfig
from reproduce import CONFIGS, DATASETS, cells, evaluations, load, run_config
from rwma.config import parse_task_params

RUNS = {"main": 75, "video": 75, "order": 10, "epoch": 5, "order_epoch": 5, "long": 10}
ONLY = {"hmcqu": {"shuffled_training": 25}, "segrwma": {}}


@pytest.mark.parametrize("dataset", list(ONLY))
def test_number_of_runs(dataset):
    base, experiments = load(dataset)
    found = {n: len(list(cells(base, s))) for n, s in experiments.items()}
    assert found == RUNS | ONLY[dataset]


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_run_config_is_valid(dataset):
    base, experiments = load(dataset)
    for name, spec in experiments.items():
        for model, seed, fold in cells(base, spec):
            config = run_config(base, name, spec, model, seed, fold)
            cfg = ExperimentConfig.from_dict(config)
            parse_task_params(cfg.task_params)
            assert (cfg.seed, cfg.data.split.fold) == (seed, fold)
            assert cfg.model.name == spec["models"][model]["model.name"]


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_analysis_is_used_once_and_loads(dataset):
    _, experiments = load(dataset)
    listed = [a for spec in experiments.values() for a in spec["analyses"]]
    files = sorted((CONFIGS / dataset / "analysis").glob("*.yaml"))
    assert sorted(listed) == [f.stem for f in files]
    for f in files:
        raw = yaml.safe_load(f.read_text())
        assert raw["name"] == f.stem
        KINDS[raw.get("kind")][0](f)


def _evaluations_of(raw: dict) -> list[tuple[str, dict]]:
    """(name, options) of the extra evaluations that an analysis reads."""
    entries = [raw.get("reference"), raw.get("validation"), raw.get("test")]
    entries += (raw.get("perturbations") or {}).values()
    for model in (raw.get("models") or {}).values():
        entries.append(model.get("evaluation") if isinstance(model, dict) else None)
    out = []
    for entry in entries:
        if entry:
            epochs = raw.get("epochs") or [None]
            names = {entry["name"].format(epoch=e) for e in epochs}
            out += [(name, entry.get("options") or {}) for name in names]
    return out


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_evaluations_that_an_analysis_reads_are_made(dataset):
    _, experiments = load(dataset)
    for spec in experiments.values():
        made = {
            e["name"]: e["options"]
            for m in spec["models"]
            for e in evaluations(spec, m)
        }
        for name in spec["analyses"]:
            path = CONFIGS / dataset / "analysis" / f"{name}.yaml"
            for evaluation, options in _evaluations_of(
                yaml.safe_load(path.read_text())
            ):
                assert made[evaluation] == options, (name, evaluation)
