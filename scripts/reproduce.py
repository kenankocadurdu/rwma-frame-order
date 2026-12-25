#!/usr/bin/env python3
"""Train, evaluate and analyze the experiments of the paper.

    python scripts/reproduce.py plan hmcqu
    python scripts/reproduce.py train hmcqu main --data-root /path/to/HMC-QU
    python scripts/reproduce.py evaluate hmcqu main
    python scripts/reproduce.py analyze hmcqu main

``configs/<dataset>/base.yaml`` is the full config of one run and
``configs/<dataset>/experiments.yaml`` lists the experiments. Every step skips what is
already finished, so an interrupted step can be started again. Outputs:

    runs/<dataset>/<experiment>/configs/     config of every run
    runs/<dataset>/<experiment>/runs.csv     finished runs: model, seed, fold, run_dir
    runs/<dataset>/<experiment>/<time>/      one run (weights, eval/, eval_<name>/)
    runs/<dataset>/analysis/<name>/          tables and summary.md of one analysis
"""

from __future__ import annotations

import argparse
import copy
import csv
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DATASETS = ("hmcqu", "segrwma", "synthetic")
RUN_FIELDS = ["model", "seed", "fold", "run_dir"]


def load(dataset: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Base config and experiments of a dataset."""
    folder = CONFIGS / dataset
    base = yaml.safe_load((folder / "base.yaml").read_text())
    experiments = yaml.safe_load((folder / "experiments.yaml").read_text())
    return base, experiments["experiments"]


def set_key(config: dict[str, Any], dotted: str, value: Any) -> None:
    """``set_key(c, "train.val_interval", 100)``; the parent keys must exist."""
    *parents, last = dotted.split(".")
    for key in parents:
        config = config[key]
    config[last] = copy.deepcopy(value)


def run_config(
    base: dict[str, Any],
    experiment: str,
    spec: dict[str, Any],
    model: str,
    seed: int,
    fold: int,
) -> dict[str, Any]:
    """Config of one run: the base config with the changes of the experiment."""
    config = copy.deepcopy(base)
    config["name"] = experiment
    for changes in (spec.get("changes") or {}, spec["models"][model]):
        for key, value in changes.items():
            set_key(config, key, value)
    config["seed"] = seed
    config["data"]["split"]["fold"] = fold
    return config


def cells(base: dict[str, Any], spec: dict[str, Any]) -> Iterator[tuple[str, int, int]]:
    """(model, seed, fold) of every run of an experiment."""
    for seed in spec["seeds"]:
        for fold in range(base["data"]["split"]["n_folds"]):
            for model in spec["models"]:
                yield model, seed, fold


def evaluations(spec: dict[str, Any], model: str) -> list[dict[str, Any]]:
    """Extra evaluations of a model's runs, one entry per kept epoch if asked for."""
    out = []
    for name, entry in ((spec.get("evaluations") or {}).get(model) or {}).items():
        for epoch in entry.get("epochs") or [None]:
            out.append(
                {
                    "name": name if epoch is None else name.format(epoch=epoch),
                    "options": entry.get("options") or {},
                    "subset": entry.get("subset", "test"),
                    "checkpoint": None if epoch is None else f"epoch_{epoch:03d}",
                }
            )
    return out


def run_folder(runs: Path, dataset: str, experiment: str) -> Path:
    return runs / dataset / experiment


def finished_runs(folder: Path) -> dict[tuple[str, int, int], Path]:
    path = folder / "runs.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {
            (r["model"], int(r["seed"]), int(r["fold"])): Path(r["run_dir"])
            for r in csv.DictReader(f)
        }


def _record(folder: Path, model: str, seed: int, fold: int, run_dir: Path) -> None:
    path = folder / "runs.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        if new:
            writer.writerow(RUN_FIELDS)
        writer.writerow([model, seed, fold, run_dir])


def _call(command: list[str]) -> str:
    """Run a command, print its output as it comes and return it."""
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT
    )
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    if process.wait() != 0:
        raise SystemExit(f"failed: {' '.join(command)}")
    return "".join(lines)


def _paths(config: dict[str, Any], dataset: str, args: argparse.Namespace) -> None:
    """Replace the paths of the base config by those of the command line."""
    runs = args.runs.resolve()
    config["output_dir"] = str(runs / dataset)
    cache = config["task_params"].get("cache")
    if cache:
        cache["root"] = str(runs / "cache")
    if args.data_root is not None:
        config["data"]["root"] = str(args.data_root.resolve())
    if config["data"].get("content_manifest"):
        config["data"]["content_manifest"] = str(runs / dataset / "MANIFEST.sha256")
    if args.allow_dirty:
        config["tracking"]["require_clean"] = False


def _manifest(config: dict[str, Any]) -> None:
    """Write the content manifest of the dataset if there is none yet."""
    path = config["data"].get("content_manifest")
    if path and not Path(path).exists():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        print(f"hashing the files of {config['data']['root']}", flush=True)
        _call(
            [sys.executable, "-m", "medai.cli.manifest", "build"]
            + [config["data"]["root"], path]
        )


def _selected(args: argparse.Namespace, model: str, seed: int, fold: int) -> bool:
    return (
        (args.model is None or model in args.model)
        and (args.seed is None or seed in args.seed)
        and (args.fold is None or fold in args.fold)
    )


def train(args: argparse.Namespace, experiment: str) -> None:
    """Train the runs of an experiment and score the test split of each."""
    base, experiments = load(args.dataset)
    spec = experiments[experiment]
    folder = run_folder(args.runs, args.dataset, experiment)
    (folder / "configs").mkdir(parents=True, exist_ok=True)
    done = finished_runs(folder)
    todo = [c for c in cells(base, spec) if c not in done and _selected(args, *c)]
    print(f"{args.dataset} {experiment}: {len(done)} runs finished, {len(todo)} to go")
    for i, (model, seed, fold) in enumerate(todo, 1):
        config = run_config(base, experiment, spec, model, seed, fold)
        _paths(config, args.dataset, args)
        _manifest(config)
        path = folder / "configs" / f"{model}-s{seed}-f{fold}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        print(f"--- {i}/{len(todo)}: {path.stem}", flush=True)
        out = _call([sys.executable, "-m", "medai.cli.train", str(path)])
        run_dir = Path(re.findall(r"^Run complete: (.+)$", out, re.MULTILINE)[-1])
        _call(
            [sys.executable, "-m", "medai.cli.evaluate", str(run_dir)]
            + ["--bootstrap", str(config["eval"]["bootstrap_n"])]
        )
        _record(folder, model, seed, fold, run_dir)


def evaluate(args: argparse.Namespace, experiment: str) -> None:
    """Extra evaluations: frame-order controls, kept epochs, validation split."""
    base, experiments = load(args.dataset)
    spec = experiments[experiment]
    folder = run_folder(args.runs, args.dataset, experiment)
    for (model, seed, fold), run_dir in finished_runs(folder).items():
        if not _selected(args, model, seed, fold):
            continue
        for e in evaluations(spec, model):
            if (run_dir / f"eval_{e['name']}" / "metrics.json").exists():
                continue
            print(f"--- {model}-s{seed}-f{fold}: {e['name']}", flush=True)
            command = [sys.executable, "-m", "medai.cli.evaluate", str(run_dir)]
            command += ["--name", e["name"], "--subset", e["subset"]]
            command += ["--bootstrap", str(base["eval"]["bootstrap_n"])]
            for key, value in e["options"].items():
                command += ["--option", f"{key}={yaml.safe_dump(value).split()[0]}"]
            if e["checkpoint"]:
                command += ["--checkpoint", e["checkpoint"]]
            _call(command)


def analysis_runs(args: argparse.Namespace, experiment: str, name: str) -> list[Path]:
    """Finished runs of the models that the analysis names; all must be there."""
    base, experiments = load(args.dataset)
    spec = yaml.safe_load(
        (CONFIGS / args.dataset / "analysis" / f"{name}.yaml").read_text()
    )
    wanted = {
        entry["model"] if isinstance(entry, dict) else entry
        for entry in (spec.get("models") or {"model": spec.get("model")}).values()
    }
    done = finished_runs(run_folder(args.runs, args.dataset, experiment))
    out, missing = [], []
    for model, seed, fold in cells(base, experiments[experiment]):
        if experiments[experiment]["models"][model]["model.name"] not in wanted:
            continue
        run_dir = done.get((model, seed, fold))
        (out if run_dir else missing).append(run_dir or f"{model}-s{seed}-f{fold}")
    if missing:
        raise SystemExit(
            f"{name}: {len(missing)} runs are missing, e.g. {missing[0]}; train first"
        )
    return out


def analyze(args: argparse.Namespace, experiment: str) -> None:
    """Every analysis of an experiment; the folder of a finished one is kept."""
    _, experiments = load(args.dataset)
    for name in experiments[experiment]["analyses"]:
        out = args.runs / args.dataset / "analysis" / name
        if (out / "summary.md").exists():
            print(f"{name}: finished ({out})")
            continue
        command = [sys.executable, str(ROOT / "scripts" / "analyze.py")]
        command += [str(CONFIGS / args.dataset / "analysis" / f"{name}.yaml")]
        command += [str(p) for p in analysis_runs(args, experiment, name)]
        command += ["--out", str(out)]
        if args.allow_dirty:
            command.append("--allow-dirty")
        if args.dataset == "synthetic":
            command.append("--allow-synthetic")
        _call(command)


def plan(args: argparse.Namespace, experiment: str) -> None:
    base, experiments = load(args.dataset)
    spec = experiments[experiment]
    grid = list(cells(base, spec))
    done = finished_runs(run_folder(args.runs, args.dataset, experiment))
    extra = sum(len(evaluations(spec, model)) for model, _, _ in grid)
    print(
        f"{experiment}: {len(grid)} runs ({', '.join(spec['models'])}; "
        f"{len(spec['seeds'])} seeds), {len(done)} finished; {extra} extra "
        f"evaluations; analyses: {', '.join(spec['analyses'])}"
    )


STEPS = {"plan": plan, "train": train, "evaluate": evaluate, "analyze": analyze}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=[*STEPS, "all"], help="all: every step in turn")
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("experiment", nargs="?", help="default: every experiment")
    parser.add_argument("--data-root", type=Path, help="folder of the dataset")
    parser.add_argument(
        "--runs", type=Path, default=ROOT / "runs", help="output folder"
    )
    parser.add_argument(
        "--model", nargs="+", help="train or evaluate only these models"
    )
    parser.add_argument("--seed", nargs="+", type=int, help="only these seeds")
    parser.add_argument("--fold", nargs="+", type=int, help="only these folds")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="accept uncommitted code; the outputs are marked",
    )
    args = parser.parse_args()
    args.runs = args.runs.resolve()
    _, experiments = load(args.dataset)
    if args.experiment is not None and args.experiment not in experiments:
        parser.error(f"unknown experiment; {args.dataset} has {', '.join(experiments)}")
    steps = ("train", "evaluate", "analyze") if args.step == "all" else (args.step,)
    for experiment in [args.experiment] if args.experiment else experiments:
        for step in steps:
            STEPS[step](args, experiment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
