"""Out-of-fold (OOF) prediction tables from repeated k-fold runs.

Grid: ``n_folds`` runs per seed for every model. The folds of one seed split the
patients without overlap; joining the fold test predictions of each (model, seed)
gives every patient exactly once.

Rejected before any computation (never silently repaired):

* a missing, extra or duplicated (model, seed, fold) in the grid;
* a ``predictions.csv`` hash that does not match the evaluation record
  (``metrics.json``), or an evaluated checkpoint that does not match the training
  record (``summary.json``);
* evaluation options other than the requested ones: ``eval/`` must have no options;
  an evaluation with options (``eval_<name>/``) is loaded only when requested and
  only if the recorded name and options are exactly the requested ones;
* a ``config.yaml`` hash that is missing from the training or evaluation record, or
  does not match it (the config changed after training);
* runs that differ in dataset, data version (content manifest), task identity
  (ontology, label file, cache, loop, exclusion, cohort, subgroups) or code; a run
  whose training and evaluation differ in data version or task identity;
* runs that differ in environment: hash of the installed distributions
  (``environment_sha256``), tracked package versions, lock file hashes or Python
  version (checked separately for training and evaluation);
* dirty or unreadable code; no environment hash record; no record or no commit SHA
  for a package that must be tracked (``required_repos``) (``allow_dirty`` is for
  development only);
* config differences other than seed, fold and ``model.name``;
* different splits between models for the same (seed, fold);
* a missing or duplicated patient in the OOF table.

Code is compared by the directory tree of each editable package (``tree_sha``): a
commit outside the package (e.g. to a document) changes the commit SHA but not the
code. Commit SHAs are also returned for the record.

The unit prior is computed for each fold from the ``train`` patients in the split
manifest of that fold (validation excluded). ``y_true`` and ``evaluable`` do not
depend on the model, so the training rows come from the OOF table of the same
replicate.
"""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from medai.reproducibility import sha256_file
from rwma import stats

__all__ = [
    "CvError",
    "CvRun",
    "Evaluation",
    "run_model_name",
    "load_run",
    "read_output",
    "check_grid",
    "check_consistency",
    "config_differences",
    "build_oof",
    "unit_prior_oof",
]

KEYS = ["patient_id", "study_id", "unit"]
#: distributions whose code must be recorded and committed in runs and analyses
REQUIRED_REPOS = ("rwma-frame-order",)
_ID_DTYPES = {"patient_id": str, "study_id": str, "unit": str}


class CvError(ValueError):
    """The run grid is not consistent enough to analyze."""


@dataclass(frozen=True)
class Evaluation:
    """An evaluation with options (medai ``evaluate_run(options=, name=)``).

    Its output is in ``<run>/eval_<name>/``; ``eval_name`` and ``eval_options`` in the
    ``provenance`` of ``metrics.json`` must equal these values exactly. Options are
    written as normalized by the task (e.g. including ``shuffle_seed: 0``).
    ``checkpoint`` (a saved epoch checkpoint, e.g. ``epoch_005``; None: ``best.pt``)
    and ``subset`` (``test`` or ``val``) must match the record written by medai.
    """

    name: str
    options: dict[str, Any]
    checkpoint: str | None = None
    subset: str = "test"

    @property
    def dirname(self) -> str:
        return f"eval_{self.name}"


@dataclass(frozen=True)
class CvRun:
    run_dir: Path
    model: str
    seed: int
    fold: int
    n_folds: int
    config: dict[str, Any]
    manifest: dict[str, Any]
    predictions: pd.DataFrame  # rows of the analyzed scheme
    run_context: dict[str, Any]
    eval_context: dict[str, Any]
    mlflow_run_id: str | None
    checkpoint_sha256: str
    predictions_sha256: str
    evaluation: str | None = None  # name of the evaluation with options; None: eval/
    split_recorded: bool = False  # was the split hash recorded at training
    eval_dir: Path | None = None  # evaluation directory that was read
    #: output hashes of the evaluation (metrics.json); extra outputs are read with them
    outputs_sha256: dict[str, str] | None = None
    checkpoint: str | None = None  # evaluated epoch checkpoint; None: best.pt

    @property
    def key(self) -> tuple[str, int, int]:
        return self.model, self.seed, self.fold


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CvError(f"{path} not found (run not finished or not evaluated)")
    return json.loads(path.read_text())


def run_model_name(run_dir: str | Path) -> str:
    """``model.name`` in the run's ``config.yaml`` (checks are in :func:`load_run`)."""
    path = Path(run_dir) / "config.yaml"
    if not path.is_file():
        raise CvError(f"{path} not found")
    name = ((yaml.safe_load(path.read_text()) or {}).get("model") or {}).get("name")
    if not isinstance(name, str):
        raise CvError(f"{path}: model.name is missing")
    return name


def load_run(
    run_dir: str | Path,
    scheme: str | None = None,
    evaluation: Evaluation | None = None,
) -> CvRun:
    """Load config, split, context and predictions of a run and check the hashes.

    Without ``scheme``, ``primary_scheme`` from the config is used.
    Without ``evaluation``, ``eval/`` is read and must have no options; with it,
    ``eval_<name>/`` is read and the recorded name and options must be the same.
    The evaluated checkpoint and subset must also match the record: the hash of an
    epoch checkpoint is compared with the one in ``epoch_checkpoints`` of
    ``summary.json``, and the predicted patients with that subset of the split
    (``test`` or ``val``).
    """
    run_dir = Path(run_dir)
    eval_dir = run_dir / ("eval" if evaluation is None else evaluation.dirname)
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.is_file():
        raise CvError(f"{cfg_path} not found")
    config = yaml.safe_load(cfg_path.read_text())
    if config.get("task") != "rwma":
        raise CvError(f"{run_dir}: not an rwma run (task={config.get('task')!r})")
    split = config["data"]["split"]
    if split.get("strategy") not in ("stratified_kfold", "kfold"):
        raise CvError(f"{run_dir}: not a k-fold split ({split.get('strategy')!r})")
    summary = _read_json(run_dir / "summary.json")
    metrics = _read_json(eval_dir / "metrics.json")
    prov = metrics.get("provenance")
    if not prov or "checkpoint_sha256" not in prov:
        raise CvError(f"{eval_dir}: the evaluation has no hash records")
    # no record means no options
    recorded = (prov.get("eval_name"), prov.get("eval_options") or {})
    wanted = (None, {}) if evaluation is None else (evaluation.name, evaluation.options)
    if recorded != wanted:
        raise CvError(
            f"{eval_dir}: evaluation name and options are {recorded}, expected {wanted}"
        )
    target = (
        (None, "test")
        if evaluation is None
        else (
            evaluation.checkpoint,
            evaluation.subset,
        )
    )
    got = (prov.get("checkpoint"), prov.get("subset", "test"))
    if got != target:
        raise CvError(
            f"{eval_dir}: evaluated checkpoint and subset are {got}, expected {target}"
        )
    if target[0] is None:
        trained = summary.get("best_checkpoint_sha256")
    else:
        trained = (summary.get("epoch_checkpoints") or {}).get(target[0])
    if prov["checkpoint_sha256"] != trained:
        raise CvError(
            f"{run_dir}: evaluated checkpoint does not match the training record"
        )
    if not summary.get("config_sha256") or not prov.get("config_sha256"):
        raise CvError(f"{run_dir}: no config hash in the training or evaluation record")
    if not sha256_file(cfg_path) == summary["config_sha256"] == prov["config_sha256"]:
        raise CvError(
            f"{cfg_path}: hash does not match the training (summary.json) or evaluation "
            "(metrics.json) record"
        )
    pred_path = eval_dir / "predictions.csv"
    pred_sha = sha256_file(pred_path)
    if pred_sha != prov.get("outputs_sha256", {}).get("predictions.csv"):
        raise CvError(
            f"{pred_path}: hash does not match the evaluation record (metrics.json)"
        )
    scheme = scheme or config["task_params"]["anatomy"]["primary_scheme"]
    preds = pd.read_csv(pred_path, dtype=_ID_DTYPES)
    preds = preds[preds["scheme"] == scheme].reset_index(drop=True)
    if preds.empty:
        raise CvError(f"{pred_path}: no rows for scheme {scheme!r}")
    split_path = run_dir / "split_manifest.json"
    manifest = _read_json(split_path)
    # A swap that leaves a valid split is rejected too. The split of a run without a
    # recorded hash cannot be compared with training; split_recorded is then False.
    split_sha = sha256_file(split_path)
    for stage, recorded_sha in (
        ("training (summary.json)", summary.get("split_manifest_sha256")),
        ("evaluation (metrics.json)", prov.get("split_manifest_sha256")),
    ):
        if recorded_sha is not None and recorded_sha != split_sha:
            raise CvError(
                f"{split_path}: hash does not match the {stage} record; the split was changed"
            )
    if set(preds["patient_id"]) != set(manifest[target[1]]):
        raise CvError(
            f"{run_dir}: predicted patients differ from the {target[1]} list of the split"
        )
    return CvRun(
        run_dir=run_dir,
        model=config["model"]["name"],
        seed=int(config["seed"]),
        fold=int(split["fold"]),
        n_folds=int(split["n_folds"]),
        config=config,
        manifest=manifest,
        predictions=preds,
        run_context=_read_json(run_dir / "run_context.json"),
        eval_context=_read_json(eval_dir / "eval_context.json"),
        mlflow_run_id=summary.get("mlflow_run_id"),
        checkpoint_sha256=prov["checkpoint_sha256"],
        predictions_sha256=pred_sha,
        evaluation=None if evaluation is None else evaluation.name,
        split_recorded=summary.get("split_manifest_sha256") is not None,
        eval_dir=eval_dir,
        outputs_sha256=dict(prov.get("outputs_sha256") or {}),
        checkpoint=target[0],
    )


def read_output(run: CvRun, filename: str, scheme: str | None = None) -> pd.DataFrame:
    """An extra output of the evaluation (e.g. ``logits.csv``, ``permutations.csv``).

    Its SHA-256 must match the record in ``metrics.json``. With ``scheme``, only the
    rows of that scheme are returned. The patients in the file must be the same as in
    the predictions.
    """
    if run.eval_dir is None or run.outputs_sha256 is None:
        raise CvError(f"{run.run_dir}: evaluation directory is unknown")
    path = run.eval_dir / filename
    if not path.is_file():
        raise CvError(f"{path} not found (the evaluation did not write this output)")
    if sha256_file(path) != run.outputs_sha256.get(filename):
        raise CvError(
            f"{path}: hash does not match the evaluation record (metrics.json)"
        )
    df = pd.read_csv(path, dtype=_ID_DTYPES)
    if scheme is not None:
        df = df[df["scheme"] == scheme].reset_index(drop=True)
    if set(df["patient_id"]) != set(run.predictions["patient_id"]):
        raise CvError(f"{path}: patients differ from those in the prediction file")
    return df


def check_grid(
    runs: list[CvRun], models: list[str], seeds: list[int], n_folds: int
) -> dict[tuple[str, int], list[CvRun]]:
    """The grid must be exactly ``models × seeds × fold 0..n_folds-1``."""
    by_key: dict[tuple[str, int, int], list[CvRun]] = defaultdict(list)
    for run in runs:
        by_key[run.key].append(run)
    duplicated = {
        k: [str(r.run_dir) for r in v] for k, v in by_key.items() if len(v) > 1
    }
    if duplicated:
        raise CvError(f"duplicated runs: {duplicated}")
    expected = {(m, s, f) for m in models for s in seeds for f in range(n_folds)}
    missing, extra = sorted(expected - set(by_key)), sorted(set(by_key) - expected)
    if missing or extra:
        raise CvError(
            f"grid has missing or extra runs: missing {missing}, extra {extra}"
        )
    wrong_k = sorted({r.n_folds for r in runs} - {n_folds})
    if wrong_k:
        raise CvError(f"expected {n_folds} folds, found: {wrong_k}")
    return {
        (m, s): [by_key[(m, s, f)][0] for f in range(n_folds)]
        for m in models
        for s in seeds
    }


def _normalized_config(
    config: dict[str, Any], model_params: bool = True
) -> dict[str, Any]:
    """Config without the fields that may vary across the grid. If ``model_params``
    is False, ``model.params`` is removed too (models with their own parameters)."""
    c = copy.deepcopy(config)
    for key in ("seed", "name", "output_dir"):
        c.pop(key, None)
    c["data"]["split"].pop("fold", None)
    c["model"].pop("name", None)
    if not model_params:
        c["model"].pop("params", None)
    return c


def config_differences(
    configs: dict[str, dict[str, Any]],
    models: dict[str, str],
    distinct: Collection[str] = (),
) -> list[str]:
    """Differences between configs that are not allowed (empty list: consistent).

    ``configs`` and ``models``: key (run or grid model) -> config and ``model.name``.
    Seed, fold, name and ``model.name`` may differ. ``model.params`` may differ from
    the others only for model names in ``distinct`` (e.g. a model with another
    encoder, which is not part of the controlled pair); it must still be the same in
    all configs of one model name. If ``distinct`` is empty, ``model.params`` must be
    the same in all configs.
    """

    def differing(keys: list[str], params: bool) -> bool:
        values = {
            json.dumps(_normalized_config(configs[k], params), sort_keys=True)
            for k in keys
        }
        return len(values) > 1

    keys = list(configs)
    distinct = set(distinct)
    if not distinct:
        return ["config (other than seed, fold and model.name)"] * differing(keys, True)
    problems = []
    if differing(keys, False):
        problems.append("config (other than seed, fold and model)")
    shared = [k for k in keys if models[k] not in distinct]
    if differing(shared, True):
        problems.append("shared-parameter config (other than seed, fold, model.name)")
    by_model: dict[str, set[str]] = defaultdict(set)
    for k in keys:
        params = (configs[k].get("model") or {}).get("params")
        by_model[models[k]].add(json.dumps(params, sort_keys=True))
    problems += [
        f"parameter set of model {m}" for m, v in sorted(by_model.items()) if len(v) > 1
    ]
    return problems


def _code_trees(context: dict[str, Any]) -> dict[str, str | None]:
    return {n: r.get("tree_sha") for n, r in context.get("editable_repos", {}).items()}


def _environment(context: dict[str, Any]) -> dict[str, Any]:
    """Environment identity: installed distributions hash, packages, lock files."""
    return {
        key: context.get(key)
        for key in ("environment_sha256", "python", "packages", "lock_files")
    }


def _data_version(context: dict[str, Any]) -> str | None:
    return (context.get("data") or {}).get("manifest_sha256")


def _task_identity(context: dict[str, Any]) -> dict[str, Any] | None:
    return context.get("task")


def check_consistency(
    runs: list[CvRun],
    require_data_manifest: bool = True,
    allow_dirty: bool = False,
    required_repos: Sequence[str] = (),
    distinct_params: Collection[str] = (),
) -> dict[str, Any]:
    """Check that the runs share one data, code and task definition; return them.

    ``required_repos``: editable packages that must appear in the training and
    evaluation records with a commit SHA. This keeps the code check from passing on
    an empty set when the record is empty (e.g. packages not installed as editable).
    ``distinct_params``: model names whose ``model.params`` may differ from the others
    (see ``config_differences``).
    """
    ref = runs[0]
    problems: list[str] = []

    def same(label: str, get) -> Any:
        values = {json.dumps(get(r), sort_keys=True) for r in runs}
        if len(values) > 1:
            problems.append(f"{label} differs between runs ({len(values)} values)")
        return get(ref)

    def train_eval(label: str, get) -> None:
        """Training and evaluation context of every run must carry the same identity."""
        bad = sorted(
            r.run_dir.name for r in runs if get(r.run_context) != get(r.eval_context)
        )
        if bad:
            problems.append(
                f"{label} differs between training and evaluation: {bad[:5]}"
            )

    dataset = same("dataset", lambda r: r.config["data"]["dataset"])
    data = same("data version", lambda r: _data_version(r.run_context))
    train_eval("data version", _data_version)
    if require_data_manifest and not all(
        _data_version(ctx) for r in runs for ctx in (r.run_context, r.eval_context)
    ):
        problems.append("no content manifest record (data.content_manifest)")
    task = same(
        "task identity (ontology, label file, cache, loop, exclusion, cohort, "
        "subgroups)",
        lambda r: _task_identity(r.run_context),
    )
    train_eval("task identity", _task_identity)
    if not task:
        problems.append("task identity is not recorded")
    if distinct_params:
        problems += [
            f"{label} differs between runs"
            for label in config_differences(
                {i: r.config for i, r in enumerate(runs)},
                {i: r.model for i, r in enumerate(runs)},
                distinct_params,
            )
        ]
    else:
        same(
            "config (other than seed, fold and model.name)",
            lambda r: _normalized_config(r.config),
        )
    train_code = same("training code", lambda r: _code_trees(r.run_context))
    eval_code = same("evaluation code", lambda r: _code_trees(r.eval_context))
    train_env = same("training environment", lambda r: _environment(r.run_context))
    eval_env = same("evaluation environment", lambda r: _environment(r.eval_context))
    commits: dict[str, set[str]] = defaultdict(set)
    for r in runs:
        for ctx in (r.run_context, r.eval_context):
            for name, repo in ctx.get("editable_repos", {}).items():
                if repo.get("git_sha"):
                    commits[name].add(repo["git_sha"])
    if not allow_dirty:
        dirty = sorted(
            {
                f"{r.run_dir.name}:{name}"
                for r in runs
                for ctx in (r.run_context, r.eval_context)
                for name, repo in ctx.get("editable_repos", {}).items()
                if repo.get("dirty") is not False or not repo.get("tree_sha")
            }
        )
        if dirty:
            problems.append(f"dirty or unreadable code: {dirty[:5]}")
        if not (train_env["environment_sha256"] and eval_env["environment_sha256"]):
            problems.append("no environment hash record (environment_sha256)")
        unrecorded = sorted(
            {
                f"{r.run_dir.name}:{name}"
                for r in runs
                for ctx in (r.run_context, r.eval_context)
                for name in required_repos
                if not (ctx.get("editable_repos", {}).get(name) or {}).get("git_sha")
            }
        )
        if unrecorded:
            problems.append(f"no code record or commit SHA: {unrecorded[:5]}")

    splits: dict[tuple[int, int], set[str]] = defaultdict(set)
    for r in runs:
        m = r.manifest
        splits[(r.seed, r.fold)].add(
            json.dumps([m["train"], m["val"], m["test"]], sort_keys=True)
        )
    differing = sorted(k for k, v in splits.items() if len(v) > 1)
    if differing:
        problems.append(
            f"split differs between models for the same (seed, fold): {differing}"
        )
    if problems:
        raise CvError("; ".join(problems))
    return {
        "dataset": dataset,
        "data_version": data,
        "task": task,
        "train_code_trees": train_code,
        "eval_code_trees": eval_code,
        "commits": {name: sorted(shas) for name, shas in sorted(commits.items())},
        "train_environment": train_env,
        "eval_environment": eval_env,
    }


def build_oof(runs: list[CvRun]) -> pd.DataFrame:
    """Join the fold test predictions of one (model, seed), each patient exactly once."""
    universe = {
        tuple(sorted(r.manifest["train"] + r.manifest["val"] + r.manifest["test"]))
        for r in runs
    }
    if len(universe) != 1:
        raise CvError("the folds have different patient sets")
    patients = set(next(iter(universe)))
    seen: dict[str, int] = {}
    for r in runs:
        for p in r.manifest["test"]:
            if p in seen:
                raise CvError(
                    f"{p} is in the test set of both fold {seen[p]} and fold {r.fold}"
                )
            seen[p] = r.fold
    if set(seen) != patients:
        raise CvError(
            f"patients missing from the OOF table: {sorted(patients - set(seen))[:5]}"
        )
    oof = pd.concat(
        [r.predictions.assign(seed=r.seed, fold=r.fold) for r in runs],
        ignore_index=True,
    )
    if oof.duplicated(KEYS).any():
        raise CvError("duplicated (patient, study, unit) rows in the OOF table")
    return oof.sort_values(KEYS).reset_index(drop=True)


def unit_prior_oof(runs: list[CvRun], oof: pd.DataFrame) -> pd.DataFrame:
    """Add to each fold's test rows the unit prior from its ``train`` subset."""
    parts = []
    for r in runs:
        train = oof[oof["patient_id"].isin(set(r.manifest["train"]))]
        test = oof[oof["fold"] == r.fold]
        parts.append(stats.unit_prior_baseline(train, test))
    base = pd.concat(parts, ignore_index=True)
    keep = [*KEYS, "y_true", "y_pred", "p_abnormal", "evaluable", "seed", "fold"]
    return base[keep].sort_values(KEYS).reset_index(drop=True)
