"""Evaluate a finished run on its held-out test set.

Reloads the run's config, split manifest and best checkpoint, rebuilds the
run's task and lets it score the test subjects (metrics, per-sample tables,
predictions). The result is written to ``<run_dir>/eval/metrics.json`` and
logged into the training run's MLflow record.

Evaluation is audited like training: ``tracking.require_clean`` refuses dirty
code, the data is checked against ``data.content_manifest``, the environment is
written to ``eval/eval_context.json``, and ``metrics.json`` records the SHA-256
of the config, the checkpoint and every output file. A config or checkpoint
that differs from the hash in ``summary.json`` is refused; runs trained before
a hash was recorded are evaluated without that check. The same checkpoint
evaluated twice gives byte-identical ``metrics.json`` and outputs, also from a
moved run directory (nothing time- or path-dependent goes into them).

Each evaluation writes into a fresh directory that replaces ``eval/`` only when
it has finished: files left by an earlier evaluation are never hashed as
outputs, and an evaluation that raises leaves the previous ``eval/`` as it was.
A process killed outright (SIGKILL) between the two renames of the replacement
leaves no ``eval/``: analyses refuse such a run until it is evaluated again. The
temporary directories of killed evaluations are removed by the next one.

Re-evaluating logs into the same MLflow run: its ``eval/`` artifacts gain the
new files, but files the new evaluation no longer writes are not deleted there.
The run directory and the hashes in ``metrics.json`` are the record to audit.

An evaluation with options (evaluation-time settings the task validates, e.g. a
frame-order control; never ``task_params``) needs a name and goes to
``eval_<name>/`` instead, through the same temporary-directory replacement;
``eval/`` is not touched. ``metrics.json`` records the options, the name and
``n_boot`` under ``provenance``; ``eval/`` always has ``eval_name: null`` and
``eval_options: {}``. In MLflow its files go under ``eval_<name>`` and its
metrics are named ``test_<name>_*``, so the plain ``test_*`` metrics are never
overwritten.

Two settings belong to the evaluator itself, not to the task, and also need a
name: ``checkpoint`` scores a kept epoch checkpoint (``train.checkpoint_epochs``;
e.g. ``epoch_005``) instead of ``best.pt``, refused unless ``summary.json``
records it with the same SHA-256; ``subset: val`` scores the validation subjects
of the split instead of the test subjects (the task receives them in place of the
test refs). ``provenance`` records ``checkpoint`` and ``subset`` only when they
are not the defaults, so a default evaluation writes the same ``metrics.json`` as
before; ``checkpoint_sha256`` is always the hash of the scored checkpoint. In
MLflow the metrics of a validation-subset evaluation are named ``val_<name>_*``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import torch
import yaml

from medai.config import ExperimentConfig
from medai.data.content_manifest import data_provenance
from medai.plugins import load_plugins
from medai.reproducibility import (
    capture_run_context,
    editable_repos,
    require_clean,
    seed_everything,
    sha256_file,
)
from medai.splits import SplitManifest, partition_refs, validate_manifest
from medai.stats import bootstrap_ci
from medai.tasks import build_task
from medai.train.experiment import resolve_device
from medai.train.tracking import Tracker
from medai.train.trainer import CHECKPOINT_DIR

__all__ = ["EVAL_SUBSETS", "evaluate_run", "bootstrap_ci", "load_run_config"]

logger = logging.getLogger("medai.evaluate")

# Written by the evaluator itself; not part of the hashed task outputs.
_OWN_FILES = frozenset({"metrics.json", "eval_context.json"})
# Name of an evaluation with options; its outputs go to ``eval_<name>/``.
_NAME = r"[a-z0-9][a-z0-9_-]{0,63}"
#: Split subsets an evaluation can score; the first is the default.
EVAL_SUBSETS = ("test", "val")
# Temporary directories of an evaluation: ``.<out>.tmp-<pid>-<hex>`` while it
# runs, ``.<out>.old-<pid>-<hex>`` for the ``<out>/`` it is replacing, where
# ``<out>`` is ``eval`` or ``eval_<name>``.
_WORK_DIR = re.compile(rf"\.eval(?:_{_NAME})?\.(?:tmp|old)-(\d+)-[0-9a-f]{{32}}")


def load_run_config(run_dir: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load((Path(run_dir) / "config.yaml").read_text())
    return ExperimentConfig.from_dict(raw)


def _summary(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _unchanged(path: Path, recorded: str | None) -> str:
    """SHA-256 of ``path``; raises if ``summary.json`` recorded a different one."""
    sha = sha256_file(path)
    if recorded is not None and recorded != sha:
        raise RuntimeError(
            f"{path} changed after training: SHA-256 {sha} "
            f"!= {recorded} in summary.json"
        )
    return sha


def _output_hashes(out_dir: Path) -> dict[str, str]:
    """SHA-256 of every file the task wrote into ``out_dir``, by relative path."""
    hashes = {}
    for path in sorted(out_dir.rglob("*")):
        rel = path.relative_to(out_dir).as_posix()
        if path.is_file() and rel not in _OWN_FILES:
            hashes[rel] = sha256_file(path)
    return hashes


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by someone else
        return True
    return True


def _remove_leftovers(run_dir: Path) -> None:
    """Remove the temporary directories of evaluations whose process is gone.

    Nothing reads them (analyses use ``eval/`` and ``eval_<name>/`` only);
    directories of a process that is still running are kept.
    """
    for path in sorted(run_dir.glob(".eval*")):
        match = _WORK_DIR.fullmatch(path.name)
        if match is None or not path.is_dir() or _alive(int(match[1])):
            continue
        logger.warning("removing leftover of an interrupted evaluation: %s", path)
        shutil.rmtree(path)


def _replace_dir(new: Path, dst: Path) -> None:
    """Move ``new`` to ``dst``; an existing ``dst`` is moved aside, then removed."""
    old = None
    if dst.exists():
        old = dst.with_name(f".{dst.name}.old-{os.getpid()}-{uuid.uuid4().hex}")
        os.replace(dst, old)
    os.replace(new, dst)
    if old is not None:
        shutil.rmtree(old)


def _resolve_training_run_id(cfg: ExperimentConfig, run_dir: Path) -> str | None:
    """Find the training run's MLflow id so eval logs into the same run.

    Prefer the id recorded in ``summary.json``; otherwise look the run up by its
    name (``<name>-<timestamp>``) for runs trained before that id was stored.
    """
    run_id = _summary(run_dir).get("mlflow_run_id")
    if run_id:
        return run_id
    if cfg.tracking.backend != "mlflow":
        return None
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        if cfg.tracking.mlflow_uri:
            mlflow.set_tracking_uri(cfg.tracking.mlflow_uri)
        client = MlflowClient()
        exp = client.get_experiment_by_name(cfg.tracking.experiment)
        if exp is None:
            return None
        found = client.search_runs(
            [exp.experiment_id],
            filter_string=f"tags.mlflow.runName = '{cfg.name}-{run_dir.name}'",
            max_results=1,
            order_by=["attributes.start_time DESC"],
        )
        return found[0].info.run_id if found else None
    except Exception:
        return None


def _numeric(values: dict[str, Any]) -> dict[str, float]:
    """Finite scalar metrics only (MLflow rejects None / NaN / nested values)."""
    out: dict[str, float] = {}
    for k, v in values.items():
        if isinstance(v, bool) or not isinstance(v, int | float):
            continue
        if math.isfinite(v):
            out[k] = float(v)
    return out


def _checkpoint(
    run_dir: Path, summary: dict[str, Any], name: str | None
) -> tuple[Path, str | None]:
    """Path of the scored checkpoint and its SHA-256 recorded at training.

    ``None`` is ``best.pt`` (hash may be missing for runs trained before it was
    recorded); a kept epoch checkpoint must be recorded in ``summary.json``.
    """
    if name is None:
        return run_dir / "best.pt", summary.get("best_checkpoint_sha256")
    kept = summary.get("epoch_checkpoints") or {}
    if name not in kept:
        raise ValueError(
            f"checkpoint {name!r} is not a kept epoch checkpoint of {run_dir} "
            f"(summary.json records {sorted(kept)})"
        )
    return run_dir / CHECKPOINT_DIR / f"{name}.pt", kept[name]


@torch.no_grad()
def evaluate_run(
    run_dir: str | Path,
    n_boot: int | None = None,
    options: dict[str, Any] | None = None,
    name: str | None = None,
    checkpoint: str | None = None,
    subset: str = "test",
) -> dict[str, Any]:
    """Evaluate a checkpoint of ``run_dir`` on a subset of its split.

    By default the best checkpoint on the test subset, written to ``eval/``.
    Evaluation-time ``options`` (validated by the task before anything is read),
    a kept epoch ``checkpoint`` (e.g. ``epoch_005``) or ``subset="val"`` need a
    ``name`` and go to ``eval_<name>/``; a name without any of them is refused.
    """
    run_dir = Path(run_dir)
    options = dict(options or {})
    if subset not in EVAL_SUBSETS:
        raise ValueError(f"subset must be one of {list(EVAL_SUBSETS)}, got {subset!r}")
    special = bool(options) or checkpoint is not None or subset != EVAL_SUBSETS[0]
    if special != (name is not None):
        raise ValueError(
            "an evaluation with options, a kept checkpoint or another subset needs "
            "a name, and only such an evaluation has one (options "
            f"{sorted(options)}, checkpoint {checkpoint!r}, subset {subset!r}, "
            f"name {name!r})"
        )
    if name is not None and not re.fullmatch(_NAME, name):
        raise ValueError(f"evaluation name {name!r} must match {_NAME}")
    out_name = "eval" if name is None else f"eval_{name}"
    summary = _summary(run_dir)
    checkpoint_path, checkpoint_recorded = _checkpoint(run_dir, summary, checkpoint)
    config_sha = _unchanged(run_dir / "config.yaml", summary.get("config_sha256"))
    cfg = load_run_config(run_dir)
    load_plugins(cfg.plugins)
    task = build_task(cfg)
    task.set_eval_options(options)
    if cfg.tracking.require_clean:
        require_clean(editable_repos())
    data_check = data_provenance(cfg.data)
    seed_everything(cfg.seed)  # no dependence on leftover RNG / cuDNN state
    device = resolve_device(cfg.train.device)
    n_boot = cfg.eval.bootstrap_n if n_boot is None else n_boot

    refs, loader = task.build_data()
    # The training-time split, not merely a valid one (runs trained before its hash
    # was recorded are evaluated unchecked; the hash is recorded either way).
    split_sha = _unchanged(
        run_dir / "split_manifest.json", summary.get("split_manifest_sha256")
    )
    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    # The data must still match the training-time split (no silent shrinkage).
    validate_manifest(
        manifest,
        [ref.subject_id for ref in refs],
        cfg.data.dataset,
        allow_unassigned=cfg.data.split.allow_unassigned,
    )
    test_refs = partition_refs(refs, manifest)[subset]
    if not test_refs:
        raise ValueError(f"{run_dir}: the {subset!r} subset of the split is empty")

    checkpoint_sha = _unchanged(checkpoint_path, checkpoint_recorded)
    model = task.build_model()
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.to(device).eval()

    out_dir = run_dir / out_name
    _remove_leftovers(run_dir)
    tmp_dir = run_dir / f".{out_name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    tmp_dir.mkdir()
    try:
        (tmp_dir / "eval_context.json").write_text(
            json.dumps(
                capture_run_context(
                    cfg.seed,
                    lock_files=cfg.tracking.lock_files,
                    data=data_check,
                    task=task.provenance(),
                ),
                indent=2,
            )
        )
        result = task.evaluate(model, test_refs, loader, tmp_dir, device, n_boot)
        provenance = {
            "config_sha256": config_sha,
            "checkpoint_sha256": checkpoint_sha,
            "split_manifest_sha256": split_sha,
            "outputs_sha256": _output_hashes(tmp_dir),
            "n_boot": n_boot,
            "eval_name": name,
            "eval_options": task.eval_options,
        }
        # recorded only when not the default: eval/ keeps its earlier metrics.json
        if checkpoint is not None:
            provenance["checkpoint"] = checkpoint
        if subset != EVAL_SUBSETS[0]:
            provenance["subset"] = subset
        metrics = {**result, "provenance": provenance}
        (tmp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    _replace_dir(tmp_dir, out_dir)

    # Log test metrics + evaluation artifacts to MLflow. Resume the training
    # run so eval artifacts land in the same run, under "eval/" (or
    # "eval_<name>/"); fall back to a fresh run if the training run can't be
    # located. A named evaluation never overwrites the test_* metrics.
    prefix = "test_" if name is None else f"{subset}_{name}_"
    tracker = Tracker(
        cfg.tracking,
        run_name=f"{cfg.name}-{out_name}-{run_dir.name}",
        resume_run_id=_resolve_training_run_id(cfg, run_dir),
    )
    with tracker.run():
        tracker.log_metrics(
            {f"{prefix}{k}": v for k, v in _numeric(metrics["overall"]).items()}
        )
        tracker.log_artifacts(str(out_dir), artifact_path=out_name)

    return metrics
