"""Orchestrates a full experiment: data -> split -> train -> persist."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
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
from medai.splits import build_manifest, partition_refs, validate_manifest
from medai.tasks import build_task
from medai.train.tracking import Tracker
from medai.train.trainer import CHECKPOINT_DIR, Trainer, _build_optimizer

__all__ = ["resolve_device", "run_experiment"]

logger = logging.getLogger("medai.experiment")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _setup_run_logging(run_dir: Path) -> None:
    """Route ``medai`` log records to both stdout and ``run_dir/train.log``.

    Idempotent across runs in one process: handlers we added before are dropped
    and re-pointed at the current run directory.
    """
    medai_logger = logging.getLogger("medai")
    medai_logger.setLevel(logging.INFO)
    medai_logger.propagate = False
    for handler in list(medai_logger.handlers):
        if getattr(handler, "_medai_run_handler", False):
            medai_logger.removeHandler(handler)
            handler.close()
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(run_dir / "train.log"),
    ):
        handler.setFormatter(fmt)
        handler._medai_run_handler = True
        medai_logger.addHandler(handler)


def _rename_log_with_run_id(run_dir: Path, run_id: str) -> Path:
    """Rename the run's ``train.log`` to ``train_<run_id>.log`` (unique per MLflow
    run) and re-point the file handler so subsequent records keep appending."""
    medai_logger = logging.getLogger("medai")
    target = run_dir / f"train_{run_id}.log"
    for handler in list(medai_logger.handlers):
        if getattr(handler, "_medai_run_handler", False) and isinstance(
            handler, logging.FileHandler
        ):
            old = Path(handler.baseFilename)
            fmt = handler.formatter
            handler.close()
            medai_logger.removeHandler(handler)
            if old.exists():
                old.rename(target)
            new_handler = logging.FileHandler(target)  # mode 'a' -> append
            new_handler.setFormatter(fmt)
            new_handler._medai_run_handler = True
            medai_logger.addHandler(new_handler)
    return target


def _flatten_params(data: dict, prefix: str = "") -> dict:
    """Flatten a nested config dict into dotted scalar params for MLflow."""
    flat: dict = {}
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten_params(value, f"{dotted}."))
        else:
            flat[dotted] = value
    return flat


def _make_run_dir(cfg: ExperimentConfig) -> Path:
    """A fresh directory per run; runs started in the same second get a suffix
    instead of sharing (and overwriting) one directory."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parent = Path(cfg.output_dir) / cfg.name
    parent.mkdir(parents=True, exist_ok=True)
    for i in range(1000):
        run_dir = parent / (stamp if i == 0 else f"{stamp}-{i}")
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            continue
    raise RuntimeError(f"could not create a unique run directory under {parent}")


def run_experiment(cfg: ExperimentConfig) -> Path:
    """Run one experiment end-to-end and return its run directory."""
    load_plugins(cfg.plugins)
    task = build_task(cfg)  # validates task_params before any data is read
    if cfg.tracking.require_clean:
        require_clean(editable_repos())
    data_check = data_provenance(cfg.data)  # refuses data that left its manifest
    seed_everything(cfg.seed)
    device = resolve_device(cfg.train.device)
    run_dir = _make_run_dir(cfg)
    _setup_run_logging(run_dir)
    logger.info(
        "Run %s | task=%s model=%s dataset=%s device=%s epochs=%d",
        run_dir.name,
        cfg.task,
        cfg.model.name,
        cfg.data.dataset,
        device,
        cfg.train.epochs,
    )

    # Data + leak-free, reproducible, validated split.
    refs, loader = task.build_data()
    subjects = [ref.subject_id for ref in refs]
    manifest = build_manifest(
        cfg.data, subjects, cfg.seed, strata=task.subject_strata(refs)
    )
    split_counts = validate_manifest(
        manifest,
        subjects,
        cfg.data.dataset,
        allow_unassigned=cfg.data.split.allow_unassigned,
    )
    manifest.save(run_dir / "split_manifest.json")
    split_sha = sha256_file(run_dir / "split_manifest.json")  # evaluation refuses swaps
    refs_by_subset = partition_refs(refs, manifest)
    dataloaders = task.build_dataloaders(refs_by_subset, loader)
    logger.info(
        "splits: train=%d val=%d test=%d unassigned=%d",
        *(split_counts[k] for k in ("train", "val", "test", "unassigned")),
    )

    # Model / loss / optimiser.
    model = task.build_model()
    loss_fn = task.build_loss(refs_by_subset["train"], loader)
    optimizer = _build_optimizer(
        cfg.train.optimizer, model.parameters(), cfg.train.lr, cfg.train.weight_decay
    )

    # Persist the full run context up front (auditable, reproducible).
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    config_sha = sha256_file(run_dir / "config.yaml")  # evaluation refuses edits
    (run_dir / "run_context.json").write_text(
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

    trainer = Trainer(
        model=model,
        task=task,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        amp=cfg.train.amp,
        monitor=cfg.train.monitor,
        monitor_mode=cfg.train.monitor_mode,
        grad_accum_steps=cfg.train.grad_accum_steps,
    )

    # Every config field (incl. model.params.*, train.early_stopping_patience,
    # optimizer, eval.*, split.*) is logged to MLflow as a flat param up front.
    all_params = _flatten_params(cfg.to_dict())
    all_params.update({f"n_{k}": v for k, v in split_counts.items()})

    tracker = Tracker(cfg.tracking, run_name=f"{cfg.name}-{run_dir.name}")
    with tracker.run():
        run_id = tracker.run_id
        if run_id:
            log_path = _rename_log_with_run_id(run_dir, run_id)
            logger.info("MLflow run_id=%s | log file: %s", run_id, log_path.name)
        logger.info(
            "config (%d params -> MLflow):\n%s",
            len(all_params),
            yaml.safe_dump(cfg.to_dict(), sort_keys=False).rstrip(),
        )
        tracker.log_params(all_params)
        result = trainer.fit(
            train_loader=dataloaders.get("train"),
            val_loader=dataloaders.get("val"),
            epochs=cfg.train.epochs,
            run_dir=run_dir,
            early_stopping_patience=cfg.train.early_stopping_patience,
            val_interval=cfg.train.val_interval,
            tracker=tracker,
            checkpoint_epochs=cfg.train.checkpoint_epoch_list(),
        )

        # History + summary, in the SAME MLflow run as params/metrics/model.
        pd.DataFrame(result.history).to_csv(run_dir / "history.csv", index=False)
        history = result.history
        peak_mem = [r["peak_mem_mb"] for r in history if "peak_mem_mb" in r]
        summary = {
            "name": cfg.name,
            "run_dir": str(run_dir),
            "task": cfg.task,
            "model": cfg.model.name,
            "dataset": cfg.data.dataset,
            "best_metric": result.best_metric,
            "best_epoch": result.best_epoch,
            "best_selection": result.best_selection,
            "best_checkpoint_sha256": sha256_file(run_dir / "best.pt"),
            "config_sha256": config_sha,
            "split_manifest_sha256": split_sha,
            "monitor": cfg.train.monitor,
            "splits": split_counts,
            "device": str(device),
            "epochs_run": len(history),
            "mean_epoch_time_s": (
                sum(r["epoch_time_s"] for r in history) / len(history)
                if history
                else None
            ),
            "peak_mem_mb": max(peak_mem) if peak_mem else None,
            "skipped_batches": sum(int(r.get("skipped_batches", 0)) for r in history),
            "mlflow_run_id": run_id,
        }
        if cfg.train.checkpoint_epochs is not None:
            # kept epoch checkpoints by name; evaluation refuses a changed one
            summary["epoch_checkpoints"] = {
                p.stem: sha256_file(p)
                for p in sorted((run_dir / CHECKPOINT_DIR).glob("epoch_*.pt"))
            }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

        # Best model: MLflow Model Registry + task-specific post-training hook.
        best_model = task.build_model()
        best_model.load_state_dict(
            torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        )
        if cfg.tracking.log_model:
            tracker.log_model(best_model, "best_model")
        task.after_fit(best_model, dataloaders, tracker, run_dir)

        # Log all local outputs (config, splits, history, summary, weights)
        _log_run_artifacts(tracker, run_dir)

    return run_dir


def _log_run_artifacts(tracker: Tracker, run_dir: Path) -> None:
    """Every local output of the run, except the kept epoch checkpoints: they can
    be many and large; the run directory and their hashes in ``summary.json`` are
    their record. A run without them is logged as one directory, as before."""
    if not (run_dir / CHECKPOINT_DIR).is_dir():
        tracker.log_artifacts(str(run_dir))
        return
    for path in sorted(run_dir.iterdir()):
        if path.name == CHECKPOINT_DIR:
            continue
        if path.is_dir():
            tracker.log_artifacts(str(path), artifact_path=path.name)
        else:
            tracker.log_artifact(str(path))
