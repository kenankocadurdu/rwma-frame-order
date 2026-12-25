"""Thin experiment-tracking wrapper around MLflow with a no-op fallback."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any

from medai.config import TrackingConfig

__all__ = ["Tracker"]

logger = logging.getLogger("medai.tracking")


class Tracker:
    """Logs params/metrics to MLflow, or does nothing when disabled."""

    def __init__(
        self, cfg: TrackingConfig, run_name: str, resume_run_id: str | None = None
    ) -> None:
        self.enabled = cfg.backend == "mlflow"
        self.run_name = run_name
        self._resume_run_id = resume_run_id
        self._mlflow = None
        if self.enabled:
            import mlflow
            from mlflow.tracking import MlflowClient

            self._mlflow = mlflow
            if cfg.mlflow_uri:
                mlflow.set_tracking_uri(cfg.mlflow_uri)
            # An experiment soft-deleted in the MLflow UI keeps its name reserved,
            # so set_experiment would crash on the next run with that name. Restore
            # it instead so re-running an experiment never fails.
            existing = MlflowClient().get_experiment_by_name(cfg.experiment)
            if existing is not None and existing.lifecycle_stage == "deleted":
                MlflowClient().restore_experiment(existing.experiment_id)
                logger.info(
                    "Restored soft-deleted MLflow experiment %r.", cfg.experiment
                )
            mlflow.set_experiment(cfg.experiment)

    @contextmanager
    def run(self):
        if not self.enabled:
            yield self
            return
        # Resume the training run when given an id, so evaluation artifacts land
        # in the same run; otherwise start a fresh named run.
        if self._resume_run_id:
            ctx = self._mlflow.start_run(run_id=self._resume_run_id)
        else:
            ctx = self._mlflow.start_run(run_name=self.run_name)
        with ctx:
            yield self

    @property
    def run_id(self) -> str | None:
        """The active MLflow run id, or None when tracking is disabled/inactive."""
        if not self.enabled:
            return None
        active = self._mlflow.active_run()
        return active.info.run_id if active is not None else None

    def log_params(self, params: dict[str, Any]) -> None:
        if self.enabled:
            # MLflow params must be scalars; stringify everything else.
            flat = {
                k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                for k, v in params.items()
            }
            self._mlflow.log_params(flat)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if self.enabled:
            self._mlflow.log_metrics(
                {k: float(v) for k, v in metrics.items()}, step=step
            )

    def log_artifact(self, path: str) -> None:
        if self.enabled:
            self._mlflow.log_artifact(path)

    def log_artifacts(self, local_dir: str, artifact_path: str | None = None) -> None:
        if self.enabled:
            self._mlflow.log_artifacts(local_dir, artifact_path)

    def log_model(self, model: Any, artifact_path: str) -> None:
        if self.enabled:
            import inspect

            import mlflow.pytorch

            kwargs = {}
            if (
                "serialization_format"
                in inspect.signature(mlflow.pytorch.log_model).parameters
            ):
                # MLflow 3 defaults to the traced 'pt2' format, which needs an
                # example input; models with dict inputs cannot provide a plain
                # tensor, so keep the eager (pickled) format.
                kwargs["serialization_format"] = "pickle"
            mlflow.pytorch.log_model(model, artifact_path, **kwargs)

    def log_image(self, image: Any, artifact_file: str) -> None:
        if self.enabled:
            self._mlflow.log_image(image, artifact_file)
