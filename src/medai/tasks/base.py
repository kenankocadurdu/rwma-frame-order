"""The :class:`Task` interface: everything that differs between problem types.

The engine (splitting, the epoch loop, AMP, checkpointing, early stopping,
tracking, run directories) is task-agnostic. A task supplies the
parts that depend on what a sample and a prediction look like:

* data: dataloaders (and optional subject strata for stratified splits)
* model and loss construction
* one training step: batch -> inputs/targets, forward, loss
* validation metrics (one of them is the checkpoint monitor)
* test-time evaluation

Within one task and data protocol, a new architecture only needs a model
registry entry and a config; the trainer and the task's statistics stay as they
are.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from medai.data import build_dataset
from medai.data.base import Loader, SampleRef

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from medai.config import ExperimentConfig
    from medai.train.tracking import Tracker

__all__ = ["Task"]


class Task(ABC):
    """Base class for a registered task. Subclasses validate ``cfg.task_params``
    in ``__init__`` so a bad config fails before any data is touched."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        #: evaluation-time options, set by :meth:`set_eval_options`
        self.eval_options: dict[str, Any] = {}

    # ------------------------------------------------------------------ data
    def build_data(self) -> tuple[list[SampleRef], Loader]:
        """Un-split sample refs + loader for ``cfg.data`` (one dataset)."""
        return build_dataset(self.cfg.data)

    def subject_strata(self, refs: list[SampleRef]) -> dict[str, str] | None:
        """Subject -> stratum for stratified splitting (None: not supported)."""
        return None

    def provenance(self) -> dict[str, Any]:
        """Task-specific identities recorded in the run context (e.g. cache key,
        label-file and ontology hashes). Called after :meth:`build_data`."""
        return {}

    @abstractmethod
    def build_dataloaders(
        self, refs_by_subset: dict[str, list[SampleRef]], loader: Loader
    ) -> dict[str, DataLoader]:
        """DataLoaders keyed by subset name (``train``/``val``/``test``)."""

    # ------------------------------------------------------- model and loss
    @abstractmethod
    def build_model(self) -> nn.Module:
        """A freshly initialised model for this task and config."""

    @abstractmethod
    def build_loss(self, train_refs: list[SampleRef], loader: Loader) -> nn.Module:
        """The training loss. Anything fitted to data (e.g. class weights) may
        only use ``train_refs``."""

    # --------------------------------------------------------- training step
    @abstractmethod
    def prepare_batch(self, batch: Any, device: torch.device) -> tuple[Any, Any, int]:
        """Move a collated batch to ``device``: ``(inputs, targets, n_samples)``."""

    def forward(self, model: nn.Module, inputs: Any) -> Any:
        return model(inputs)

    @abstractmethod
    def compute_loss(
        self, loss_fn: nn.Module, outputs: Any, targets: Any
    ) -> torch.Tensor | None:
        """Scalar loss, or ``None`` when the batch has nothing to supervise (the
        trainer then skips the step and counts it)."""

    @abstractmethod
    def validate(
        self, model: nn.Module, loader: DataLoader, device: torch.device
    ) -> dict[str, float]:
        """Validation metrics; keys are logged and one is the monitor."""

    def after_fit(  # noqa: B027  (optional hook, not abstract)
        self,
        model: nn.Module,
        dataloaders: dict[str, DataLoader],
        tracker: Tracker,
        run_dir: Path,
    ) -> None:
        """Optional hook with the best model loaded (e.g. explanation images)."""

    # ------------------------------------------------------------ evaluation
    def set_eval_options(self, options: dict[str, Any]) -> None:
        """Validate evaluation-time ``options`` and keep them, normalised (e.g.
        defaults filled in), in :attr:`eval_options` for :meth:`evaluate`.

        Options change only how the test subset is scored, never the trained
        model or ``task_params``; such an evaluation is written next to ``eval/``,
        never into it. The base task accepts none.
        """
        if options:
            raise ValueError(
                f"task {self.cfg.task!r} has no evaluation options: {sorted(options)}"
            )
        self.eval_options = {}

    @abstractmethod
    def evaluate(
        self,
        model: nn.Module,
        test_refs: list[SampleRef],
        loader: Loader,
        out_dir: Path,
        device: torch.device,
        n_boot: int,
    ) -> dict[str, Any]:
        """Score the test subset, applying :attr:`eval_options`. Must return
        ``{"overall": {...}, ...}`` and may write per-sample tables / predictions
        into ``out_dir`` (a fresh directory that becomes ``<run_dir>/eval``, or
        ``<run_dir>/eval_<name>`` for an evaluation with options, once evaluation
        has finished)."""
