"""Typed experiment configuration and YAML loader.

An experiment is fully described by a YAML file that deserialises into
:class:`ExperimentConfig`. Configs are model- and dataset-agnostic: ``model``
and ``data`` select registered components by name and pass component-specific
keyword arguments through ``params``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "SplitConfig",
    "DataConfig",
    "ModelConfig",
    "TrainConfig",
    "EvalConfig",
    "TrackingConfig",
    "ExperimentConfig",
    "load_config",
]


def _from_dict(cls: type, data: dict[str, Any]):
    """Build a dataclass from a dict, ignoring unknown keys (with a clear error)."""
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


# Bounds are checked when the config is built, before any data is read: a bad
# value must not surface as an indirect error at the end of a run.
def _check_int(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float)


def _check_number(name: str, value: Any, positive: bool = False) -> None:
    # NaN fails both comparisons
    if not _is_number(value) or not (value > 0 if positive else value >= 0):
        bound = "> 0" if positive else ">= 0"
        raise ValueError(f"{name} must be a number {bound}, got {value!r}")


_SPLIT_STRATEGIES = ("kfold", "stratified_kfold", "random")


@dataclass
class SplitConfig:
    """How the dataset is partitioned into train / val / test."""

    # "kfold" | "stratified_kfold" | "random"
    strategy: str = "stratified_kfold"
    n_folds: int = 5
    fold: int = 0
    val_fraction: float = 0.1
    test_fraction: float = 0.2
    manifest: str | None = None  # frozen split manifest (written/read per run)
    # A frozen manifest may deliberately cover only part of the dataset (e.g. a
    # smoke subset). Subjects left out are then dropped with a logged count;
    # otherwise an unassigned subject is an error.
    allow_unassigned: bool = False

    def __post_init__(self) -> None:
        if self.strategy not in _SPLIT_STRATEGIES:
            raise ValueError(
                f"split.strategy must be one of {list(_SPLIT_STRATEGIES)}, "
                f"got {self.strategy!r}"
            )
        _check_int("split.n_folds", self.n_folds, 2)
        _check_int("split.fold", self.fold, 0)
        if self.fold >= self.n_folds:
            raise ValueError(
                f"split.fold must be in [0, {self.n_folds}), got {self.fold}"
            )
        _check_number("split.val_fraction", self.val_fraction)
        _check_number("split.test_fraction", self.test_fraction)
        # with both >= 0 this also bounds each fraction below 1
        if self.val_fraction + self.test_fraction >= 1:
            raise ValueError(
                "split.val_fraction + split.test_fraction must be < 1 (no subject "
                f"left for training), got {self.val_fraction} + {self.test_fraction}"
            )


@dataclass
class DataConfig:
    """Dataset selection and loading parameters."""

    dataset: str = "rwma_synthetic"  # registry name
    root: str | None = None
    image_size: int = 256
    in_channels: int = 1
    num_classes: int = 2  # not used by the rwma task (see task_params.grading)
    target_label: int = 1  # not used by the rwma task
    batch_size: int = 8
    num_workers: int = 0
    split: SplitConfig = field(default_factory=SplitConfig)
    params: dict[str, Any] = field(default_factory=dict)  # adapter-specific extras
    # Content manifest of ``root`` (per-file SHA-256, see medai-manifest). When
    # set, training and evaluation quick-check ``root`` against it and record
    # the manifest's SHA-256 (the data version) in their run context.
    content_manifest: str | None = None

    def __post_init__(self) -> None:
        # One experiment trains, selects and tests on a single dataset.
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError(
                "data.dataset must name exactly one registered dataset; got "
                f"{self.dataset!r}. Experiments never mix datasets."
            )
        if self.content_manifest and not self.root:
            raise ValueError(
                "data.content_manifest needs data.root (the directory it describes)"
            )
        _check_int("data.batch_size", self.batch_size, 1)
        _check_int("data.num_workers", self.num_workers, 0)
        _check_int("data.image_size", self.image_size, 1)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DataConfig:
        data = dict(data)
        split = data.pop("split", {})
        cfg = _from_dict(cls, data)
        cfg.split = _from_dict(SplitConfig, split) if split else SplitConfig()
        return cfg


@dataclass
class ModelConfig:
    """Model selection. ``name`` is a key in the model registry."""

    name: str = "rwma_mv_pool"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    """Optimisation and training-loop settings."""

    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"
    loss: str = "masked_ce"
    amp: bool = True
    grad_accum_steps: int = 1  # optimiser step every N batches (memory budget)
    early_stopping_patience: int | None = 10
    val_interval: int = 1
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    monitor: str = "val_loss"  # metric to select the best checkpoint
    monitor_mode: str = "min"  # "max" | "min"
    # Also keep the weights of these epochs as checkpoints/epoch_NNN.pt: "all" or an
    # increasing list of epochs. None (default) keeps only best.pt and last.pt.
    checkpoint_epochs: list[int] | str | None = None

    def __post_init__(self) -> None:
        _check_int("train.epochs", self.epochs, 1)
        _check_int("train.grad_accum_steps", self.grad_accum_steps, 1)
        _check_int("train.val_interval", self.val_interval, 1)
        if self.early_stopping_patience is not None:
            _check_int("train.early_stopping_patience", self.early_stopping_patience, 1)
        if self.monitor_mode not in ("max", "min"):
            raise ValueError(
                f"train.monitor_mode must be 'max' or 'min', got {self.monitor_mode!r}"
            )
        _check_number("train.lr", self.lr, positive=True)
        _check_number("train.weight_decay", self.weight_decay)
        self._check_checkpoint_epochs()

    def _check_checkpoint_epochs(self) -> None:
        epochs = self.checkpoint_epochs
        if epochs is None or epochs == "all":
            return
        if not isinstance(epochs, list) or not epochs:
            raise ValueError(
                "train.checkpoint_epochs must be null, 'all' or a non-empty list of "
                f"epochs, got {epochs!r}"
            )
        for epoch in epochs:
            _check_int("train.checkpoint_epochs[]", epoch, 1)
        if any(b <= a for a, b in zip(epochs, epochs[1:], strict=False)):
            raise ValueError(
                f"train.checkpoint_epochs must be strictly increasing, got {epochs}"
            )
        if epochs[-1] > self.epochs:
            raise ValueError(
                f"train.checkpoint_epochs goes beyond train.epochs ({self.epochs}): "
                f"{epochs[-1]}"
            )

    def checkpoint_epoch_list(self) -> list[int]:
        """The epochs whose weights are kept (empty when none are)."""
        if self.checkpoint_epochs is None:
            return []
        if self.checkpoint_epochs == "all":
            return list(range(1, self.epochs + 1))
        return list(self.checkpoint_epochs)


@dataclass
class EvalConfig:
    """Test-time evaluation settings."""

    bootstrap_n: int = 1000
    subgroup_key: str | None = None  # not used by the rwma task
    max_visuals: int = 100  # not used by the rwma task

    def __post_init__(self) -> None:
        _check_int("eval.bootstrap_n", self.bootstrap_n, 0)
        _check_int("eval.max_visuals", self.max_visuals, 0)


@dataclass
class TrackingConfig:
    """Experiment-tracking backend settings."""

    backend: str = "none"  # "none" | "mlflow" (needs the extra "mlflow")
    experiment: str = "medai-train"
    mlflow_uri: str | None = None  # default: ./mlruns
    # Environment lock files (conda/pip) hashed into run_context.json.
    lock_files: list[str] = field(default_factory=list)
    log_model: bool = True  # also log the best model to the MLflow registry
    # Refuse to start unless every editable repo is committed (reportable runs).
    require_clean: bool = False


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    name: str = "experiment"
    task: str = "rwma"  # key in the task registry (medai.tasks)
    # Task-specific settings, validated by the task itself.
    task_params: dict[str, Any] = field(default_factory=dict)
    # Extra modules imported before the run, in addition to the installed
    # ``medai.plugins`` entry points (see medai.plugins).
    plugins: list[str] = field(default_factory=list)
    seed: int = 0
    output_dir: str = "outputs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        data = dict(data)
        sub = {
            "data": (DataConfig.from_dict, data.pop("data", {})),
            "model": (lambda d: _from_dict(ModelConfig, d), data.pop("model", {})),
            "train": (lambda d: _from_dict(TrainConfig, d), data.pop("train", {})),
            "eval": (lambda d: _from_dict(EvalConfig, d), data.pop("eval", {})),
            "tracking": (
                lambda d: _from_dict(TrackingConfig, d),
                data.pop("tracking", {}),
            ),
        }
        cfg = _from_dict(cls, data)
        for name, (builder, raw) in sub.items():
            setattr(cfg, name, builder(raw))
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an :class:`ExperimentConfig` from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return ExperimentConfig.from_dict(raw)
