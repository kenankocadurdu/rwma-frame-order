"""Training engine: tracking, the Trainer loop and orchestration."""

from __future__ import annotations

from medai.train.experiment import resolve_device, run_experiment
from medai.train.trainer import Trainer, TrainResult

__all__ = ["Trainer", "TrainResult", "resolve_device", "run_experiment"]
