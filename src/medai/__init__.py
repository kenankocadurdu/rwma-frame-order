"""medai: training, evaluation and provenance core used by the ``rwma`` package.

Reduced copy of the authors' in-house framework: configuration, subject-level splits,
the training loop, evaluation, and the record of code, data and environment that every
run carries. Tasks, datasets and models are registered by plugins (:mod:`medai.plugins`).
"""

from __future__ import annotations

from medai.config import ExperimentConfig, load_config
from medai.data import build_dataset
from medai.evaluate import evaluate_run
from medai.models import build_model
from medai.plugins import load_plugins
from medai.tasks import TASKS, Task, build_task
from medai.train import run_experiment

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ExperimentConfig",
    "load_config",
    "build_dataset",
    "build_model",
    "build_task",
    "load_plugins",
    "Task",
    "TASKS",
    "run_experiment",
    "evaluate_run",
]
