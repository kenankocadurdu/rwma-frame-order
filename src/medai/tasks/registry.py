"""Task registry and the ``build_task`` entry point."""

from __future__ import annotations

from typing import TYPE_CHECKING

from medai.registry import Registry

if TYPE_CHECKING:
    from medai.config import ExperimentConfig
    from medai.tasks.base import Task

__all__ = ["TASKS", "build_task"]

TASKS: Registry = Registry("task")


def build_task(cfg: ExperimentConfig) -> Task:
    """Instantiate the task named by ``cfg.task`` (validates ``task_params``)."""
    return TASKS.create(cfg.task, cfg=cfg)
