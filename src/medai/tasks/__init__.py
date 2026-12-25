"""Task layer: the :class:`Task` interface and its registry.

Packages register tasks through ``medai.plugins`` entry points.
"""

from __future__ import annotations

from medai.tasks.base import Task
from medai.tasks.registry import TASKS, build_task

__all__ = ["TASKS", "Task", "build_task"]
