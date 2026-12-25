"""Plugin discovery: register tasks, datasets and models from other packages.

A plugin is any importable module that registers components on import (e.g.
``@TASKS.register("my_task")``). Installed packages expose one through the
``medai.plugins`` entry-point group::

    [project.entry-points."medai.plugins"]
    my_pkg = "my_pkg.plugin"

Configs may additionally list modules under ``plugins:``. Loading is idempotent
and a plugin that fails to import raises, so a missing component never degrades
into a silent "Unknown task" later on.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Iterable
from importlib.metadata import entry_points

__all__ = ["ENTRY_POINT_GROUP", "load_plugins"]

ENTRY_POINT_GROUP = "medai.plugins"

logger = logging.getLogger("medai.plugins")

_loaded: set[str] = set()


def load_plugins(modules: Iterable[str] = ()) -> list[str]:
    """Import every ``medai.plugins`` entry point plus ``modules``.

    Returns the module paths imported by this call (already-loaded ones are
    skipped).
    """
    targets = [ep.value for ep in entry_points(group=ENTRY_POINT_GROUP)]
    targets += list(modules)
    newly: list[str] = []
    for target in targets:
        if target in _loaded:
            continue
        module = target.split(":", 1)[0]
        try:
            importlib.import_module(module)
        except Exception as exc:  # surface the real cause, not "Unknown task"
            raise ImportError(f"medai plugin {target!r} failed to import") from exc
        _loaded.add(target)
        newly.append(target)
        logger.debug("loaded plugin %s", target)
    return newly
