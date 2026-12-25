"""Dataset registry and the ``build_dataset`` entry point.

Each adapter registers a builder under a name. A builder takes the
:class:`~medai.config.DataConfig` and returns ``(refs, loader)`` — the
raw, un-split sample references plus the function that loads pixel data. The
engine handles splitting; the task builds the DataLoaders.
"""

from __future__ import annotations

from medai.config import DataConfig
from medai.data.base import Loader, SampleRef
from medai.registry import Registry

__all__ = ["DATASETS", "build_dataset"]

DATASETS: Registry = Registry("dataset")


def build_dataset(data_cfg: DataConfig) -> tuple[list[SampleRef], Loader]:
    """Build ``(refs, loader)`` for the dataset named in ``data_cfg``."""
    return DATASETS.create(data_cfg.dataset, data_cfg=data_cfg)
