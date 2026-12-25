"""Model registry and the ``build_model`` entry point.

A model factory takes keyword arguments and returns a ``torch.nn.Module``. Register an
architecture under a new name and select it from the config; the engine stays as it is.
"""

from __future__ import annotations

import torch.nn as nn

from medai.config import ModelConfig
from medai.registry import Registry

__all__ = ["MODELS", "build_model"]

MODELS: Registry[nn.Module] = Registry("model")


def build_model(
    model_cfg: ModelConfig, in_channels: int, num_classes: int
) -> nn.Module:
    """Instantiate the model named in ``model_cfg``."""
    return MODELS.create(
        model_cfg.name,
        in_channels=in_channels,
        num_classes=num_classes,
        **model_cfg.params,
    )
