"""Model layer: the registry. Models are registered by plugins."""

from __future__ import annotations

from medai.models.registry import MODELS, build_model

__all__ = ["MODELS", "build_model"]
