"""A tiny generic name -> factory registry.

Used to register datasets and models so a config can select them by name and
new components (e.g. your own model) can be added in a single file without
touching the engine.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Generic, TypeVar

T = TypeVar("T")

__all__ = ["Registry"]


class Registry(Generic[T]):
    """Maps string keys to factory callables."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, key: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Decorator: register a factory under ``key``."""

        def decorator(factory: Callable[..., T]) -> Callable[..., T]:
            if key in self._factories:
                raise KeyError(f"{self._name!r} already has an entry for {key!r}.")
            self._factories[key] = factory
            return factory

        return decorator

    def create(self, key: str, **kwargs) -> T:
        """Instantiate the component registered under ``key``."""
        if key not in self._factories:
            raise KeyError(
                f"Unknown {self._name} {key!r}. Available: {sorted(self._factories)}."
            )
        return self._factories[key](**kwargs)

    def available(self) -> list[str]:
        return sorted(self._factories)

    def factories(self) -> Mapping[str, Callable[..., T]]:
        """Read-only, live view of the registered factories by key (e.g. to see
        which module registered an entry)."""
        return MappingProxyType(self._factories)

    def __contains__(self, key: str) -> bool:
        return key in self._factories
