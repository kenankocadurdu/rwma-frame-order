"""The sample reference shared by all dataset adapters.

An adapter produces a list of :class:`SampleRef` (one per study) and a ``loader``
that reads what a reference points to. Subject ids make splitting leak-free.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Loader", "SampleRef"]


@dataclass(frozen=True)
class SampleRef:
    """A lightweight reference to one sample (not the pixel data itself).

    ``subject_id`` groups samples for subject-level splitting; ``meta`` carries
    optional per-sample keys; ``payload`` holds
    adapter-specific information the loader needs (file paths, parameters).
    """

    subject_id: str
    payload: Any
    meta: dict[str, Any] = field(default_factory=dict)


# A loader maps a SampleRef to the adapter's in-memory representation of it.
Loader = Callable[[SampleRef], Any]
