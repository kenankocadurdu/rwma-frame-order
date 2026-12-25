"""Adapter contract: study list + frame reader.

Every RWMA dataset adapter is registered in medai's dataset registry and returns
``(refs, source)``:

* ``refs``: one ``SampleRef`` per study; ``subject_id`` is the patient identifier
  (splits are at patient level), ``payload`` the canonical
  :class:`~rwma.schema.Study`.
* ``source``: a :class:`StudySource`; ``source(ref)`` gives the study, ``read_frames``
  the frames of a loop (uint8 ``[T, H, W]``, native resolution).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from medai.data.base import SampleRef
from rwma.schema import SCORED, Loop, Study

__all__ = ["StudySource", "check_unique_studies", "study_refs"]


class StudySource:
    """Base source: studies are in ``ref.payload``, subclasses read the frames."""

    #: Version of the adapter code; part of the cache identity.
    version: str = "0"
    #: Ontology the adapter checks the labels against; if not ``None``, it must match the
    #: ontology of the task (checked by ``RwmaTask.build_data``).
    ontology_id: str | None = None

    def __init__(self, dataset: str) -> None:
        self.dataset = dataset

    def __call__(self, ref: SampleRef) -> Study:
        return ref.payload

    def read_frames(self, study: Study, loop: Loop) -> np.ndarray:
        """All frames of the loop, uint8 ``[T, H, W]``."""
        raise NotImplementedError

    def fingerprint(self, loop: Loop) -> dict[str, Any]:
        """Identity that suffices to tell whether the source changed (cache validation)."""
        if loop.path is None:
            return {"loop_id": loop.loop_id}
        from pathlib import Path

        st = Path(loop.path).stat()
        return {"path": loop.path, "size": st.st_size, "mtime_ns": st.st_mtime_ns}

    def loop_extras(self, study: Study, loop: Loop) -> dict[str, Any]:
        """Extra loop information computed once when the cache is built: ``labeled_frames``
        and ``ed_frames`` (ED frames found from the data itself; set on the loop as
        ``DERIVED``, ED from the labels takes precedence)."""
        return {}

    def label_files(self) -> list[str]:
        """Files the labels are read from; their SHA-256 is written to the run context."""
        return []


def check_unique_studies(studies: list[Study]) -> None:
    """Each ``(patient_id, study_id)`` must occur once; prediction rows are keyed by it."""
    seen: set[tuple[str, str]] = set()
    for st in studies:
        key = (st.patient_id, st.study_id)
        if key in seen:
            raise ValueError(
                f"duplicate study identifier: patient {key[0]!r}, study {key[1]!r}"
            )
        seen.add(key)


def study_refs(studies: list[Study]) -> list[SampleRef]:
    """medai ``SampleRef`` list from the studies (splits at patient level)."""
    refs = []
    for st in studies:
        scored = [s for s in st.labels.values.values() if s in SCORED]
        refs.append(
            SampleRef(
                subject_id=st.patient_id,
                payload=st,
                meta={
                    "study_id": st.study_id,
                    "views": ",".join(st.views()),
                    "n_loops": len(st.loops),
                    "n_scored_units": len(scored),
                },
            )
        )
    return refs
