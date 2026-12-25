"""Canonical RWMA sample schema v0.

Every dataset adapter converts its source into these structures. The raw label is
kept without loss (``Study.raw_labels``); the task label is derived later with the
ontology and the task config. The state of a unit is read from separate fields:
view presence (``Study.loops``), visibility (ontology), label presence and
evaluability (``MotionScore``), label source (``LabelSource``) and versions
(``UnitLabels``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

__all__ = [
    "SCHEMA_VERSION",
    "MotionScore",
    "ABNORMAL",
    "SCORED",
    "LabelSource",
    "PhaseSource",
    "Loop",
    "UnitLabels",
    "ReaderLabels",
    "Study",
]

SCHEMA_VERSION = "0"


class MotionScore(StrEnum):
    """Motion score per unit."""

    NORMAL = "NORMAL"  # normal or hyperkinetic (ASE 2015 score 1)
    HYPOKINETIC = "HYPOKINETIC"
    AKINETIC = "AKINETIC"
    DYSKINETIC = "DYSKINETIC"
    ABNORMAL_UNGRADED = "ABNORMAL_UNGRADED"  # abnormal, grade unknown
    NOT_EVALUABLE = "NOT_EVALUABLE"  # marked by the reader, or by definition
    MISSING = "MISSING"  # no label / not reported


ABNORMAL = frozenset(
    {
        MotionScore.HYPOKINETIC,
        MotionScore.AKINETIC,
        MotionScore.DYSKINETIC,
        MotionScore.ABNORMAL_UNGRADED,
    }
)
#: Scores with a known value (normal or abnormal).
SCORED = ABNORMAL | {MotionScore.NORMAL}


class LabelSource(StrEnum):
    READER = "READER"  # independent read of one reader (before adjudication)
    CONSENSUS = "CONSENSUS"
    STRUCTURED_REPORT = "STRUCTURED_REPORT"
    DATA_OWNER = "DATA_OWNER"  # label released with a public dataset
    SYNTHETIC = "SYNTHETIC"


class PhaseSource(StrEnum):
    """Source of the ED/ES indices."""

    ANNOTATED = "ANNOTATED"
    DERIVED = "DERIVED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Loop:
    """A single video loop of one view."""

    loop_id: str
    view: str
    n_frames: int
    path: str | None = None
    fps: float | None = None  # None if unknown
    ed_frames: tuple[int, ...] = ()
    es_frames: tuple[int, ...] = ()
    phase_source: PhaseSource = PhaseSource.UNKNOWN
    labeled_frames: tuple[int, ...] = ()  # frames that have an annotation mask
    mask_path: str | None = None
    quality: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UnitLabels:
    """Unit scores in one scheme; exceptions are kept in a finer scheme.

    ``values`` need not contain every unit of the scheme: a missing unit counts as
    ``MISSING``.
    """

    scheme: str
    values: Mapping[str, MotionScore]
    source: LabelSource
    mapping_version: str | None = None
    annotation_version: str | None = None
    exception_scheme: str | None = None
    exceptions: Mapping[str, MotionScore] = field(default_factory=dict)

    def get(self, unit: str) -> MotionScore:
        return self.values.get(unit, MotionScore.MISSING)


@dataclass(frozen=True)
class ReaderLabels:
    """Independent scores of one reader, before adjudication."""

    reader_id: str
    labels: UnitLabels


@dataclass(frozen=True)
class Study:
    """One study of a patient: loops and study-level labels.

    The unit of scoring is the patient (study); loop-level labels are combined into
    the study by a rule defined in the adapter.
    """

    source: str
    patient_id: str
    study_id: str
    loops: tuple[Loop, ...]
    labels: UnitLabels
    readers: tuple[ReaderLabels, ...] = ()
    raw_labels: Mapping[str, Any] = field(default_factory=dict)
    morphology: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def views(self) -> list[str]:
        return sorted({lp.view for lp in self.loops})

    def loops_for(self, view: str) -> list[Loop]:
        """Loops of a view, in deterministic order (loop_id)."""
        return sorted(
            (lp for lp in self.loops if lp.view == view), key=lambda x: x.loop_id
        )

    def with_loops(self, loops: tuple[Loop, ...]) -> Study:
        return replace(self, loops=loops)
