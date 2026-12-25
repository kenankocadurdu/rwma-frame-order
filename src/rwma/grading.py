"""Mapping from motion score to task class (config: ``grading``).

If a score is not valid for a task, its class is ``None`` and it is masked in the
loss: for example, ``ABNORMAL_UNGRADED`` is "abnormal" in the binary task but
cannot be assigned a grade in the 3-class or 4-class task.
"""

from __future__ import annotations

from dataclasses import dataclass

from rwma.schema import MotionScore as M

__all__ = ["Grading", "GRADINGS", "get_grading"]


@dataclass(frozen=True)
class Grading:
    name: str
    classes: tuple[str, ...]
    to_class: dict[M, int]
    ordinal: bool

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def encode(self, score: M) -> int | None:
        return self.to_class.get(score)


GRADINGS: dict[str, Grading] = {
    "binary": Grading(
        "binary",
        ("normal", "abnormal"),
        {
            M.NORMAL: 0,
            M.HYPOKINETIC: 1,
            M.AKINETIC: 1,
            M.DYSKINETIC: 1,
            M.ABNORMAL_UNGRADED: 1,
        },
        ordinal=False,
    ),
    "3class": Grading(
        "3class",
        ("normal", "hypokinetic", "akinetic_dyskinetic"),
        {M.NORMAL: 0, M.HYPOKINETIC: 1, M.AKINETIC: 2, M.DYSKINETIC: 2},
        ordinal=True,
    ),
    "4class": Grading(
        "4class",
        ("normal", "hypokinetic", "akinetic", "dyskinetic"),
        {M.NORMAL: 0, M.HYPOKINETIC: 1, M.AKINETIC: 2, M.DYSKINETIC: 3},
        ordinal=True,
    ),
}


def get_grading(name: str) -> Grading:
    if name not in GRADINGS:
        raise ValueError(f"unknown grading {name!r}; defined: {sorted(GRADINGS)}")
    return GRADINGS[name]
