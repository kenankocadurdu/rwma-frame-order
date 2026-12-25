"""Task definition: config + ontology -> units, visibility, label encoding.

Label derivation for one study:

1. The study's labels use their own scheme (e.g. ``segrwma18`` or ``regions7``).
2. If there are exceptions and ``exception_policy: any_abnormal`` (the default),
   the labels are first projected to the exception scheme, the exceptions are
   written in, and the result is aggregated to the training scheme. A region label
   is then the ``any_abnormal`` union of its segment labels, exceptions included.
   With the ``region_score`` policy, or without exceptions, the labels are
   aggregated directly to the training scheme.
3. ``grading`` maps each score to a class. Invalid scores (missing, not
   evaluable, ungraded abnormal in a graded task) are masked.

Loss mask: the view is present, the unit is visible in at least one present view,
and the label is valid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rwma.config import RwmaTaskConfig
from rwma.grading import Grading
from rwma.ontology import Ontology
from rwma.schema import MotionScore, Study

__all__ = ["TaskSpec"]


@dataclass
class TaskSpec:
    cfg: RwmaTaskConfig
    onto: Ontology
    grading: Grading

    def __post_init__(self) -> None:
        a = self.cfg.anatomy
        self.views: list[str] = list(self.cfg.views)
        self.train_scheme = a.train_scheme
        self.units: list[str] = list(self.onto.units[a.train_scheme])
        self.eval_schemes: list[str] = list(a.eval_schemes)
        self.output_map: str | None = a.output_map
        # [V, U]: whether the unit is visible in this view
        self.visibility = np.array(
            [
                [u in self.onto.visible_units(self.train_scheme, v) for u in self.units]
                for v in self.views
            ],
            dtype=bool,
        )

    @property
    def n_units(self) -> int:
        return len(self.units)

    @property
    def n_classes(self) -> int:
        return self.grading.n_classes

    # ------------------------------------------------------------- labels
    def check_label_scheme(self, study: Study) -> None:
        a = self.cfg.anatomy
        lab = study.labels
        if a.label_scheme is not None and lab.scheme != a.label_scheme:
            raise ValueError(
                f"{study.study_id}: label scheme {lab.scheme!r}, config {a.label_scheme!r}"
            )
        self.onto.require_derivable(
            lab.scheme, self.train_scheme, f"{study.study_id} label"
        )
        if lab.exceptions:
            self.onto.require_derivable(
                lab.exception_scheme, self.train_scheme, f"{study.study_id} exception"
            )
            fine = self.output_map
            if fine not in (None, self.train_scheme) and lab.exception_scheme != fine:
                # the exception must not silently disappear from the segment map
                raise ValueError(
                    f"{study.study_id}: exception scheme {lab.exception_scheme!r}, "
                    f"output_map {fine!r}; the two must be the same"
                )

    def unit_scores(
        self, study: Study, policy: str | None = None
    ) -> dict[str, MotionScore]:
        """Study scores in the training scheme.

        The ``any_abnormal`` policy includes the exceptions. The ``region_score`` policy
        uses the region score written by the expert (exceptions then affect only the
        segment map). The default is the policy in the config.
        """
        a = self.cfg.anatomy
        policy = policy or a.exception_policy
        lab = study.labels
        if lab.exceptions and policy == "any_abnormal":
            fine = lab.exception_scheme
            projected = self.onto.project(lab.values, lab.scheme, fine, lab.exceptions)
            values = {u: s for u, (s, _) in projected.items()}
            return self.onto.aggregate(
                values, fine, self.train_scheme, a.aggregation, a.min_coverage
            )
        return self.onto.aggregate(
            dict(lab.values),
            lab.scheme,
            self.train_scheme,
            a.aggregation,
            a.min_coverage,
        )

    def encode_labels(self, study: Study) -> tuple[np.ndarray, np.ndarray]:
        """``(classes[U] int64, -1 = invalid; label_valid[U] bool)``."""
        scores = self.unit_scores(study)
        classes = np.array(
            [
                -1 if (c := self.grading.encode(scores[u])) is None else c
                for u in self.units
            ],
            dtype=np.int64,
        )
        return classes, classes >= 0

    def output_truth(self, study: Study) -> dict[str, tuple[MotionScore, bool]]:
        """``output_map`` reference: ``{unit: (score, projected)}``.

        * Labels already in the ``output_map`` scheme are used as they are.
        * For labels in the training scheme, the expert's **original** region scores are
          projected with the exceptions (not the derived region score: an exception
          changes only its own segment).
        * For labels in another, finer scheme (e.g. ``segrwma18``), the training-level
          reference is projected.
        """
        fine, lab = self.output_map, study.labels
        if fine is None:
            return {}
        exc = dict(lab.exceptions) if lab.exception_scheme == fine else {}
        if lab.scheme == fine:
            return {
                u: (
                    (
                        MotionScore.NOT_EVALUABLE
                        if u in self.onto.not_scored[fine]
                        else lab.get(u)
                    ),
                    False,
                )
                for u in self.onto.units[fine]
            }
        base = (
            dict(lab.values)
            if lab.scheme == self.train_scheme
            else self.unit_scores(study)
        )
        return self.onto.project(base, self.train_scheme, fine, exc)

    def exception_units(self, study: Study) -> set[str]:
        """Training units that have an exception (counted separately in the report)."""
        lab = study.labels
        if not lab.exceptions:
            return set()
        mapping = self.onto.projection_map(lab.exception_scheme, self.train_scheme)
        return {mapping[u] for u in lab.exceptions if mapping.get(u) is not None}

    def exception_changed_units(self, study: Study) -> set[str]:
        """Units whose region label the exception changes (the two policies differ)."""
        if not study.labels.exceptions:
            return set()
        a = self.unit_scores(study, "any_abnormal")
        b = self.unit_scores(study, "region_score")
        return {u for u in self.units if a[u] != b[u]}

    def visible_any(self, view_mask: np.ndarray) -> np.ndarray:
        """Units visible in at least one of the present views, ``[U]`` bool."""
        return (view_mask[:, None] & self.visibility).any(axis=0)

    def subject_positive(self, study: Study) -> bool | None:
        """Whether the study has an evaluable abnormal unit (None: no labels)."""
        classes, valid = self.encode_labels(study)
        if not valid.any():
            return None
        return bool((classes[valid] > 0).any())
