"""Positive control on real data: telling ordered from shuffled clips.

With ``task_params.order_control: true`` the task is not RWMA but whether a clip is
ordered or shuffled. Encoder, frames, model and budget are those of the main runs;
only the examples and labels change:

* Each study gives two examples: ordered (class 0) and shuffled (class 1). The
  classes are balanced by construction. Order-invariant pooling gives the same output
  for both examples and cannot separate them, so only the temporal model is run.
* In the shuffled example the non-padding frames of each view are shuffled with a
  non-identity permutation (views separately). In training the permutation is redrawn
  every time (from torch's RNG, deterministic like ``RwmaDataset._rng``). In
  evaluation it is fixed by the key (0, run seed, patient, study, view); if this key
  gives the identity permutation, an attempt counter is added to the key.
* The label is a single unit (``frame_order``). The state is appended to the study
  identifier of the example (``<study>#ordered`` and ``<study>#shuffled``); the
  patient identifier does not change. Splitting, patient-cluster bootstrap and
  stratification (from the RWMA labels) are the same as in the main runs.
* Prediction rows have a single level (``scheme: frame_order``);
  ``p_abnormal`` = P(shuffled).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from rwma.data.dataset import RwmaDataset
from rwma.grading import Grading

__all__ = [
    "ORDER_SCHEME",
    "ORDER_UNIT",
    "STATES",
    "OrderControlDataset",
    "nonidentity_permutation",
    "order_prediction_rows",
]

ORDER_UNIT = "frame_order"
ORDER_SCHEME = "frame_order"
#: classes 0 and 1; suffix of the study identifier
STATES = ("ordered", "shuffled")
#: first item of the permutation key in evaluation (plays the role of ``shuffle_seed``)
EVAL_SHUFFLE_SEED = 0


def nonidentity_permutation(
    n: int, rng: np.random.Generator | None = None, key: tuple = ()
) -> np.ndarray:
    """A non-identity permutation of ``n >= 2`` frames.

    If ``rng`` is given, draw from it (training). Otherwise derive it from ``key``
    (evaluation; ``rwma.task.frame_permutation``); if the key gives the identity
    permutation, derive again with an attempt counter (1, 2, …) added to the key.
    """
    if n < 2:
        raise ValueError("a non-identity permutation needs at least two frames")
    identity = np.arange(n)
    if rng is not None:
        while True:
            perm = rng.permutation(n)
            if (perm != identity).any():
                return perm
    from rwma.task import frame_permutation  # rwma.task imports this module

    perm = frame_permutation(n, *key)
    for attempt in itertools.count(1):
        if (perm != identity).any():
            return perm
        perm = frame_permutation(n, *key, attempt)
    raise AssertionError("unreachable")


class OrderControlDataset(Dataset):
    """Turn each study of an ``RwmaDataset`` into two examples: ordered (0), shuffled (1).

    Example ``2i`` is study ``i`` ordered, ``2i + 1`` is it shuffled. The label is a
    single unit; the state is appended to the study identifier, and ``source_study_id``
    keeps the original one.
    """

    def __init__(self, base: RwmaDataset, run_seed: int) -> None:
        self.base, self.run_seed = base, int(run_seed)

    def __len__(self) -> int:
        return 2 * len(self.base)

    def __getitem__(self, index: int) -> dict:
        i, state = divmod(index, 2)
        item = self.base[i]
        meta = dict(item["meta"])
        study_id = meta["study_id"]
        if state == 1:
            self._shuffle(item["clips"], item["time_mask"], meta)
        meta.update(
            order_state=STATES[state],
            source_study_id=study_id,
            study_id=f"{study_id}#{STATES[state]}",
        )
        return {
            **item,
            "labels": np.array([state], dtype=np.int64),
            "label_mask": np.array([True]),
            "meta": meta,
        }

    def _shuffle(self, clips: np.ndarray, time_mask: np.ndarray, meta: dict) -> None:
        """Shuffle the non-padding frames of each view in place; padding stays in place."""
        rng = self.base._rng()  # seeded from torch in training, None in evaluation
        moved = False
        for v, view in enumerate(self.base.spec.views):
            n = int(time_mask[v].sum())
            if not bool(time_mask[v, :n].all()):
                raise ValueError(
                    f"{meta['study_id']}/{view}: padding frames are not at the end"
                )
            if n < 2:
                continue
            key = (
                EVAL_SHUFFLE_SEED,
                self.run_seed,
                meta["patient_id"],
                meta["study_id"],
                view,
            )
            perm = nonidentity_permutation(n, rng, key)
            clips[v, :n] = clips[v, :n][perm]
            moved = True
        if not moved:
            raise ValueError(
                f"{meta['study_id']}: no view has at least two frames; the shuffled example "
                "cannot differ from the ordered one"
            )


def order_prediction_rows(
    out: dict[str, Any], refs: list, grading: Grading
) -> pd.DataFrame:
    """Prediction rows: one row per example, a single level (``frame_order``).

    Class 0 is ordered, 1 shuffled; ``p_abnormal`` = P(shuffled). ``label_source`` is
    the label source of the study (the analysis requires a flag for synthetic labels).
    """
    by_study = {(r.payload.patient_id, r.payload.study_id): r.payload for r in refs}
    rows = []
    for i, meta in enumerate(out["meta"]):
        study = by_study[(meta["patient_id"], meta["source_study_id"])]
        p = out["probs"][i][0]
        y = int(out["labels"][i][0])
        if STATES[y] != meta["order_state"]:
            raise ValueError(
                f"{meta['study_id']}: label does not match the state of the example"
            )
        rows.append(
            {
                "scheme": ORDER_SCHEME,
                "level": "train",
                "patient_id": study.patient_id,
                "study_id": meta["study_id"],
                "unit": ORDER_UNIT,
                "truth_score": meta["order_state"],
                "y_true": y,
                "y_pred": int(p.argmax()),
                **{f"p_{grading.classes[j]}": float(p[j]) for j in range(len(p))},
                "p_abnormal": float(1 - p[0]),
                "visible": True,
                "evaluable": True,
                "projected": False,
                "exception": False,
                "label_source": study.labels.source.value,
            }
        )
    return pd.DataFrame(rows)
