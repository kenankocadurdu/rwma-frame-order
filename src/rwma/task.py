"""The medai ``rwma`` task: wall motion per unit from multi-view video.

The trainer, splitting, tracking and comparison scaffolding come from medai; this
module only defines the task. Evaluating one run yields three levels:

* ``train_scheme``: the units that the model predicts directly;
* ``eval_schemes``: levels derived by aggregating the training units
  (prediction: worst class / highest abnormal probability; ``any_abnormal``);
* ``output_map``: the projected segment map. Its metrics repeat the regional
  results; exception rows are counted separately.

Evaluation-time option (it does not go into ``task_params``, and output goes to
``eval_<name>/``, not ``eval/``): ``frame_order: original`` leaves the frames as they
are (ordered control); ``frame_order: shuffled`` shuffles the order of the non-padding
frames in every test clip with a single permutation. Views are shuffled separately.
The permutation is derived from ``shuffle_seed`` (default 0), the run seed and the
identifier of the clip (patient, study, view), so it does not depend on batching.
Training and validation are not affected by this option; their frame order is
``task_params.train_frame_order`` (below).

Further test-time controls (same checkpoint, no retraining):

* ``frame_order: reversed``: non-padding frames are reversed in time (views
  separately; padding stays in place).
* ``permutations: K`` (``shuffled`` only): K permutations in one evaluation;
  permutation ``k`` uses ``shuffle_seed + k``, derived from the same key as in a
  single-permutation evaluation. The model is loaded once and every batch is read
  once. The predictions of each permutation are separate rows in ``permutations.csv``
  (with a ``shuffle_seed`` column, logit columns included). ``predictions.csv`` and
  the metrics are those of the first permutation (``shuffle_seed``): byte-identical
  to a single-permutation evaluation with the same seed.
* ``logits: true``: pre-softmax logits (``l_<class>``) and
  ``z_abnormal = log P(abnormal) − log P(normal)`` (``l_abnormal − l_normal`` in the
  binary task) are written to ``logits.csv``, with the same row order and keys as
  ``predictions.csv``. In upper-scheme and map rows these are the logits of the unit
  that supplies the probabilities. The format of ``predictions.csv`` does not change.

Positive control (``task_params.order_control: true``, ``rwma.order_control``): the
task is whether a clip is ordered or shuffled. Data selection, splitting and
stratification are the same as in the RWMA task; each study yields two examples, the
model predicts a single unit, and evaluation writes a single level (``frame_order``).
Evaluation options are not accepted.

Training on shuffled frames (``task_params.train_frame_order: shuffled``): training clips
are shuffled with a new permutation at every draw (``rwma.data.dataset``); validation
clips (early stopping and checkpoint selection) with the fixed permutation of
``shuffle_seed`` 0 above. The test evaluation does not change: ``eval/``, without
options, keeps the original order.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from medai.data import build_dataset
from medai.models.registry import MODELS
from medai.reproducibility import sha256_file
from medai.tasks import TASKS, Task
from rwma import stats
from rwma.config import parse_task_params
from rwma.data.base import StudySource, check_unique_studies, study_refs
from rwma.data.cache import FrameCache, PreprocessedSource
from rwma.data.dataset import RwmaDataset, rwma_collate
from rwma.order_control import (
    EVAL_SHUFFLE_SEED,
    ORDER_SCHEME,
    ORDER_UNIT,
    STATES,
    OrderControlDataset,
    order_prediction_rows,
)
from rwma.spec import TaskSpec

__all__ = [
    "RwmaTask",
    "MaskedUnitCrossEntropy",
    "frame_permutation",
    "reverse_frames",
    "shuffle_frames",
]

logger = logging.getLogger("rwma.task")

DEFAULT_CACHE_ROOT = "cache"

#: values of the ``frame_order`` evaluation option
FRAME_ORDERS = ("original", "shuffled", "reversed")
#: maximum number of permutations in one evaluation
MAX_PERMUTATIONS = 1000
#: evaluation options
EVAL_OPTIONS = ("frame_order", "shuffle_seed", "permutations", "logits")
#: key of a prediction row; ``logits.csv`` aligns with ``predictions.csv`` on these
ROW_KEYS = ["scheme", "level", "patient_id", "study_id", "unit"]
#: prefix of the logit columns, and the abnormal log-odds column
LOGIT_PREFIX = "l_"
Z_COLUMN = "z_abnormal"


def frame_permutation(n: int, *key: object) -> np.ndarray:
    """Permutation of ``n`` frames derived from ``key``.

    The same key gives the same permutation in every process: the key is turned into
    a seed with SHA-256.
    """
    digest = hashlib.sha256(json.dumps([str(k) for k in key]).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little")).permutation(n)


def shuffle_frames(
    batch: dict[str, Any], views: list[str], shuffle_seed: int, run_seed: int
) -> None:
    """Shuffle the non-padding frames of every clip in the batch, in place.

    Non-padding frames are at the start of the clip (``RwmaDataset``); padding stays
    in place. The permutation is derived from (``shuffle_seed``, ``run_seed``, patient,
    study, view).
    """
    clips, time_mask = batch["clips"], batch["time_mask"]
    for b, meta in enumerate(batch["meta"]):
        for v, view in enumerate(views):
            n = int(time_mask[b, v].sum())
            if not bool(time_mask[b, v, :n].all()):
                raise ValueError(
                    f"{meta['study_id']}/{view}: padding frames are not at the end"
                )
            if n < 2:
                continue
            key = (shuffle_seed, run_seed, meta["patient_id"], meta["study_id"], view)
            perm = torch.from_numpy(frame_permutation(n, *key))
            clips[b, v, :n] = clips[b, v, perm]


def reverse_frames(batch: dict[str, Any], views: list[str]) -> None:
    """Reverse the non-padding frames of every clip in the batch, in place; padding
    stays in place (the deterministic counterpart of shuffling)."""
    clips, time_mask = batch["clips"], batch["time_mask"]
    for b, meta in enumerate(batch["meta"]):
        for v, view in enumerate(views):
            n = int(time_mask[b, v].sum())
            if not bool(time_mask[b, v, :n].all()):
                raise ValueError(
                    f"{meta['study_id']}/{view}: padding frames are not at the end"
                )
            if n < 2:
                continue
            clips[b, v, :n] = clips[b, v, :n].flip(0)


def z_abnormal(logits: np.ndarray) -> np.ndarray:
    """``log P(abnormal) − log P(normal)`` from the class logits on the last axis: class 0
    is normal, the others abnormal (log-odds of ``p_abnormal = 1 − P(normal)``)."""
    logits = np.asarray(logits, dtype=np.float64)
    top = np.max(logits[..., 1:], axis=-1, keepdims=True)
    lse = top[..., 0] + np.log(np.exp(logits[..., 1:] - top).sum(-1))
    return lse - logits[..., 0]


class MaskedUnitCrossEntropy(nn.Module):
    """Cross-entropy per unit; mean over the masked (valid) units only."""

    def __init__(self, class_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights)

    def forward(
        self, logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        k = logits.shape[-1]
        return F.cross_entropy(
            logits[mask].float().view(-1, k), labels[mask], weight=self.class_weights
        )


@TASKS.register("rwma")
class RwmaTask(Task):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.tcfg, self.onto, self.grading = parse_task_params(cfg.task_params)
        self.spec = TaskSpec(self.tcfg, self.onto, self.grading)
        if cfg.data.in_channels != 1:
            raise ValueError("rwma: frames are grayscale; data.in_channels must be 1")
        if cfg.train.loss != "masked_ce":
            raise ValueError(
                "rwma: train.loss must be 'masked_ce' (masked CE per unit)"
            )
        # config.yaml stores the validated form with defaults filled in
        cfg.task_params = self.tcfg.to_dict()

    # ------------------------------------------------------------------ data
    def build_data(self):
        refs, base = self.select_data()
        studies = [ref.payload for ref in refs]
        self._groups = self._report_groups(studies)
        self._base = base
        self._source = self._wrap_source(base, studies)
        return refs, self._source

    def select_data(self):
        """Data selection of the task: the adapter's studies, ontology and label checks,
        ``exclude_loops`` and ``require_all_views``. It builds no cache and reads no
        frames. The cache is built and checked with the selected loops only. Returns
        (refs of the selected studies, the adapter's source)."""
        refs, base = build_dataset(self.cfg.data)
        if not isinstance(base, StudySource):
            raise TypeError(
                f"{self.cfg.data.dataset!r} is not an RWMA adapter (expected a StudySource)"
            )
        declared = base.ontology_id
        if declared is not None and declared != self.onto.id:
            raise ValueError(
                f"{self.cfg.data.dataset!r} checked its labels against {declared!r}, but the task "
                f"ontology is {self.onto.id!r} (see data.params.ontology)"
            )
        studies = [ref.payload for ref in refs]
        check_unique_studies(studies)
        for study in studies:
            self.spec.check_label_scheme(study)
        self._exclusion = None
        if self.tcfg.exclude_loops:
            studies, self._exclusion = self._exclude_loops(studies)
            refs = study_refs(studies)
        self._cohort = None
        if self.tcfg.require_all_views:
            views = self.spec.views
            dropped = sorted(
                st.patient_id
                for st in studies
                if not all(st.loops_for(v) for v in views)
            )
            refs = [ref for ref in refs if all(ref.payload.loops_for(v) for v in views)]
            studies = [ref.payload for ref in refs]
            # the removed patients go into the run record (task identity)
            self._cohort = {"require_all_views": list(views), "dropped": dropped}
            logger.info("removed %d studies that do not have all views", len(dropped))
        coverage = Counter(v for st in studies for v in set(st.views()))
        missing = [v for v in self.spec.views if coverage[v] == 0]
        if missing:
            raise ValueError(
                f"config views {missing} do not occur at all in {self.cfg.data.dataset!r}"
            )
        logger.info(
            "rwma data: %d studies, %d patients; view coverage %s",
            len(studies),
            len({st.patient_id for st in studies}),
            {v: coverage[v] for v in self.spec.views},
        )
        return refs, base

    def _exclude_loops(self, studies) -> tuple[list, dict[str, Any]]:
        """``exclude_loops``: remove the listed loops from the studies; a study with no
        loop left is removed too. A listed identifier that is not in the data, or that
        occurs in more than one loop, is an error (wrong dataset or typo); the error
        message gives counts, not identifiers. The removed loops, the patients whose
        studies were all removed and the number of removed studies go into the run record
        (task identity); the reasons are in the config.
        """
        wanted = set(self.tcfg.exclude_loops)
        seen = Counter(
            lp.loop_id for st in studies for lp in st.loops if lp.loop_id in wanted
        )
        absent = len(wanted - set(seen))
        repeated = sum(n > 1 for n in seen.values())
        if absent or repeated:
            raise ValueError(
                f"exclude_loops: {absent} identifiers are not in the data, {repeated} occur "
                "in more than one loop; the list must match the loop identifiers of this dataset"
            )
        kept, dropped = [], []
        for st in studies:
            loops = tuple(lp for lp in st.loops if lp.loop_id not in wanted)
            if not loops:
                dropped.append(st)
            elif len(loops) < len(st.loops):
                kept.append(st.with_loops(loops))
            else:
                kept.append(st)
        left = {st.patient_id for st in kept}
        info = {
            "loops": sorted(wanted),
            "dropped_patients": sorted({st.patient_id for st in dropped} - left),
            "dropped_studies": len(dropped),
        }
        logger.info(
            "exclude_loops: removed %d loops; studies with no loop left %d, patients %d",
            len(wanted),
            len(dropped),
            len(info["dropped_patients"]),
        )
        return kept, info

    def _report_groups(self, studies) -> dict[str, list[str]] | None:
        """``report_groups``: patients per group; a patient is in a group if one of the
        loops in the task's views has ``quality[quality]`` equal to ``equals``. Membership
        goes into the run record (task identity); the analysis builds its descriptive
        subgroup tables from it. A key that no loop has, or an empty group, is an error."""
        groups = self.tcfg.report_groups
        if not groups:
            return None
        views = set(self.spec.views)
        loops = [
            (st.patient_id, lp) for st in studies for lp in st.loops if lp.view in views
        ]
        out: dict[str, list[str]] = {}
        for name, rule in groups.items():
            key, value = rule["quality"], rule["equals"]
            if not any(key in lp.quality for _, lp in loops):
                raise ValueError(f"report_groups.{name}: no loop has quality[{key!r}]")
            members = sorted({pid for pid, lp in loops if lp.quality.get(key) == value})
            if not members:
                raise ValueError(
                    f"report_groups.{name}: no patient has quality[{key!r}] == {value!r}"
                )
            out[name] = members
        logger.info("subgroups: %s", {n: len(m) for n, m in out.items()})
        return out

    def _wrap_source(self, base: StudySource, studies) -> StudySource:
        c = self.tcfg.cache
        size, crop = self.cfg.data.image_size, c.get("crop", "sector")
        if not c.get("enabled", False):
            return PreprocessedSource(base, size, crop)
        cache = FrameCache(base, c.get("root", DEFAULT_CACHE_ROOT), size, crop)
        report = cache.build(studies, workers=int(c.get("workers", 4)))
        cache.verify(studies)
        logger.info("cache %s: %s", cache.dir, report)
        return cache

    def provenance(self) -> dict[str, Any]:
        """Identity record: ontology, label files and cache (after build_data); the loops
        and patients removed by ``exclude_loops``; the patients removed by
        ``require_all_views``; the patients of the subgroups if ``report_groups`` is set."""
        out: dict[str, Any] = {
            "ontology": {
                "id": self.onto.id,
                "source": self.onto.source,
                "sha256": self.onto.sha256,
            }
        }
        if self.tcfg.order_control:  # definition of the positive control
            out["order_control"] = {
                "unit": ORDER_UNIT,
                "states": list(STATES),
                "eval_shuffle_seed": EVAL_SHUFFLE_SEED,
            }
        base = getattr(self, "_base", None)
        if base is None:
            return out
        out["label_files"] = {p: sha256_file(p) for p in base.label_files()}
        source = self._source
        out["cache"] = (
            {
                "key": source.key,
                "dir": str(source.dir),
                "identity": source.identity,
                "index_sha256": sha256_file(source.dir / "index.json"),
            }
            if isinstance(source, FrameCache)
            else None
        )
        if getattr(self, "_exclusion", None) is not None:
            out["exclusion"] = self._exclusion
        if getattr(self, "_cohort", None) is not None:
            out["cohort"] = self._cohort
        if getattr(self, "_groups", None) is not None:
            out["groups"] = self._groups
        return out

    def set_eval_options(self, options: dict[str, Any]) -> None:
        """``frame_order`` (``original`` | ``shuffled`` | ``reversed``; required); with
        ``shuffled`` only, ``shuffle_seed`` (default 0) and ``permutations`` (K, default 1);
        ``logits`` (default false).

        The normalized record always contains ``shuffle_seed`` for ``shuffled``;
        ``permutations`` and ``logits`` appear only if they differ from the default, so
        that records and analysis definitions without them stay unchanged."""
        if not options:
            self.eval_options = {}
            return
        if self.tcfg.order_control:
            raise ValueError("rwma: the order_control task takes no evaluation options")
        unknown = set(options) - set(EVAL_OPTIONS)
        if unknown:
            raise ValueError(f"rwma: unknown evaluation option {sorted(unknown)}")
        order = options.get("frame_order")
        if order not in FRAME_ORDERS:
            raise ValueError(
                f"rwma: frame_order {order!r}; expected one of {FRAME_ORDERS}"
            )
        logits = options.get("logits", False)
        if not isinstance(logits, bool):
            raise ValueError(f"rwma: logits must be true or false ({logits!r})")
        if order != "shuffled":
            for key in ("shuffle_seed", "permutations"):
                if key in options:
                    raise ValueError(
                        f"rwma: {key} is only allowed with frame_order: shuffled"
                    )
            normalized: dict[str, Any] = {"frame_order": order}
        else:
            seed = options.get("shuffle_seed", 0)
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError(
                    f"rwma: shuffle_seed must be a non-negative integer ({seed!r})"
                )
            k = options.get("permutations", 1)
            if (
                isinstance(k, bool)
                or not isinstance(k, int)
                or not 1 <= k <= MAX_PERMUTATIONS
            ):
                raise ValueError(
                    f"rwma: permutations must be an integer from 1 to {MAX_PERMUTATIONS} "
                    f"({k!r})"
                )
            normalized = {"frame_order": "shuffled", "shuffle_seed": seed}
            if k > 1:
                normalized["permutations"] = k
        if logits:
            normalized["logits"] = True
        self.eval_options = normalized

    def _orders(self) -> list[tuple[str, int | None]]:
        """Frame orders of the evaluation: (order, ``shuffle_seed``); the first one is
        used for ``predictions.csv`` and the metrics."""
        opts = self.eval_options
        order = opts.get("frame_order", "original")
        if order != "shuffled":
            return [(order, None)]
        first = opts["shuffle_seed"]
        return [("shuffled", first + k) for k in range(opts.get("permutations", 1))]

    def subject_strata(self, refs) -> dict[str, str]:
        """Patient -> ``pos`` / ``neg`` / ``unlabeled`` (any abnormal unit, training level)."""
        state: dict[str, str] = {}
        for ref in refs:
            positive = self.spec.subject_positive(ref.payload)
            current = state.get(ref.subject_id, "unlabeled")
            if positive is True or current == "pos":
                state[ref.subject_id] = "pos"
            elif positive is False:
                state[ref.subject_id] = "neg"
            else:
                state[ref.subject_id] = current
        return state

    def _loader(self, refs, source, train: bool) -> DataLoader:
        d = self.cfg.data
        dataset = RwmaDataset(refs, source, self.spec, d.image_size, train=train)
        if self.tcfg.order_control:  # two examples per study (ordered, shuffled)
            dataset = OrderControlDataset(dataset, run_seed=self.cfg.seed)
        return DataLoader(
            dataset,
            batch_size=d.batch_size,
            shuffle=train,
            num_workers=d.num_workers,
            collate_fn=rwma_collate,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=d.num_workers > 0,
        )

    def build_dataloaders(self, refs_by_subset, loader):
        return {
            name: self._loader(refs, loader, train=name == "train")
            for name, refs in refs_by_subset.items()
            if refs
        }

    # ------------------------------------------------------- model and loss
    @property
    def units(self) -> list[str]:
        """Units of the model: those of the training scheme; one in the positive control."""
        return [ORDER_UNIT] if self.tcfg.order_control else list(self.spec.units)

    def build_model(self) -> nn.Module:
        return MODELS.create(
            self.cfg.model.name,
            in_channels=self.cfg.data.in_channels,
            num_classes=self.spec.n_classes,
            num_units=len(self.units),
            views=self.spec.views,
            **self.cfg.model.params,
        )

    def build_loss(self, train_refs, loader) -> nn.Module:
        self.class_weights: np.ndarray | None = None
        if self.tcfg.class_weights == "none":
            return MaskedUnitCrossEntropy()
        if self.tcfg.order_control:  # classes are balanced by construction, weight 1
            logger.info(
                "class weights: classes are balanced in the positive control, no weights"
            )
            return MaskedUnitCrossEntropy()
        counts = np.zeros(self.spec.n_classes)
        for ref in train_refs:  # training split only
            study = ref.payload
            present = np.array([bool(study.loops_for(v)) for v in self.spec.views])
            labels, valid = self.spec.encode_labels(study)
            keep = valid & self.spec.visible_any(present)
            counts += np.bincount(labels[keep], minlength=self.spec.n_classes)
        weights = np.where(
            counts > 0, counts.sum() / (len(counts) * np.maximum(counts, 1)), 0.0
        )
        logger.info(
            "class weights (from the training split): %s, counts %s",
            weights.round(3),
            counts,
        )
        self.class_weights = weights  # the validation loss uses the same objective
        return MaskedUnitCrossEntropy(torch.tensor(weights, dtype=torch.float32))

    # ----------------------------------------------------------- training step
    def _inputs(self, batch, device, augment: bool) -> dict[str, Any]:
        clips = batch["clips"].to(device, non_blocking=True).float().div_(255.0)
        if augment and self.tcfg.augment.get("intensity", 0.0) > 0:
            s = float(self.tcfg.augment["intensity"])
            b = clips.shape[0]
            gain = 1 + (torch.rand(b, 1, 1, 1, 1, device=device) * 2 - 1) * s
            bias = (torch.rand(b, 1, 1, 1, 1, device=device) * 2 - 1) * s / 2
            clips = (clips * gain + bias).clamp_(0, 1)
        views = {v: clips[:, i].unsqueeze(2) for i, v in enumerate(self.spec.views)}
        return {
            "views": views,
            "view_mask": batch["view_mask"].to(device),
            "time_mask": batch["time_mask"].to(device),
        }

    def prepare_batch(self, batch, device):
        targets = (batch["labels"].to(device), batch["label_mask"].to(device))
        return (
            self._inputs(batch, device, augment=True),
            targets,
            batch["clips"].shape[0],
        )

    def forward(self, model, inputs):
        return model(**inputs)

    def compute_loss(self, loss_fn, outputs, targets):
        labels, mask = targets
        if not bool(mask.any()):
            return None
        return loss_fn(outputs, labels, mask)

    @torch.no_grad()
    def _predict(
        self,
        model,
        loader,
        device,
        orders: list[tuple[str, int | None]] | None = None,
    ) -> list[dict[str, Any]]:
        """One output per frame order (``_orders``; the original order if not given):
        probabilities and pre-softmax logits; labels, mask and meta are shared. Every
        batch is read once; a changed order is applied to a copy of the clips (shuffling
        uses ``shuffle_seed`` and the run seed). The model is in evaluation mode, so the
        orders do not affect each other's output."""
        orders = orders or [("original", None)]
        model.eval()
        probs: list[list[torch.Tensor]] = [[] for _ in orders]
        logits: list[list[torch.Tensor]] = [[] for _ in orders]
        labels, masks, view_masks, metas = [], [], [], []
        for batch in loader:
            for i, (order, seed) in enumerate(orders):
                view = batch
                if order == "shuffled":
                    view = {**batch, "clips": batch["clips"].clone()}
                    shuffle_frames(view, self.spec.views, seed, self.cfg.seed)
                elif order == "reversed":
                    view = {**batch, "clips": batch["clips"].clone()}
                    reverse_frames(view, self.spec.views)
                elif order != "original":
                    raise ValueError(f"rwma: unknown frame order {order!r}")
                out = model(**self._inputs(view, device, augment=False))
                probs[i].append(torch.softmax(out.float(), dim=-1).cpu())
                logits[i].append(out.float().cpu())
            labels.append(batch["labels"])
            masks.append(batch["label_mask"])
            view_masks.append(batch["view_mask"])
            metas += batch["meta"]
        shared = {
            "labels": torch.cat(labels).numpy(),
            "mask": torch.cat(masks).numpy(),
            "view_mask": torch.cat(view_masks).numpy(),
            "meta": metas,
        }
        return [
            {**shared, "probs": torch.cat(p).numpy(), "logits": torch.cat(lg).numpy()}
            for p, lg in zip(probs, logits, strict=True)
        ]

    def validate(self, model, loader, device) -> dict[str, float]:
        shuffled = self.tcfg.train_frame_order == "shuffled"
        orders = [("shuffled", 0)] if shuffled else None
        out = self._predict(model, loader, device, orders)[0]
        mask = out["mask"]
        if not mask.any():
            return {
                "val_loss": float("nan"),
                "val_loss_unweighted": float("nan"),
                "val_macro_f1": float("nan"),
                "val_auroc": float("nan"),
            }
        p = out["probs"][mask]
        y = out["labels"][mask]
        nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1))
        # val_loss is the same objective as in training (weighted mean with class weights);
        # the unweighted value rewards the majority class, so it is recorded separately.
        w = getattr(self, "class_weights", None)
        w = np.ones_like(nll) if w is None else w[y]
        loss = float((w * nll).sum() / max(w.sum(), 1e-12))
        df = pd.DataFrame(
            {
                "patient_id": np.repeat(
                    [m["patient_id"] for m in out["meta"]], mask.shape[1]
                )[mask.ravel()],
                "study_id": np.repeat(
                    [m["study_id"] for m in out["meta"]], mask.shape[1]
                )[mask.ravel()],
                "unit": np.tile(self.units, len(mask))[mask.ravel()],
                "y_true": y,
                "y_pred": p.argmax(-1),
                "p_abnormal": 1 - p[:, 0],
                "evaluable": True,
            }
        )
        return {
            "val_loss": loss,
            "val_loss_unweighted": float(nll.mean()),
            "val_macro_f1": stats.pooled_macro_f1(df, self.spec.n_classes),
            "val_auroc": stats.auroc(df),
        }

    # ------------------------------------------------------------ evaluation
    def logit_columns(self) -> list[str]:
        """Value columns of ``logits.csv``: the class logits and ``z_abnormal``."""
        return [f"{LOGIT_PREFIX}{c}" for c in self.grading.classes] + [Z_COLUMN]

    def _prediction_rows(self, out, refs) -> pd.DataFrame:
        """Prediction rows, with the logit columns (``logit_columns``) at the end:
        ``predictions.csv`` is written without them (its format does not change)."""
        spec, onto, grading = self.spec, self.onto, self.grading
        a = self.tcfg.anatomy
        by_study = {
            (ref.payload.patient_id, ref.payload.study_id): ref.payload for ref in refs
        }
        k = spec.n_classes
        rows: list[dict[str, Any]] = []
        logit_names = self.logit_columns()[:-1]
        all_z = z_abnormal(out["logits"])  # [N, U]

        def row(
            scheme,
            level,
            study,
            unit,
            score,
            pred,
            p_cls,
            visible,
            projected,
            exception,
            l_cls,
            z,
        ):
            cls = grading.encode(score)
            return {
                "scheme": scheme,
                "level": level,
                "patient_id": study.patient_id,
                "study_id": study.study_id,
                "unit": unit,
                "truth_score": score.value,
                "y_true": np.nan if cls is None else cls,
                "y_pred": int(pred),
                **{f"p_{grading.classes[j]}": float(p_cls[j]) for j in range(k)},
                "p_abnormal": float(1 - p_cls[0]),
                "visible": bool(visible),
                "evaluable": bool(cls is not None and visible),
                "projected": bool(projected),
                "exception": bool(exception),
                "label_source": study.labels.source.value,
                **{logit_names[j]: float(l_cls[j]) for j in range(k)},
                Z_COLUMN: float(z),
            }

        for i, meta in enumerate(out["meta"]):
            study = by_study[(meta["patient_id"], meta["study_id"])]
            probs = out["probs"][i]  # [U, K]
            logits, zs = out["logits"][i], all_z[i]  # [U, K], [U]
            visible = spec.visible_any(out["view_mask"][i])
            truth = spec.unit_scores(study)
            exc_units = spec.exception_units(study)
            pred = probs.argmax(-1)
            for j, u in enumerate(spec.units):
                rows.append(
                    row(
                        spec.train_scheme,
                        "train",
                        study,
                        u,
                        truth[u],
                        pred[j],
                        probs[j],
                        visible[j],
                        False,
                        u in exc_units,
                        logits[j],
                        zs[j],
                    )
                )

            idx = {u: j for j, u in enumerate(spec.units)}
            for scheme in spec.eval_schemes:
                if scheme == spec.train_scheme:
                    continue
                parent = onto.projection_map(spec.train_scheme, scheme)
                agg = onto.aggregate(
                    truth, spec.train_scheme, scheme, a.aggregation, a.min_coverage
                )
                for e in onto.units[scheme]:
                    kids = [idx[u] for u in spec.units if parent[u] == e]
                    # Contract of an upper-scheme row: the class is the worst predicted class of
                    # the sub-units (the true value also takes the worst grade); the probabilities
                    # are those of the sub-unit with the highest abnormal probability, so
                    # p_abnormal is the largest sub-unit P(abnormal) (AUROC). With 3+ classes
                    # y_pred may differ from the argmax of these probabilities; in the binary
                    # task both rules pick the same sub-unit.
                    worst = max(kids, key=lambda j: probs[j, 1:].sum())
                    rows.append(
                        row(
                            scheme,
                            "eval",
                            study,
                            e,
                            agg[e],
                            pred[kids].max(),
                            probs[worst],
                            visible[kids].any(),
                            False,
                            any(spec.units[j] in exc_units for j in kids),
                            logits[worst],
                            zs[worst],
                        )
                    )

            if spec.output_map and spec.output_map != spec.train_scheme:
                lab = study.labels
                exc = lab.exceptions if lab.exception_scheme == spec.output_map else {}
                parent = onto.projection_map(spec.output_map, spec.train_scheme)
                for f, (score, is_proj) in spec.output_truth(study).items():
                    j = idx.get(parent[f]) if parent[f] is not None else None
                    p_cls = probs[j] if j is not None else np.full(k, np.nan)
                    rows.append(
                        row(
                            spec.output_map,
                            "output_map",
                            study,
                            f,
                            score,
                            pred[j] if j is not None else -1,
                            p_cls,
                            j is not None and visible[j],
                            is_proj,
                            f in exc,
                            logits[j] if j is not None else np.full(k, np.nan),
                            zs[j] if j is not None else np.nan,
                        )
                    )
        return pd.DataFrame(rows)

    @torch.no_grad()
    def evaluate(self, model, test_refs, loader, out_dir, device, n_boot):
        opts = self.eval_options
        orders = self._orders()
        outs = self._predict(
            model, self._loader(test_refs, loader, train=False), device, orders
        )
        out = outs[0]
        if self.tcfg.order_control:
            return self._evaluate_order_control(out, test_refs, out_dir, n_boot)
        logit_cols = self.logit_columns()
        full = self._prediction_rows(out, test_refs)
        df = full.drop(columns=logit_cols)
        df.to_csv(out_dir / "predictions.csv", index=False)
        if opts.get("logits"):
            full[ROW_KEYS + logit_cols].to_csv(out_dir / "logits.csv", index=False)
        if len(orders) > 1:  # K permutations: separate rows, with logits
            perms = pd.concat(
                [
                    (full if i == 0 else self._prediction_rows(o, test_refs)).assign(
                        shuffle_seed=seed
                    )
                    for i, ((_, seed), o) in enumerate(zip(orders, outs, strict=True))
                ],
                ignore_index=True,
            )
            perms = perms[["shuffle_seed", *full.columns]]
            perms.to_csv(out_dir / "permutations.csv", index=False)

        seed = self.tcfg.bootstrap_seed
        schemes = [self.spec.train_scheme] + [
            s for s in self.spec.eval_schemes if s != self.spec.train_scheme
        ]
        if self.spec.output_map and self.spec.output_map not in schemes:
            schemes.append(self.spec.output_map)
        by_scheme, per_unit = {}, []
        for scheme in schemes:
            part = df[df["scheme"] == scheme]
            by_scheme[scheme] = stats.summarize(
                part, self.spec.n_classes, self.grading.ordinal, n_boot, seed
            )
            by_scheme[scheme]["level"] = part["level"].iloc[0]
            per_unit.append(
                stats.per_unit_table(part, self.spec.n_classes).assign(scheme=scheme)
            )
        pd.concat(per_unit).to_csv(out_dir / "per_unit.csv", index=False)

        primary = self.tcfg.anatomy.primary_scheme
        om = df[df["level"] == "output_map"]
        overall = {
            "primary_scheme": primary,
            "n": by_scheme[primary]["n_patients"],
            **by_scheme[primary],
        }
        counts = {
            "test_studies": stats.n_studies(df),
            "exception_units": int(df.loc[df["level"] == "train", "exception"].sum()),
            # units whose region label the exception changes (any_abnormal ↔ region_score)
            "exception_changed_units": sum(
                len(self.spec.exception_changed_units(r.payload)) for r in test_refs
            ),
            "exception_policy": self.tcfg.anatomy.exception_policy,
            "output_map_projected_rows": int(om["projected"].sum()),
            "output_map_exception_rows": int(om["exception"].sum()),
        }
        notes = [
            "No threshold: prediction = argmax.",
            f"Primary level: {primary}.",
        ]
        upper = [s for s in self.spec.eval_schemes if s != self.spec.train_scheme]
        if upper and self.spec.n_classes > 2:
            notes.append(
                f"In {', '.join(upper)} rows the prediction is the worst predicted class of the "
                "sub-units and the probabilities are those of the sub-unit with the highest "
                "abnormal probability; the prediction may not be their argmax."
            )
        if len(om):
            notes.append(
                f"The {self.spec.output_map} map is a projection of the {self.spec.train_scheme} "
                "predictions; its metrics repeat the regional results, except exception rows."
            )
        if self.tcfg.exploratory:
            notes.append("Exploratory result (public dataset).")
        if opts:
            notes.append(f"Evaluation option: {opts}; output is separate from eval/.")
        if len(orders) > 1:
            notes.append(
                f"{len(orders)} permutations (shuffle_seed {orders[0][1]}–"
                f"{orders[-1][1]}) are in permutations.csv; predictions.csv and the metrics "
                f"are those of shuffle_seed {orders[0][1]}."
            )
        if opts.get("logits"):
            notes.append(
                "logits.csv: pre-softmax logits and z_abnormal = log P(abnormal) − "
                "log P(normal); rows are in the same order as in predictions.csv."
            )
        return {
            "overall": overall,
            "by_scheme": by_scheme,
            "counts": counts,
            "notes": notes,
        }

    def _evaluate_order_control(
        self, out, test_refs, out_dir, n_boot
    ) -> dict[str, Any]:
        """Evaluation of the positive control: one row per example, a single level
        (``frame_order``); metrics come from the same functions as for RWMA."""
        df = order_prediction_rows(out, test_refs, self.grading)
        df.to_csv(out_dir / "predictions.csv", index=False)
        k = self.spec.n_classes
        summ = stats.summarize(
            df, k, self.grading.ordinal, n_boot, self.tcfg.bootstrap_seed
        )
        # number of studies, not examples: the two states are the same study
        summ["n_studies"] = stats.n_studies(
            df.assign(study_id=df["study_id"].str.rsplit("#", n=1).str[0])
        )
        summ["level"] = "train"
        stats.per_unit_table(df, k).assign(scheme=ORDER_SCHEME).to_csv(
            out_dir / "per_unit.csv", index=False
        )
        notes = [
            "Positive control: the task is whether a clip is ordered or shuffled; "
            "RWMA labels are not used.",
            "Each study gives two examples (ordered and shuffled); p_abnormal = P(shuffled).",
            "No threshold: prediction = argmax.",
        ]
        if self.tcfg.exploratory:
            notes.append("Exploratory result (public dataset).")
        return {
            "overall": {
                "primary_scheme": ORDER_SCHEME,
                "n": summ["n_patients"],
                **summ,
            },
            "by_scheme": {ORDER_SCHEME: summ},
            "counts": {"test_studies": len(test_refs), "test_examples": int(len(df))},
            "notes": notes,
        }
