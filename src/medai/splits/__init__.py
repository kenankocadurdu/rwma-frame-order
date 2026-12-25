"""Leak-free, reproducible train / val / test splitting.

Splitting is always at the **subject** level: every sample from a given subject
lands in exactly one subset, so frames/views of the same patient never leak
across train and test. The resulting :class:`SplitManifest` is written to the
run directory so a split is auditable and reproducible.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from medai.config import DataConfig, SplitConfig
from medai.data.base import SampleRef

__all__ = [
    "SplitManifest",
    "SplitValidationError",
    "subject_level_split",
    "kfold_subjects",
    "stratified_kfold_subjects",
    "build_manifest",
    "validate_manifest",
    "partition_refs",
]

logger = logging.getLogger("medai.splits")

_SUBSETS = ("train", "val", "test")


class SplitValidationError(ValueError):
    """A split manifest is inconsistent with the dataset it is applied to."""


@dataclass(frozen=True)
class SplitManifest:
    """Subject ids assigned to each subset.

    ``dataset`` names the dataset the manifest was built for (``None`` for
    manifests written before it was recorded); ``info`` records how it was built
    (strategy, seed, fold, per-subset stratum counts).
    """

    train: list[str]
    val: list[str]
    test: list[str]
    dataset: str | None = None
    info: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> SplitManifest:
        return cls(**json.loads(Path(path).read_text()))

    def counts(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    def subset_of(self) -> dict[str, str]:
        """Subject -> subset name."""
        return {s: name for name in _SUBSETS for s in getattr(self, name)}


def _unique_subjects(subjects: list[str]) -> list[str]:
    # Deterministic order, de-duplicated.
    return sorted(dict.fromkeys(subjects))


def subject_level_split(
    subjects: list[str],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> SplitManifest:
    """Random subject-level split into train / val / test."""
    uniq = _unique_subjects(subjects)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n = len(uniq)
    n_test = int(round(n * test_fraction))
    n_val = int(round(n * val_fraction))
    test_idx = perm[:n_test]
    val_idx = perm[n_test : n_test + n_val]
    train_idx = perm[n_test + n_val :]
    pick = lambda idx: sorted(uniq[i] for i in idx)  # noqa: E731
    return SplitManifest(train=pick(train_idx), val=pick(val_idx), test=pick(test_idx))


def kfold_subjects(
    subjects: list[str],
    n_folds: int,
    fold: int,
    val_fraction: float,
    seed: int,
) -> SplitManifest:
    """Subject-level k-fold: ``fold`` is the test fold; val is carved from train."""
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds}), got {fold}.")
    uniq = _unique_subjects(subjects)
    rng = np.random.default_rng(seed)
    perm = [uniq[i] for i in rng.permutation(len(uniq))]
    folds = [perm[i::n_folds] for i in range(n_folds)]
    test = sorted(folds[fold])
    rest = [s for i, f in enumerate(folds) if i != fold for s in f]
    n_val = int(round(len(rest) * val_fraction))
    val = sorted(rest[:n_val])
    train = sorted(rest[n_val:])
    return SplitManifest(train=train, val=val, test=test)


def stratified_kfold_subjects(
    subjects: list[str],
    strata: dict[str, str],
    n_folds: int,
    fold: int,
    val_fraction: float,
    seed: int,
) -> SplitManifest:
    """Subject-level k-fold that keeps each stratum's share similar per fold.

    ``fold`` is the test fold; validation subjects are carved from the remaining
    folds per stratum (``round(n_stratum * val_fraction)``). Subjects of each
    stratum are shuffled and dealt round-robin, continuing the deal across
    strata so fold sizes stay balanced.
    """
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds}), got {fold}.")
    uniq = _unique_subjects(subjects)
    missing = [s for s in uniq if s not in strata]
    if missing:
        raise SplitValidationError(
            f"{len(missing)} subjects have no stratum (e.g. {missing[:3]})."
        )
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[str]] = {}
    for s in uniq:
        by_stratum.setdefault(str(strata[s]), []).append(s)

    folds: list[list[str]] = [[] for _ in range(n_folds)]
    slot = 0
    for key in sorted(by_stratum):
        members = by_stratum[key]
        for i in rng.permutation(len(members)):
            folds[slot % n_folds].append(members[i])
            slot += 1

    test = sorted(folds[fold])
    rest = [s for i, f in enumerate(folds) if i != fold for s in f]
    val: list[str] = []
    for key in sorted(by_stratum):
        in_rest = [s for s in rest if str(strata[s]) == key]
        n_val = int(round(len(in_rest) * val_fraction))
        val += [in_rest[i] for i in rng.permutation(len(in_rest))[:n_val]]
    val_set = set(val)
    train = sorted(s for s in rest if s not in val_set)
    return SplitManifest(train=train, val=sorted(val), test=test)


def _stratum_counts(
    manifest: SplitManifest, strata: dict[str, str]
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for name in _SUBSETS:
        counts = Counter(str(strata[s]) for s in getattr(manifest, name))
        out[name] = dict(sorted(counts.items()))
    return out


def build_manifest(
    data_cfg: DataConfig,
    subjects: list[str],
    seed: int,
    strata: dict[str, str] | None = None,
) -> SplitManifest:
    """Build a split manifest according to ``data_cfg.split``.

    A frozen manifest file (``split.manifest``) is loaded as-is (a missing file
    is an error); otherwise the manifest is generated and tagged with the
    dataset name and build info.
    ``strata`` (subject -> stratum) is required by ``stratified_kfold``.
    """
    split: SplitConfig = data_cfg.split
    if split.manifest:
        if not Path(split.manifest).is_file():
            # A typo must not silently turn a frozen split into a fresh one.
            raise FileNotFoundError(f"split.manifest not found: {split.manifest}")
        return SplitManifest.load(split.manifest)
    info: dict[str, Any] = {"strategy": split.strategy, "seed": seed}
    if split.strategy == "kfold":
        manifest = kfold_subjects(
            subjects, split.n_folds, split.fold, split.val_fraction, seed
        )
        info.update(n_folds=split.n_folds, fold=split.fold)
    elif split.strategy == "stratified_kfold":
        if strata is None:
            raise ValueError(
                "strategy='stratified_kfold' needs subject strata, which this "
                "task does not provide."
            )
        manifest = stratified_kfold_subjects(
            subjects, strata, split.n_folds, split.fold, split.val_fraction, seed
        )
        info.update(n_folds=split.n_folds, fold=split.fold)
    elif split.strategy == "random":
        manifest = subject_level_split(
            subjects, split.val_fraction, split.test_fraction, seed
        )
    else:
        raise ValueError(f"Unknown split strategy {split.strategy!r}.")
    if strata is not None:
        info["strata"] = _stratum_counts(manifest, strata)
    return replace(manifest, dataset=data_cfg.dataset, info=info)


def validate_manifest(
    manifest: SplitManifest,
    subjects: list[str],
    dataset: str,
    allow_unassigned: bool = False,
) -> dict[str, int]:
    """Check a manifest against the dataset's subjects before it is used.

    Errors: a subject in two subsets, a manifest subject absent from the data,
    a manifest built for another dataset, and (unless ``allow_unassigned``) a
    data subject that no subset covers. Returns counts incl. ``unassigned``.
    """
    seen: dict[str, str] = {}
    for name in _SUBSETS:
        for s in getattr(manifest, name):
            if s in seen:
                raise SplitValidationError(
                    f"subject {s!r} is in both {seen[s]!r} and {name!r}."
                )
            seen[s] = name
    if manifest.dataset is not None and manifest.dataset != dataset:
        raise SplitValidationError(
            f"manifest was built for dataset {manifest.dataset!r}, not {dataset!r}."
        )
    present = set(subjects)
    unknown = sorted(set(seen) - present)
    if unknown:
        raise SplitValidationError(
            f"{len(unknown)} manifest subjects are not in the data "
            f"(e.g. {unknown[:3]})."
        )
    unassigned = sorted(present - set(seen))
    if unassigned and not allow_unassigned:
        raise SplitValidationError(
            f"{len(unassigned)} subjects are in no subset (e.g. {unassigned[:3]}); "
            "set split.allow_unassigned for a deliberate subset manifest."
        )
    if unassigned:
        logger.info("split: %d subjects left out by the manifest", len(unassigned))
    return {**manifest.counts(), "unassigned": len(unassigned)}


def partition_refs(
    refs: list[SampleRef], manifest: SplitManifest
) -> dict[str, list[SampleRef]]:
    """Split refs into train/val/test lists by their subject id.

    Refs whose subject is in no subset are left out; :func:`validate_manifest`
    decides beforehand whether that is allowed.
    """
    subset_of = manifest.subset_of()
    out: dict[str, list[SampleRef]] = {name: [] for name in _SUBSETS}
    for ref in refs:
        subset = subset_of.get(ref.subject_id)
        if subset is not None:
            out[subset].append(ref)
    return out
