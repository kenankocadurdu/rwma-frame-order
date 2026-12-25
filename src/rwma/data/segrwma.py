"""Adapter for the 2D mode of SegRWMA (``data/SegRWMA/extracted_2d``).

* Labels: ``wall_motion_gt.xlsx``; 18 cells per patient (6 walls x basal/mid/apical),
  in the ``segrwma18`` scheme. A cell with ``1`` -> ``ABNORMAL_UNGRADED``, empty ->
  ``NORMAL`` (empty = normal is an assumption: it agrees with the totals but has not
  been confirmed with a data dictionary). The whole row is kept without loss in
  ``raw_labels``.
* Video: ``patientN-2D-{A2C,A3C,A4C}_image.nii.gz``, uint8 ``[x, y, t]`` ->
  ``[t, y, x]``, flipped vertically to the standard echo orientation (``to_display``).
  The voxel spacing is 1x1x1: physical size and fps are unknown (None).
* Label mask (wall contour, about 6 frames per video): the labeled frames are computed
  once when the cache is built; mask and image sizes must match.
* A patient without 2D files (in the xlsx, but no video) is not in the study list; the
  number of such patients is reported. LVO and MCE are out of scope.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from medai.data.registry import DATASETS
from rwma.data.base import StudySource, study_refs
from rwma.schema import LabelSource, Loop, MotionScore, PhaseSource, Study, UnitLabels

__all__ = ["SegRwmaSource", "read_segrwma", "to_display"]

logger = logging.getLogger("rwma.segrwma")

DEFAULT_ROOT = "data/SegRWMA/extracted_2d"
# xlsx column order: 6 walls x 3 levels (wall is the outer loop).
_WALLS = (
    "anterior",
    "anteroseptal",
    "inferoseptal",
    "inferior",
    "inferolateral",
    "anterolateral",
)
_LEVELS = ("basal", "mid", "apical")
UNITS = tuple(f"{w}_{lv}" for w in _WALLS for lv in _LEVELS)
_FILE = re.compile(r"patient(\d+)-2D-(A[234]C)_image\.nii\.gz$")
MAPPING_VERSION = "segrwma-xlsx@v1 (1=ABNORMAL_UNGRADED, empty=NORMAL)"


def to_display(volume: np.ndarray) -> np.ndarray:
    """NIfTI ``[x, y, t]`` -> ``[t, y, x]``, standard echo orientation (sector apex on top).

    The y axis is stored reversed in the file: a transpose alone puts the apex at the
    bottom. Masks must be flipped with the same function.
    """
    return np.ascontiguousarray(np.flip(np.transpose(volume, (2, 1, 0)), axis=1))


class SegRwmaSource(StudySource):
    # The cache key contains this version, not a hash of the adapter code: increase it with
    # every change that affects the frames or the list of labeled frames. Version 3: frames
    # in standard echo orientation (sector apex on top), and the source fingerprint of a
    # cache entry includes the mask.
    version = "3"

    def __init__(self, root: str | Path = DEFAULT_ROOT) -> None:
        super().__init__("segrwma_2d")
        self.root = Path(root)

    def label_files(self) -> list[str]:
        return [str(self.root / "wall_motion_gt.xlsx")]

    def fingerprint(self, loop: Loop) -> dict[str, Any]:
        fp = super().fingerprint(loop)
        if (
            loop.mask_path is not None
        ):  # labeled frames come from the mask (loop_extras)
            st = Path(loop.mask_path).stat()
            fp.update(
                mask_path=loop.mask_path,
                mask_size=st.st_size,
                mask_mtime_ns=st.st_mtime_ns,
            )
        return fp

    def read_frames(self, study: Study, loop: Loop) -> np.ndarray:
        data = np.asanyarray(nib.load(loop.path).dataobj)
        if data.ndim != 3:
            raise ValueError(f"{loop.path}: expected [x, y, t], got {data.shape}")
        return to_display(data).astype(np.uint8)

    def loop_extras(self, study: Study, loop: Loop) -> dict[str, Any]:
        if loop.mask_path is None:
            return {}
        img = nib.load(loop.path)
        mask = nib.load(loop.mask_path)
        if img.shape != mask.shape:
            raise ValueError(
                f"{loop.loop_id}: image {img.shape} and mask {mask.shape} do not match"
            )
        data = np.asanyarray(mask.dataobj)
        labeled = np.nonzero(data.reshape(-1, data.shape[-1]).any(axis=0))[0]
        return {"labeled_frames": [int(i) for i in labeled]}


def read_segrwma(root: str | Path = DEFAULT_ROOT) -> tuple[list[Study], dict[str, Any]]:
    root = Path(root)
    df = pd.read_excel(root / "wall_motion_gt.xlsx", header=None)
    body = df.iloc[2:, :20]
    body = body[body[0].notna()]

    files: dict[int, dict[str, Path]] = {}
    for p in sorted((root / "wallMotion").glob("*_image.nii.gz")):
        m = _FILE.match(p.name)
        if m:
            files.setdefault(int(m.group(1)), {})[m.group(2)] = p

    studies: list[Study] = []
    no_video = 0
    for _, row in body.iterrows():
        pid_num = int(str(row[0]).replace("patient", ""))
        cells = row.iloc[2:20].tolist()
        values = {
            u: (MotionScore.ABNORMAL_UNGRADED if pd.notna(c) else MotionScore.NORMAL)
            for u, c in zip(UNITS, cells, strict=True)
        }
        views = files.get(pid_num, {})
        if not views:
            no_video += 1
            continue
        loops = []
        for view, path in sorted(views.items()):
            mask = path.with_name(path.name.replace("_image", "_label"))
            loops.append(
                Loop(
                    loop_id=f"patient{pid_num}-2D-{view}",
                    view=view,
                    n_frames=int(nib.load(path).shape[-1]),
                    path=str(path),
                    fps=None,
                    phase_source=PhaseSource.UNKNOWN,
                    mask_path=str(mask) if mask.exists() else None,
                )
            )
        raw = {"rwma": None if pd.isna(row[1]) else int(row[1])}
        raw.update(
            {u: (None if pd.isna(c) else c) for u, c in zip(UNITS, cells, strict=True)}
        )
        studies.append(
            Study(
                source="segrwma_2d",
                patient_id=f"patient{pid_num}",
                study_id=f"patient{pid_num}",
                loops=tuple(loops),
                labels=UnitLabels(
                    scheme="segrwma18",
                    values=values,
                    source=LabelSource.DATA_OWNER,
                    mapping_version=MAPPING_VERSION,
                ),
                raw_labels=raw,
            )
        )
    report = {
        "xlsx_patients": int(len(body)),
        "studies": len(studies),
        "no_2d_video": no_video,
    }
    return studies, report


@DATASETS.register("segrwma_2d")
def build_segrwma_2d(data_cfg):
    """``data.root`` (default ``data/SegRWMA/extracted_2d``); ``params.max_patients`` is
    only for quick trials (the first N patients, deterministic)."""
    root = data_cfg.root or DEFAULT_ROOT
    studies, report = read_segrwma(root)
    limit = data_cfg.params.get("max_patients")
    if limit:
        studies = sorted(studies, key=lambda s: int(s.patient_id[7:]))[: int(limit)]
        report["max_patients"] = int(limit)
    logger.info("SegRWMA 2D: %s", report)
    return study_refs(studies), SegRwmaSource(root)
