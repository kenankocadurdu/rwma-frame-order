"""HMC-QU adapter (``data/HMC-QU``).

* Records: ``A4C.xlsx`` and ``A2C.xlsx``. The first row is the header, the second holds
  sub-headers; column 0 is the name, 1-6 the segments (``SEG3`` …), 7
  ``Reference Frame``, 8 ``End of Cycle``; in A4C, column 9 is the mask flag (``ü`` yes,
  ``û`` no). The empty row and the footnote at the end of A2C are skipped. A2C records
  with ``*`` in the name are HMC-QU-TAU; their videos are under
  ``HMC-QU-TAU/2CH_Extension`` (the mark and the folder match one to one).
* Name and identifier: after removing ``*`` and surrounding spaces, the name must have
  one of the forms found in the dataset. A4C: ``ES# _4CH_#``, ``ES# N_4CH_#``,
  ``ES# n_4CH_#``, ``ES#_4CH_#``. A2C (TAU included): ``ES#_CH2_#``, ``ES# N_2CH_#``,
  ``ES#_2CH_#``, ``ES# N_CH2_#``. The view code must agree with the view of the table.
  The patient identifier is the part before the view code, without spaces, ``*`` and a
  trailing ``N``/``n`` (``ES000153 n_4CH_1`` → ``ES000153``). Two different identifiers
  with the same number, or an identifier repeated within a view, are errors. There is
  one study per patient: the A4C loop and, if present, the A2C loop.
* Labels: in the ``ase17`` scheme. The segment number is read from the header
  (``SEG3`` → ``3``) and compared with the visibility in the ontology;
  ``data.params.ontology`` names the ontology (default ``rwma-anatomy@v1``) and must
  match the ontology of the task (the task checks this). ``MI`` → ``ABNORMAL_UNGRADED``
  (dataset definition: "any sign of regional wall motion abnormality"), ``non-MI`` →
  ``NORMAL``; any other value is an error. The segments of the two views are disjoint,
  so merging has no conflicts; for a patient without A2C the A2C segments stay
  ``MISSING``. The raw rows are kept without loss in ``raw_labels``.
* Video: PyAV. The frame count comes from the container header (equal to the decoded
  count in all 322 videos; checked again when the cache is built). Frames are decoded to
  RGB and converted to gray with BT.601 luma (OpenCV), with the same rule for all pixel
  formats. The frame rate is unknown (``fps=None``); the header value, codec, pixel
  format and size are in ``quality`` for information only.
* Color palette: some recordings show the B-mode image with a cyan-tinted color map
  (42 videos, in all their frames). The gray rule does not change;
  ``quality["colorized"]`` is derived from the share of color pixels in the first frame
  (a color pixel has a difference above 16 between its largest and smallest channel; a
  share above 5% means a palette). The share is in ``quality["color_share"]``; the read
  report gives the number of palette loops.
* Cycle: the columns are 1-based and End is inclusive; ``quality["cycle"]`` is the
  0-based ``(Reference−1, End−1)``. Its first frame is ED (according to the dataset
  authors; ``ed_frames``). The cycle must fit in the video; the video is not trimmed,
  and the experiment decides how the cycle is used.
* Exclusion: ``data.params.exclude_patients`` is required (write an empty list
  explicitly); an identifier that is not in the data is an error. Both loops of an
  excluded patient are dropped.
* Masks: ``LV Ground-truth Segmentation Masks/Mask_<name>.mat`` (key ``predicted``,
  ``[T, 224, 224]``); names are matched after removing all spaces and ``*``. Each mask
  must belong to exactly one A4C record, and the mask column must agree with the files.
  The number of mask frames must equal the cycle length (true for all 109 masks); the
  labeled frames are the frames of the cycle (one cycle only). The spatial mapping
  between mask and video is not documented.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pandas as pd

from medai.data.registry import DATASETS
from rwma.data.base import StudySource, check_unique_studies, study_refs
from rwma.ontology import load_ontology
from rwma.schema import LabelSource, Loop, MotionScore, PhaseSource, Study, UnitLabels

__all__ = ["HmcQuSource", "color_share", "patient_id", "read_hmcqu", "to_gray"]

logger = logging.getLogger("rwma.hmcqu")

DEFAULT_ROOT = "data/HMC-QU"
VIEWS = ("A4C", "A2C")
VIDEO_DIR = {"A4C": "HMC-QU/A4C", "A2C": "HMC-QU/A2C"}
TAU_DIR = "HMC-QU-TAU/2CH_Extension"  # A2C records with `*` in the name
MASK_DIR = "LV Ground-truth Segmentation Masks"
CODES = {"4CH": "A4C", "2CH": "A2C", "CH2": "A2C"}
# The name forms found in the dataset (after removing `*` and surrounding spaces). NAME
# finds the view code; the start of the name must match the form of the view in HEADS:
# `ES# _`, `ES# N_`, `ES# n_`, `ES#_` in A4C; `ES#_` and `ES# N_` in A2C.
NAME = re.compile(r"(?P<head>ES\d+(?: [Nn]?)?)_(?P<code>4CH|2CH|CH2)_\d+")
HEADS = {"A4C": re.compile(r"ES\d+(?: [Nn]?)?"), "A2C": re.compile(r"ES\d+(?: N)?")}
SEGMENT = re.compile(r"SEG(\d+)")
SUBHEADERS = {7: "Reference Frame", 8: "End of Cycle"}
MASK_FLAGS = {"ü": True, "û": False}  # mask column of the A4C table
SCORES = {"MI": MotionScore.ABNORMAL_UNGRADED, "non-MI": MotionScore.NORMAL}
LABEL_SCHEME = "ase17"
ONTOLOGY = "rwma-anatomy@v1"  # default of data.params.ontology
MAPPING_VERSION = (
    "hmcqu-xlsx@v1 (SEGn = ase17 n; MI=ABNORMAL_UNGRADED, non-MI=NORMAL; "
    "identifier from the record name; cycle 1-based, End inclusive)"
)
PARAMS = {"exclude_patients", "ontology"}
# Thresholds for color pixels and palette videos. With them every frame of a palette
# video is above 5% and no frame of any other video is.
COLOR_TOL = 16
COLORIZED_SHARE = 0.05


def patient_id(name: str, view: str) -> str:
    """Patient identifier from an xlsx name; ``ValueError`` if the name has no known form
    or its view code does not agree with the view of the table."""
    clean = name.replace("*", "").strip()
    m = NAME.fullmatch(clean)
    if m is None:
        raise ValueError(f"{view}.xlsx: {name!r} is not a recognized HMC-QU name")
    if CODES[m["code"]] != view:
        raise ValueError(f"{view}.xlsx: {name!r} has view code {m['code']} in its name")
    if "*" in name and view != "A2C":
        raise ValueError(
            f"{view}.xlsx: {name!r}: `*` (HMC-QU-TAU) is allowed only in A2C"
        )
    if HEADS[view].fullmatch(m["head"]) is None:
        raise ValueError(
            f"{view}.xlsx: {name!r} is not one of the {view} name forms of the dataset"
        )
    return re.sub(r"[Nn]$", "", m["head"].replace(" ", ""))


def _bound(value: Any, where: str) -> int:
    """Cycle bound: a positive integer (1-based)."""
    x = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(x) or not float(x).is_integer() or x < 1:
        raise ValueError(f"{where}: cycle bound {value!r} is not a 1-based integer")
    return int(x)


def _read_sheet(root: Path, view: str) -> tuple[list[str], list[tuple]]:
    """Segment headers and record rows; the sub-headers are checked."""
    df = pd.read_excel(root / f"{view}.xlsx")
    sub = [str(v).strip() for v in df.iloc[0].tolist()]
    for col, title in SUBHEADERS.items():
        if sub[col : col + 1] != [title]:
            raise ValueError(
                f"{view}.xlsx: sub-header of column {col} is not {title!r}: "
                f"{sub[col : col + 1]}"
            )
    body = df.iloc[1:]
    body = body[body.iloc[:, 0].notna()]
    body = body[~body.iloc[:, 0].astype(str).str.contains("indicates")]  # footnote
    return sub[1:7], list(body.itertuples(index=False))


def _segment_units(headers: list[str], view: str, ontology: str) -> list[str]:
    """``ase17`` units from the ``SEGn`` headers; must equal the view's ontology units."""
    units = []
    for h in headers:
        m = SEGMENT.fullmatch(h)
        if m is None:
            raise ValueError(
                f"{view}.xlsx: segment header {h!r} is not of the form SEG<n>"
            )
        units.append(str(int(m.group(1))))
    visible = load_ontology(ontology).visible_units(LABEL_SCHEME, view)
    if set(units) != visible:  # six headers: set equality also catches repeats
        raise ValueError(
            f"{view}.xlsx: segments {units}, but the {LABEL_SCHEME} units of view "
            f"{view} in {ontology} are {sorted(visible, key=int)}"
        )
    return units


def _mask_key(name: str) -> str:
    """Key that matches a mask file to a record: the name without spaces and ``*``."""
    return name.replace(" ", "").replace("*", "")


def color_share(rgb: np.ndarray) -> float:
    """Share of color pixels: the fraction of pixels whose largest and smallest channels
    differ by more than ``COLOR_TOL``."""
    return float((np.ptp(rgb, axis=2) > COLOR_TOL).mean())


def _video_info(path: Path) -> dict[str, Any]:
    """Container header and share of color pixels in the first frame; only that frame is
    decoded (every video has frames)."""
    with av.open(str(path)) as box:
        stream = box.streams.video[0]
        cc = stream.codec_context
        share = color_share(next(box.decode(stream)).to_ndarray(format="rgb24"))
        # 0 if the container stores no frame count: the cycle check then says it does not fit
        return {
            "n_frames": int(stream.frames),
            "header_fps": float(stream.average_rate) if stream.average_rate else None,
            "codec": cc.name,
            "pix_fmt": cc.pix_fmt,
            "size_hw": (int(cc.height), int(cc.width)),
            "color_share": share,
            "colorized": share > COLORIZED_SHARE,
        }


def to_gray(frame: av.VideoFrame) -> np.ndarray:
    """Decode the frame to RGB and convert it to gray with BT.601 luma (0.299 R + 0.587 G
    + 0.114 B; OpenCV). For raw ``bgra``/``bgr24`` the step to RGB only reorders channels;
    MJPEG (``yuvj420p``) goes through a color conversion."""
    return cv2.cvtColor(frame.to_ndarray(format="rgb24"), cv2.COLOR_RGB2GRAY)


def read_hmcqu(
    root: str | Path = DEFAULT_ROOT,
    exclude: list[str] | tuple[str, ...] = (),
    ontology: str = ONTOLOGY,
) -> tuple[list[Study], dict[str, Any]]:
    """One study per patient; ``exclude`` drops these identifiers; segment headers are
    checked against the visibility in ``ontology``. The second value is the read report."""
    root = Path(root)
    records: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    counts: Counter = Counter()
    for view in VIEWS:
        headers, rows = _read_sheet(root, view)
        units = _segment_units(headers, view, ontology)
        for row in rows:
            name = str(row[0])
            pid = patient_id(name, view)
            if view in records[pid]:
                raise ValueError(f"{view}.xlsx: identifier {pid} appears twice")
            tau = "*" in name
            where = f"{view}.xlsx: {name!r}"
            cells = [str(c).strip() for c in row[1:7]]
            bad = [c for c in cells if c not in SCORES]
            if bad:
                raise ValueError(f"{where}: unknown label {bad}")
            ref, end = _bound(row[7], where), _bound(row[8], where)
            if ref > end:
                raise ValueError(f"{where}: Reference {ref} > End {end}")
            stem = name.replace("*", "").strip()
            folder = TAU_DIR if tau else VIDEO_DIR[view]
            raw = {"name": name}  # cells as read
            raw.update(dict(zip(headers, row[1:7], strict=True)))
            raw.update({SUBHEADERS[7]: row[7], SUBHEADERS[8]: row[8]})
            if view == "A4C":
                raw["mask"] = row[9]
            records[pid][view] = {
                "name": name,
                "stem": stem,
                "path": root / folder / f"{stem}.avi",
                "subset": "HMC-QU-TAU" if tau else "HMC-QU",
                "values": {u: SCORES[c] for u, c in zip(units, cells, strict=True)},
                "cycle": (ref - 1, end - 1),
                "raw": raw,
            }
            counts[f"{view}_tau" if tau else view] += 1

    numbers: dict[int, str] = {}
    for pid in records:
        other = numbers.setdefault(int(pid[2:]), pid)
        if other != pid:
            raise ValueError(
                f"ambiguous identifier: {other} and {pid} have the same number"
            )

    masks: dict[str, Path] = {}
    for p in sorted((root / MASK_DIR).glob("*.mat")):
        key = _mask_key(p.stem.removeprefix("Mask_"))
        if key in masks:
            raise ValueError(f"{p.name}: second mask for the same record")
        masks[key] = p
    # Two A4C names that collide without spaces would share an identifier: rejected above.
    a4c = {
        _mask_key(r["A4C"]["name"]): r["A4C"] for r in records.values() if "A4C" in r
    }
    orphan = sorted(p.name for k, p in masks.items() if k not in a4c)
    if orphan:
        raise ValueError(f"mask without an A4C record: {orphan[:3]}")
    for key, rec in a4c.items():
        flag = str(rec["raw"]["mask"]).strip()
        if flag not in MASK_FLAGS or MASK_FLAGS[flag] != (key in masks):
            raise ValueError(
                f"A4C.xlsx: {rec['name']!r}: mask column {flag!r}, file "
                f"{'present' if key in masks else 'missing'}"
            )
        rec["mask"] = masks.get(key)

    exclude = list(exclude)
    unknown = sorted(set(exclude) - set(records))
    if unknown or len(set(exclude)) != len(exclude):
        raise ValueError(
            f"exclude_patients: identifier not in the data or repeated "
            f"{unknown or sorted(k for k, n in Counter(exclude).items() if n > 1)}"
        )

    studies: list[Study] = []
    for pid in sorted(records, key=lambda p: int(p[2:])):
        if pid in exclude:
            continue
        loops, values, raw = [], {}, {}
        for view, rec in records[pid].items():  # A4C, then A2C
            path = rec["path"]
            if not path.is_file():
                raise ValueError(f"{rec['name']!r}: video not found ({path})")
            info = _video_info(path)
            ref0, end0 = rec["cycle"]
            if end0 >= info["n_frames"]:
                raise ValueError(
                    f"{rec['name']!r}: cycle {ref0}–{end0} does not fit in the video "
                    f"({info['n_frames']} frames)"
                )
            mask = rec.get("mask")
            n_frames = info.pop("n_frames")
            loops.append(
                Loop(
                    loop_id=rec["stem"],
                    view=view,
                    n_frames=n_frames,
                    path=str(path),
                    fps=None,
                    ed_frames=(ref0,),
                    phase_source=PhaseSource.ANNOTATED,
                    mask_path=None if mask is None else str(mask),
                    quality={"cycle": (ref0, end0), "subset": rec["subset"], **info},
                )
            )
            values.update(rec["values"])  # the views have disjoint segments (ontology)
            raw[view] = rec["raw"]
        studies.append(
            Study(
                source="hmcqu",
                patient_id=pid,
                study_id=pid,
                loops=tuple(loops),
                labels=UnitLabels(
                    scheme=LABEL_SCHEME,
                    values=values,
                    source=LabelSource.DATA_OWNER,
                    mapping_version=MAPPING_VERSION,
                ),
                raw_labels=raw,
            )
        )
    check_unique_studies(studies)

    listed = {r["path"] for rs in records.values() for r in rs.values()}
    on_disk = {
        p for d in (*VIDEO_DIR.values(), TAU_DIR) for p in (root / d).glob("*.avi")
    }
    report = {
        "a4c_records": counts["A4C"],
        "a2c_records": counts["A2C"] + counts["A2C_tau"],
        "tau_records": counts["A2C_tau"],
        "patients": len(records),
        "excluded": len(exclude),
        "studies": len(studies),
        "loops": sum(len(s.loops) for s in studies),
        "masked_loops": sum(
            lp.mask_path is not None for s in studies for lp in s.loops
        ),
        "colorized_loops": sum(
            lp.quality["colorized"] for s in studies for lp in s.loops
        ),
        "videos_without_record": sorted(p.name for p in on_disk - listed),
    }
    return studies, report


class HmcQuSource(StudySource):
    # The cache key contains this version, not a hash of the adapter code: increase it with
    # every change that affects the frames or the list of labeled frames.
    version = "1"

    def __init__(
        self, root: str | Path = DEFAULT_ROOT, ontology: str = ONTOLOGY
    ) -> None:
        super().__init__("hmcqu")
        self.root = Path(root)
        self.ontology_id = ontology  # ontology used to check the segment headers

    def label_files(self) -> list[str]:
        return [str(self.root / f"{view}.xlsx") for view in VIEWS]

    def fingerprint(self, loop: Loop) -> dict[str, Any]:
        # The labeled frames follow from the cycle (xlsx) and the mask (loop_extras): if either
        # changes, the cache entry is stale. A list because it is written to JSON.
        fp = super().fingerprint(loop)
        fp["cycle"] = list(loop.quality["cycle"])
        if loop.mask_path is not None:
            st = Path(loop.mask_path).stat()
            fp.update(
                mask_path=loop.mask_path,
                mask_size=st.st_size,
                mask_mtime_ns=st.st_mtime_ns,
            )
        return fp

    def read_frames(self, study: Study, loop: Loop) -> np.ndarray:
        # np.stack fails if there are no frames or sizes differ; the cache compares the frame
        # count with the one the adapter reports.
        with av.open(loop.path) as box:
            return np.stack([to_gray(f) for f in box.decode(box.streams.video[0])])

    def loop_extras(self, study: Study, loop: Loop) -> dict[str, Any]:
        if loop.mask_path is None:
            return {}
        import scipy.io as sio

        data = sio.loadmat(loop.mask_path)
        mask = data.get("predicted")
        if mask is None or np.ndim(mask) != 3:
            raise ValueError(f"{loop.mask_path}: `predicted` is not [T, H, W]")
        ref0, end0 = loop.quality["cycle"]
        if mask.shape[0] != end0 - ref0 + 1:
            raise ValueError(
                f"{loop.loop_id}: mask has {mask.shape[0]} frames, cycle {ref0}–{end0} has "
                f"{end0 - ref0 + 1} frames"
            )
        return {"labeled_frames": list(range(ref0, end0 + 1))}


@DATASETS.register("hmcqu")
def build_hmcqu(data_cfg):
    """``data.root`` (default ``data/HMC-QU``); ``params.exclude_patients`` is required
    (e.g. patients whose A4C videos have identical content; write an empty list
    explicitly); ``params.ontology`` is the ontology used to check the segment headers
    (default ``rwma-anatomy@v1``; must match the task's, which the task checks).
    """
    params = dict(data_cfg.params)
    unknown = sorted(set(params) - PARAMS)
    if unknown:
        raise ValueError(f"hmcqu: unknown data.params key(s) {unknown}")
    if "exclude_patients" not in params:
        raise ValueError(
            "hmcqu: data.params.exclude_patients is required; if no patient is to be excluded, "
            "write an empty list"
        )
    exclude = params["exclude_patients"]
    if not isinstance(exclude, list | tuple) or not all(
        isinstance(p, str) for p in exclude
    ):
        raise ValueError(
            "hmcqu: data.params.exclude_patients must be a list of identifiers"
        )
    ontology = params.get("ontology", ONTOLOGY)
    if not isinstance(ontology, str) or not ontology:
        raise ValueError("hmcqu: data.params.ontology must be an ontology id")
    root = data_cfg.root or DEFAULT_ROOT
    studies, report = read_hmcqu(root, exclude, ontology)
    logger.info("HMC-QU: %s", report)
    return study_refs(studies), HmcQuSource(root, ontology)
