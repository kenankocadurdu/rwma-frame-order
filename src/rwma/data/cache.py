"""Preprocessed frame sources: in memory (on the fly) or in a cache on disk.

The cache identity is derived from the dataset, the adapter class and version, the
preprocessing version, the SHA-256 of the preprocessing code, the output size, the
cropping method and the schema version; if one changes, a new cache directory is
created. Labels are not cached and are read from the source every time, so they cannot
go stale.

Checked on read: loop, study and patient identifiers, the fingerprint of the source file
(size + mtime), the frame count (adapter header = cached array), the presence, dtype
(uint8) and shape (``[frames, size, size]``) of the cache file, and that the indices of
labeled and ED frames are within the frame range.

The adapter's ``loop_extras`` are written to the cache directory: labeled frames, and ED
frames found from the data itself (e.g. from an ECG trace). Found ED frames are set on
the loop as ``DERIVED``; ED frames that come from the labels (``ANNOTATED``) take
precedence, and since labels are read from the source every time, ED frames entered
after the cache was built also apply.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from medai.data.base import SampleRef
from rwma.data.base import StudySource
from rwma.data.preprocess import PREPROCESS_VERSION, code_sha256, preprocess_frames
from rwma.schema import SCHEMA_VERSION, Loop, PhaseSource, Study

__all__ = ["PreprocessedSource", "FrameCache", "CacheError"]

logger = logging.getLogger("rwma.cache")


class CacheError(RuntimeError):
    """A cache entry is missing or does not match the source."""


def _with_extras(loop: Loop, labeled, ed) -> Loop:
    """Set the labeled frames and found ED frames of ``loop_extras`` on the loop; ED only
    if the loop has no ED from the labels (``ANNOTATED`` takes precedence)."""
    if labeled is not None:
        loop = replace(loop, labeled_frames=tuple(int(i) for i in labeled))
    if ed and loop.phase_source is not PhaseSource.ANNOTATED:
        loop = replace(
            loop,
            ed_frames=tuple(int(i) for i in ed),
            phase_source=PhaseSource.DERIVED,
        )
    return loop


class PreprocessedSource(StudySource):
    """Preprocess the frames on every read (for synthetic and small data)."""

    def __init__(self, base: StudySource, size: int, crop: str = "sector") -> None:
        super().__init__(base.dataset)
        self.base, self.size, self.crop = base, size, crop
        self._extras: dict[str, dict[str, Any]] = {}

    def __call__(self, ref: SampleRef) -> Study:
        """As with the cache, set the adapter's ``loop_extras`` (labeled frames, found ED
        frames) on the loops; computed once per loop."""
        study = self.base(ref)
        loops = []
        for loop in study.loops:
            if loop.loop_id not in self._extras:
                self._extras[loop.loop_id] = self.base.loop_extras(study, loop)
            extras = self._extras[loop.loop_id]
            loops.append(
                _with_extras(
                    loop, extras.get("labeled_frames"), extras.get("ed_frames")
                )
            )
        return study.with_loops(tuple(loops))

    def read_frames(self, study: Study, loop: Loop) -> np.ndarray:
        frames = self.base.read_frames(study, loop)
        return preprocess_frames(frames, self.size, self.crop)[0]


def _entry_for(
    base: StudySource, study: Study, loop: Loop, size: int, crop: str, out: Path
) -> dict[str, Any]:
    frames = base.read_frames(study, loop)
    if frames.shape[0] != loop.n_frames:
        raise CacheError(
            f"{loop.loop_id}: adapter reports {loop.n_frames} frames, read "
            f"{frames.shape[0]}"
        )
    arr, transform = preprocess_frames(frames, size, crop)
    tmp = out.with_name(f".{out.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, out)
    extras = base.loop_extras(study, loop)
    labeled = [int(i) for i in extras.get("labeled_frames", loop.labeled_frames)]
    if any(not 0 <= i < arr.shape[0] for i in labeled):
        raise CacheError(f"{loop.loop_id}: labeled frame index out of range")
    ed = extras.get("ed_frames")
    ed = None if ed is None else [int(i) for i in ed]
    if ed is not None and any(not 0 <= i < arr.shape[0] for i in ed):
        raise CacheError(f"{loop.loop_id}: ED frame index out of range")
    return {
        "file": out.name,
        "loop_id": loop.loop_id,
        "study_id": study.study_id,
        "patient_id": study.patient_id,
        "n_frames": int(arr.shape[0]),
        "native_hw": [int(frames.shape[1]), int(frames.shape[2])],
        "transform": transform,
        "labeled_frames": labeled,
        "ed_frames": ed,
        "source": base.fingerprint(loop),
    }


def _build_job(args) -> tuple[str, dict[str, Any] | None, str | None]:
    base, study, loop, size, crop, out = args
    try:
        return loop.loop_id, _entry_for(base, study, loop, size, crop, out), None
    except Exception as exc:  # worker errors are collected and reported
        return loop.loop_id, None, f"{type(exc).__name__}: {exc}"


class FrameCache(StudySource):
    """Cache on disk: ``<root>/<dataset>/<size>px-<key>/{index.json, frames/*.npy}``."""

    def __init__(
        self, base: StudySource, root: str | Path, size: int, crop: str = "sector"
    ) -> None:
        super().__init__(base.dataset)
        self.base, self.size, self.crop = base, size, crop
        self.identity = {
            "dataset": base.dataset,
            "adapter": f"{type(base).__module__}.{type(base).__qualname__}",
            "adapter_version": base.version,
            "preprocess_version": PREPROCESS_VERSION,
            "preprocess_code_sha256": code_sha256(),
            "size": size,
            "crop": crop,
            "schema_version": SCHEMA_VERSION,
        }
        blob = json.dumps(self.identity, sort_keys=True).encode()
        self.key = hashlib.sha256(blob).hexdigest()[:16]
        self.dir = Path(root) / base.dataset / f"{size}px-{self.key}"
        self.frames_dir = self.dir / "frames"
        self.index: dict[str, dict[str, Any]] = {}
        if (self.dir / "index.json").exists():
            self.index = json.loads((self.dir / "index.json").read_text())

    # ------------------------------------------------------------------ build
    def _stale(self, loop: Loop) -> bool:
        entry = self.index.get(loop.loop_id)
        return entry is None or entry["source"] != self.base.fingerprint(loop)

    def build(self, studies: list[Study], workers: int = 4) -> dict[str, int]:
        """Process missing or stale loops; CacheError if any loop fails."""
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for study in studies:
            for loop in study.loops:
                if self._stale(loop):
                    out = self.frames_dir / f"{_safe(loop.loop_id)}.npy"
                    jobs.append((self.base, study, loop, self.size, self.crop, out))
        failures: dict[str, str] = {}
        if jobs:
            logger.info("cache: processing %d loop(s) -> %s", len(jobs), self.dir)
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(_build_job, jobs, chunksize=1))
            else:
                results = [_build_job(j) for j in jobs]
            for loop_id, entry, err in results:
                if err is not None:
                    failures[loop_id] = err
                else:
                    self.index[loop_id] = entry
            self._write_index()
        if failures:
            raise CacheError(
                f"could not process {len(failures)} loop(s): {dict(list(failures.items())[:3])}"
            )
        return {"built": len(jobs), "cached": len(self.index)}

    def _write_index(self) -> None:
        meta = {"identity": self.identity, "key": self.key, "n_loops": len(self.index)}
        for name, payload in (("cache_meta.json", meta), ("index.json", self.index)):
            tmp = self.dir / f".{name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
            os.replace(tmp, self.dir / name)

    # --------------------------------------------------------------- validation
    def _entry(self, study: Study, loop: Loop) -> dict[str, Any]:
        entry = self.index.get(loop.loop_id)
        if entry is None:
            raise CacheError(
                f"{loop.loop_id} is not in the cache ({self.dir}); run build()"
            )
        if (entry["study_id"], entry["patient_id"]) != (
            study.study_id,
            study.patient_id,
        ):
            raise CacheError(f"{loop.loop_id}: cache entry belongs to another study")
        if entry["n_frames"] != loop.n_frames:
            raise CacheError(
                f"{loop.loop_id}: frame count mismatch (cache {entry['n_frames']}, "
                f"source {loop.n_frames})"
            )
        return entry

    def verify(self, studies: list[Study]) -> int:
        """Check the cache entry and source fingerprint of all loops."""
        n = 0
        for study in studies:
            for loop in study.loops:
                entry = self._entry(study, loop)
                if entry["source"] != self.base.fingerprint(loop):
                    raise CacheError(
                        f"{loop.loop_id}: source file changed after the cache was built"
                    )
                self._array(loop, entry)  # reads the header only
                n += 1
        return n

    def _array(self, loop: Loop, entry: dict[str, Any]) -> np.ndarray:
        """Cached array of the loop; ``CacheError`` if the file is missing or unreadable, or
        its dtype or shape is not the expected one."""
        path = self.frames_dir / entry["file"]
        if not path.is_file():
            raise CacheError(f"{loop.loop_id}: cache file not found ({path})")
        try:
            arr = np.load(path, mmap_mode="r")
        except (OSError, ValueError) as exc:
            raise CacheError(f"{loop.loop_id}: cannot read cache file: {exc}") from exc
        expected = (entry["n_frames"], self.size, self.size)
        if arr.dtype != np.uint8 or arr.shape != expected:
            raise CacheError(
                f"{loop.loop_id}: corrupt cache file ({arr.dtype} {arr.shape}; "
                f"expected uint8 {expected})"
            )
        return arr

    # ------------------------------------------------------------------ read
    def __call__(self, ref: SampleRef) -> Study:
        study = self.base(ref)
        loops = []
        for loop in study.loops:
            entry = self._entry(study, loop)
            # entries without ED frames carry only the labeled frames
            loops.append(
                _with_extras(loop, entry["labeled_frames"], entry.get("ed_frames"))
            )
        return study.with_loops(tuple(loops))

    def read_frames(self, study: Study, loop: Loop) -> np.ndarray:
        return self._array(loop, self._entry(study, loop))

    def transform(self, loop_id: str) -> dict[str, Any]:
        return self.index[loop_id]["transform"]


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
