"""Dataset content manifest: per-file SHA-256 of one dataset copy.

``MANIFEST.sha256`` holds one line per regular file under the dataset root::

    <sha256>  <size in bytes>  <path relative to the root, POSIX separators>

sorted by path. The root itself is not recorded, so the same data in another
location has the same manifest, and the SHA-256 of the manifest file identifies
the data version of a run. The manifest is written outside the dataset root, so
raw data stays read-only.

Two checks:

* ``full``: re-hashes every file; reports missing, extra and changed files.
* ``quick``: compares the file list and sizes only. Cheap enough for every run,
  but blind to an edit that keeps a file's size, so a series of runs should be
  bracketed by full checks.
"""

from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from medai.reproducibility import sha256_file

if TYPE_CHECKING:
    from medai.config import DataConfig

__all__ = [
    "ManifestEntry",
    "ManifestError",
    "ManifestReport",
    "build_content_manifest",
    "data_provenance",
    "read_content_manifest",
    "verify_content_manifest",
    "write_content_manifest",
]

logger = logging.getLogger("medai.manifest")

_LINE = re.compile(r"([0-9a-f]{64})  (\d+)  (.+)")


class ManifestError(RuntimeError):
    """The manifest is malformed, or the data does not match it."""


@dataclass(frozen=True)
class ManifestEntry:
    sha256: str
    size: int
    path: str  # relative to the dataset root, POSIX separators

    def line(self) -> str:
        return f"{self.sha256}  {self.size}  {self.path}\n"


@dataclass
class ManifestReport:
    """Result of checking a dataset root against its manifest."""

    manifest: str
    manifest_sha256: str
    root: str
    mode: str  # "full" | "quick"
    n_files: int
    total_bytes: int
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.changed)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}

    def summary(self, limit: int = 5) -> str:
        parts = [
            f"{name} {len(paths)} {paths[:limit]}"
            for name, paths in (
                ("missing", self.missing),
                ("extra", self.extra),
                ("changed", self.changed),
            )
            if paths
        ]
        return f"{self.root} vs {self.manifest} ({self.mode}): " + (
            "; ".join(parts) or "ok"
        )


def _unreadable(err: OSError) -> None:
    raise ManifestError(f"cannot read {err.filename}: {err.strerror}") from err


def _files(root: Path) -> list[tuple[str, Path]]:
    """Regular files under ``root`` as ``(relative POSIX path, path)``, sorted.

    A directory that cannot be listed raises instead of being skipped: a
    manifest built without it would silently miss its files.
    """
    if not root.is_dir():
        raise ManifestError(f"dataset root is not a directory: {root}")
    out: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=_unreadable):
        base = Path(dirpath)
        for name in dirnames:
            if (base / name).is_symlink():
                raise ManifestError(
                    f"symlinked directory in the dataset: {base / name}"
                )
        for name in filenames:
            path = base / name
            if path.is_symlink() or not path.is_file():
                raise ManifestError(f"not a regular file: {path}")
            rel = path.relative_to(root).as_posix()
            if "\n" in rel or "\r" in rel:
                raise ManifestError(f"file name with a line break: {path!r}")
            out.append((rel, path))
    return sorted(out)


def _hash_all(paths: list[Path], workers: int) -> list[str]:
    """SHA-256 of each path, in order; logs progress for large datasets."""
    hashes: list[str] = []
    step = max(1, len(paths) // 10)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, digest in enumerate(pool.map(sha256_file, paths), 1):
            hashes.append(digest)
            if i % step == 0 or i == len(paths):
                logger.info("hashed %d/%d files", i, len(paths))
    return hashes


def build_content_manifest(root: str | Path, workers: int = 4) -> list[ManifestEntry]:
    """Hash every regular file under ``root``; symlinks are refused."""
    files = _files(Path(root))
    sizes = [path.stat().st_size for _, path in files]
    hashes = _hash_all([path for _, path in files], workers)
    return [
        ManifestEntry(digest, size, rel)
        for (rel, _), size, digest in zip(files, sizes, hashes, strict=True)
    ]


def write_content_manifest(
    root: str | Path, out: str | Path, workers: int = 4, overwrite: bool = False
) -> str:
    """Write the manifest of ``root`` to ``out`` and return its SHA-256.

    ``out`` must lie outside ``root``. An existing manifest is kept unless
    ``overwrite``: runs may already record its hash as their data version.
    """
    root, out = Path(root).resolve(), Path(out).resolve()
    if out.is_relative_to(root):
        raise ManifestError(
            f"write the manifest outside the dataset root {root} "
            "(raw data stays read-only)"
        )
    if out.exists() and not overwrite:
        raise ManifestError(
            f"{out} exists; runs may record its hash as their data version "
            "(overwrite explicitly to replace it)"
        )
    entries = build_content_manifest(root, workers)
    if not entries:
        raise ManifestError(f"no files under {root}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(e.line() for e in entries)
    os.replace(tmp, out)
    return sha256_file(out)


def read_content_manifest(path: str | Path) -> list[ManifestEntry]:
    """Parse and validate a manifest (well-formed, sorted, unique paths)."""
    text = Path(path).read_text(encoding="utf-8")
    if not text.endswith("\n"):
        raise ManifestError(f"{path}: empty or truncated (no final newline)")
    entries = []
    for i, line in enumerate(text[:-1].split("\n"), 1):
        m = _LINE.fullmatch(line)
        if m is None:
            raise ManifestError(f"{path}:{i}: expected '<sha256>  <size>  <path>'")
        entries.append(ManifestEntry(m[1], int(m[2]), m[3]))
    paths = [e.path for e in entries]
    if paths != sorted(set(paths)):
        raise ManifestError(f"{path}: paths must be unique and sorted")
    return entries


def verify_content_manifest(
    root: str | Path, manifest: str | Path, full: bool = True, workers: int = 4
) -> ManifestReport:
    """Compare ``root`` with ``manifest``: full (re-hash) or quick (list + sizes)."""
    root, manifest = Path(root), Path(manifest)
    expected = {e.path: e for e in read_content_manifest(manifest)}
    found = dict(_files(root))
    common = sorted(set(expected) & set(found))
    changed = [p for p in common if found[p].stat().st_size != expected[p].size]
    if full:
        resized = set(changed)
        same_size = [p for p in common if p not in resized]
        hashes = _hash_all([found[p] for p in same_size], workers)
        changed += [
            p
            for p, digest in zip(same_size, hashes, strict=True)
            if digest != expected[p].sha256
        ]
    return ManifestReport(
        manifest=str(manifest),
        manifest_sha256=sha256_file(manifest),
        root=str(root),
        mode="full" if full else "quick",
        n_files=len(expected),
        total_bytes=sum(e.size for e in expected.values()),
        missing=sorted(set(expected) - set(found)),
        extra=sorted(set(found) - set(expected)),
        changed=sorted(changed),
    )


def data_provenance(data_cfg: DataConfig) -> dict[str, Any] | None:
    """Quick-check ``data.root`` against ``data.content_manifest`` (when set).

    Returns the record for ``run_context.json`` (manifest path and SHA-256, file
    count, bytes, check mode); raises :class:`ManifestError` on any mismatch.
    """
    if not data_cfg.content_manifest:
        return None
    if not Path(data_cfg.content_manifest).is_file():
        raise ManifestError(
            f"data.content_manifest not found: {data_cfg.content_manifest} "
            f"(write it with: medai-manifest build {data_cfg.root} "
            f"{data_cfg.content_manifest})"
        )
    report = verify_content_manifest(
        data_cfg.root, data_cfg.content_manifest, full=False
    )
    if not report.ok:
        raise ManifestError(
            f"data.root does not match data.content_manifest: {report.summary()}"
        )
    return {
        "manifest": report.manifest,
        "manifest_sha256": report.manifest_sha256,
        "root": report.root,
        "n_files": report.n_files,
        "total_bytes": report.total_bytes,
        "check": report.mode,
    }
