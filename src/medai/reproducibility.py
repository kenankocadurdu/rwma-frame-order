"""Reproducibility helpers: deterministic seeding and run-context capture."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np

__all__ = [
    "seed_everything",
    "capture_run_context",
    "editable_repos",
    "environment_sha256",
    "git_dirty",
    "git_tree",
    "lock_file_hashes",
    "require_clean",
    "sha256_file",
]

_TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "nibabel",
    "av",
)


def seed_everything(seed: int, deterministic: bool = True) -> int:
    """Seed Python, NumPy and (if available) PyTorch for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return seed


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def environment_sha256() -> str:
    """SHA-256 of the installed distributions (sorted, unique ``name==version``).

    Unlike the lock-file hashes, which identify files under ``envs/``, this
    identifies what is installed: installing, removing or upgrading any package
    changes it. Names are normalised and duplicates dropped, since the same
    distribution is found more than once depending on ``sys.path`` (editable
    installs, the working directory). Editable packages count by version only;
    their code is identified by ``tree_sha``.
    """
    lines = sorted(
        {
            f"{re.sub(r'[-_.]+', '-', dist.metadata['Name'] or '').lower()}"
            f"=={dist.version}"
            for dist in distributions()
        }
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _git(path: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), *args],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def editable_repos() -> dict[str, dict[str, Any]]:
    """Git state of every editable-installed distribution.

    Code imported from an editable install is whatever its working tree holds,
    so each such repo contributes its full SHA and whether its package directory
    had uncommitted changes (``dirty``, see :func:`git_dirty`) at run time.
    ``tree_sha`` is the git tree of the package directory at HEAD: with
    ``dirty`` False it identifies the imported code, and unlike the commit SHA
    it does not change when only files outside the package are committed.
    """
    repos: dict[str, dict[str, Any]] = {}
    for dist in distributions():
        raw = dist.read_text("direct_url.json")
        if not raw:
            continue
        info = json.loads(raw)
        if not info.get("dir_info", {}).get("editable"):
            continue
        url = info.get("url", "")
        if not url.startswith("file://"):
            continue
        path = Path(unquote(urlparse(url).path))
        repos[dist.metadata["Name"]] = {
            "version": dist.version,
            "path": str(path),
            "git_sha": _git(path, "rev-parse", "HEAD"),
            "tree_sha": git_tree(path),
            "dirty": git_dirty(path),
        }
    return dict(sorted(repos.items()))


def git_dirty(path: Path) -> bool | None:
    """Uncommitted changes (incl. untracked files) under ``path`` only.

    An editable package may live in a sub-directory of a larger repository
    (e.g. one that holds reports and notes next to the package); only
    the package's own directory decides whether the imported code is clean.
    ``None`` when git cannot be read. Untracked files count whatever the user's
    ``status.showUntrackedFiles`` setting.
    """
    status = _git(path, "status", "--porcelain", "--untracked-files=normal", "--", ".")
    return None if status is None else bool(status)


def git_tree(path: Path) -> str | None:
    """Git tree SHA of ``path`` at HEAD: the committed content of that directory
    only, unchanged by commits that touch nothing under it. ``None`` when git
    cannot be read."""
    return _git(path, "rev-parse", "HEAD:./")


def require_clean(repos: dict[str, dict[str, Any]]) -> None:
    """Raise unless every editable repo is known to be clean (``dirty is False``)."""
    bad = {
        name: info["dirty"]
        for name, info in repos.items()
        if info["dirty"] is not False
    }
    if bad:
        raise RuntimeError(
            "tracking.require_clean: commit these editable repos first "
            f"(dirty=True, or None when git is unreadable): {bad}"
        )


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lock_file_hashes(paths: list[str]) -> dict[str, str | None]:
    """SHA-256 of each environment lock file (``None`` if it is missing)."""
    return {p: (sha256_file(p) if Path(p).is_file() else None) for p in paths}


def capture_run_context(
    seed: int,
    lock_files: list[str] | None = None,
    data: dict[str, Any] | None = None,
    task: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Snapshot the environment so a run can be reproduced and audited.

    ``data`` is the dataset content check (see
    :func:`medai.data.content_manifest.data_provenance`), ``task`` the task's own
    identities (:meth:`medai.tasks.Task.provenance`).
    """
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "git_sha": _git_sha(),
        "packages": _package_versions(),
        "environment_sha256": environment_sha256(),
        "editable_repos": editable_repos(),
        "lock_files": lock_file_hashes(lock_files or []),
        "data": data,
        "task": task or {},
    }
