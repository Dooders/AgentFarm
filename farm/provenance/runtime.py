"""Collect VCS and environment provenance for a simulation run.

This module records git revision, dirty state, interpreter and host details,
and curated package versions. Collection is read-only: it does not mutate
``SimulationConfig`` and does not touch Python, NumPy, or torch RNGs.
"""

from __future__ import annotations

import copy
import os
import platform
import subprocess
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

CORE_PACKAGE_NAMES: tuple[str, ...] = (
    "agentfarm",
    "numpy",
    "scipy",
    "pandas",
    "torch",
    "pettingzoo",
    "gymnasium",
    "tianshou",
    "sqlalchemy",
    "pydantic",
    "statsmodels",
)

UNKNOWN_REVISION = "unknown"
UNKNOWN_PROCESSOR = "unknown"
_GIT_TIMEOUT_SECONDS = 5


def collect_runtime_provenance() -> dict[str, Any]:
    """Return VCS, interpreter, host, and package-version metadata.

    Environment and package metadata are cached for the process. Git revision
    and dirty state are cached only until :func:`begin_run_provenance` starts
    the next run, so repeated configuration saves stay cheap without carrying
    the first run's VCS state forever. Collection never raises: unexpected git
    or metadata failures fall back to unknown values.
    """
    try:
        return _copy_provenance(_cached_runtime_provenance())
    except Exception:
        return _fallback_provenance()


def begin_run_provenance() -> dict[str, Any]:
    """Resample provenance at the start of a simulation run.

    Call this before the run writes a database or ``config.json`` so
    ``git_dirty`` reflects the source tree rather than this run's artifacts.
    Later ``save_configuration`` calls reuse the snapshot until the next run.
    """
    _cached_runtime_provenance.cache_clear()
    return collect_runtime_provenance()


def clear_runtime_provenance_cache() -> None:
    """Drop the cached provenance snapshot. Intended for tests and new runs."""
    _cached_runtime_provenance.cache_clear()
    _cached_environment_provenance.cache_clear()


@lru_cache(maxsize=1)
def _cached_runtime_provenance() -> dict[str, Any]:
    git_revision, git_dirty = _git_state()
    environment = _cached_environment_provenance()
    return {
        "git_revision": git_revision,
        "git_dirty": git_dirty,
        **environment,
    }


@lru_cache(maxsize=1)
def _cached_environment_provenance() -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "package_versions": _package_versions(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine() or UNKNOWN_PROCESSOR,
        "cpu_count": os.cpu_count(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }


def _copy_provenance(provenance: dict[str, Any]) -> dict[str, Any]:
    copied = dict(provenance)
    package_versions = copied.get("package_versions")
    if isinstance(package_versions, dict):
        copied["package_versions"] = dict(package_versions)
    else:
        copied["package_versions"] = copy.deepcopy(package_versions)
    return copied


def _fallback_provenance() -> dict[str, Any]:
    return {
        "git_revision": UNKNOWN_REVISION,
        "git_dirty": None,
        "python_version": platform.python_version(),
        "package_versions": {name: None for name in CORE_PACKAGE_NAMES},
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine() or UNKNOWN_PROCESSOR,
        "cpu_count": os.cpu_count(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in CORE_PACKAGE_NAMES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _repo_root() -> Path:
    """Resolve the AgentFarm checkout from this package path (worktree-safe)."""
    return Path(__file__).resolve().parent.parent.parent


def _git_state() -> tuple[str, bool | None]:
    repo_root = _repo_root()
    if not (repo_root / ".git").exists():
        return UNKNOWN_REVISION, None

    revision = _git_output(repo_root, ["rev-parse", "HEAD"])
    if not revision:
        return UNKNOWN_REVISION, None

    porcelain = _git_output(repo_root, ["status", "--porcelain"])
    if porcelain is None:
        return revision, None
    return revision, bool(porcelain)


def _git_output(repo_root: Path, args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
        stdout = completed.stdout.decode("utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError):
        return None
    if completed.returncode != 0:
        return None
    return stdout.strip()
