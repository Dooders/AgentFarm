"""Pre-registration manifests written before the first simulation starts.

Each runner records the planned primary endpoint, arms, seeds, analysis, and
correction method in ``preregistration.json``. The writer is read-only with
respect to simulation state: it does not mutate ``SimulationConfig`` and does
not draw from Python, NumPy, or torch RNGs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from farm.provenance.runtime import collect_runtime_provenance

logger = logging.getLogger(__name__)

PREREGISTRATION_FILENAME = "preregistration.json"
PREREGISTRATION_LOCK_FILENAME = ".preregistration.lock"
_LOCK_RETRY_SECONDS = 0.05
_LOCK_ATTEMPTS = 200
SCHEMA_VERSION = 1
HASHED_FIELDS: tuple[str, ...] = (
    "schema_version",
    "runner",
    "primary_endpoint",
    "arms",
    "seeds",
    "planned_analysis",
    "correction_method",
    "parameters",
)


class PreregistrationError(ValueError):
    """Raised when an existing pre-registration cannot be reused."""


class PreregistrationMismatchError(PreregistrationError):
    """Raised when a resume/re-run disagrees with the recorded specification."""


@dataclass(frozen=True)
class PreregistrationManifest:
    """In-memory representation of ``preregistration.json``."""

    runner: str
    primary_endpoint: Any
    arms: list[Any]
    seeds: list[Any]
    planned_analysis: str | None
    correction_method: str | None
    parameters: dict[str, Any]
    created_at: str
    git_revision: str
    content_hash: str
    schema_version: int = SCHEMA_VERSION

    def hashed_payload(self) -> dict[str, Any]:
        """Return the pre-registered fields covered by ``content_hash``."""
        return {
            "schema_version": self.schema_version,
            "runner": self.runner,
            "primary_endpoint": self.primary_endpoint,
            "arms": self.arms,
            "seeds": self.seeds,
            "planned_analysis": self.planned_analysis,
            "correction_method": self.correction_method,
            "parameters": self.parameters,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.hashed_payload()
        payload.update(
            {
                "created_at": self.created_at,
                "git_revision": self.git_revision,
                "content_hash": self.content_hash,
                "hashed_fields": list(HASHED_FIELDS),
            }
        )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PreregistrationManifest":
        try:
            return cls(
                runner=str(payload["runner"]),
                primary_endpoint=payload.get("primary_endpoint"),
                arms=list(payload.get("arms") or []),
                seeds=list(payload.get("seeds") or []),
                planned_analysis=payload.get("planned_analysis"),
                correction_method=payload.get("correction_method"),
                parameters=dict(payload.get("parameters") or {}),
                created_at=str(payload["created_at"]),
                git_revision=str(payload["git_revision"]),
                content_hash=str(payload["content_hash"]),
                schema_version=int(payload.get("schema_version", SCHEMA_VERSION)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PreregistrationError(f"invalid preregistration manifest: {exc}") from exc


def jsonable(value: Any) -> Any:
    """Convert values to a deterministic JSON-serializable form."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return jsonable(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, set):
        return [jsonable(item) for item in sorted(value, key=repr)]
    return str(value)


def canonical_json(payload: Mapping[str, Any]) -> str:
    """Serialize ``payload`` with sorted keys and compact separators."""
    return json.dumps(jsonable(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def content_hash_for(payload: Mapping[str, Any]) -> str:
    """SHA-256 hex digest of the canonical hashed payload."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def build_preregistration(
    *,
    runner: str,
    arms: Sequence[Any],
    seeds: Sequence[Any],
    primary_endpoint: Any = None,
    planned_analysis: str | None = None,
    correction_method: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    created_at: str | None = None,
    git_revision: str | None = None,
) -> PreregistrationManifest:
    """Build a manifest and compute its deterministic content hash."""
    hashed = {
        "schema_version": SCHEMA_VERSION,
        "runner": runner,
        "primary_endpoint": jsonable(primary_endpoint),
        "arms": jsonable(list(arms)),
        "seeds": jsonable(list(seeds)),
        "planned_analysis": planned_analysis,
        "correction_method": correction_method,
        "parameters": jsonable(dict(parameters or {})),
    }
    revision = git_revision
    if revision is None:
        revision = str(collect_runtime_provenance().get("git_revision") or "unknown")
    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    return PreregistrationManifest(
        runner=hashed["runner"],
        primary_endpoint=hashed["primary_endpoint"],
        arms=hashed["arms"],
        seeds=hashed["seeds"],
        planned_analysis=hashed["planned_analysis"],
        correction_method=hashed["correction_method"],
        parameters=hashed["parameters"],
        created_at=timestamp,
        git_revision=revision,
        content_hash=content_hash_for(hashed),
        schema_version=SCHEMA_VERSION,
    )


def preregistration_path(results_dir: str | Path) -> Path:
    return Path(results_dir) / PREREGISTRATION_FILENAME


def effective_environment_seed(explicit_seed: Any, config_seed: Any) -> Any:
    """Return the seed ``Environment`` will actually apply.

    ``run_simulation`` uses an explicit seed when one is passed. Otherwise
    ``Environment`` falls back to ``config.seed``, treating ``0`` as absent.
    """
    if explicit_seed is not None:
        return explicit_seed
    if config_seed:
        return config_seed
    return None


@contextmanager
def _preregistration_lock(results_dir: Path) -> Iterator[None]:
    """Serialize check-and-write across processes sharing a results directory."""
    results_dir.mkdir(parents=True, exist_ok=True)
    lock_path = results_dir / PREREGISTRATION_LOCK_FILENAME
    fd: int | None = None
    for _ in range(_LOCK_ATTEMPTS):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            time.sleep(_LOCK_RETRY_SECONDS)
    if fd is None:
        raise PreregistrationError(f"could not acquire preregistration lock in {results_dir}")
    try:
        yield
    finally:
        os.close(fd)
        try:
            os.unlink(lock_path)
        except OSError:
            # Best-effort unlock; a leftover lock only delays the next writer.
            pass


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write JSON atomically via a same-directory temp file and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".preregistration_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(jsonable(dict(payload)), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            # Best-effort cleanup; keep the original write/replace error.
            pass
        raise
    return target


def load_preregistration(results_dir: str | Path) -> PreregistrationManifest:
    path = preregistration_path(results_dir)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreregistrationError(f"could not read {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PreregistrationError(f"preregistration manifest is not an object: {path}")
    manifest = PreregistrationManifest.from_dict(payload)
    expected_hash = content_hash_for(manifest.hashed_payload())
    if manifest.content_hash != expected_hash:
        raise PreregistrationError(
            f"preregistration content hash mismatch in {path}: "
            f"recorded {manifest.content_hash}, computed {expected_hash}"
        )
    return manifest


def _differing_fields(existing: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    differences: list[str] = []
    for field in HASHED_FIELDS:
        if existing.get(field) != expected.get(field):
            differences.append(field)
    return differences


def validate_resume_preregistration(
    results_dir: str | Path,
    expected: PreregistrationManifest,
) -> PreregistrationManifest:
    """Refuse to continue when an existing manifest disagrees with ``expected``."""
    path = preregistration_path(results_dir)
    existing = load_preregistration(results_dir)
    differences = _differing_fields(existing.hashed_payload(), expected.hashed_payload())
    if differences:
        raise PreregistrationMismatchError(
            "preregistration mismatch for resume/re-run in "
            f"{path.parent}: differing fields {differences}. "
            "Use a new results directory or restore the original specification."
        )
    return existing


def record_preregistration(
    results_dir: str | Path | None,
    *,
    runner: str,
    arms: Sequence[Any],
    seeds: Sequence[Any],
    primary_endpoint: Any = None,
    planned_analysis: str | None = None,
    correction_method: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    replace_existing: bool = False,
) -> PreregistrationManifest | None:
    """Write or validate ``preregistration.json`` before simulations start.

    When ``results_dir`` is missing, nothing is written. A missing primary
    endpoint is recorded as JSON ``null`` and logged as a warning. If a
    manifest already exists, the hashed specification must match or a
    :class:`PreregistrationMismatchError` is raised. Matching resumes keep
    the original file, including ``created_at``. ``replace_existing`` writes
    a new manifest for an explicit fresh rerun.
    """
    if results_dir is None or results_dir == "":
        return None

    expected = build_preregistration(
        runner=runner,
        arms=arms,
        seeds=seeds,
        primary_endpoint=primary_endpoint,
        planned_analysis=planned_analysis,
        correction_method=correction_method,
        parameters=parameters,
    )
    path = preregistration_path(results_dir)
    with _preregistration_lock(Path(results_dir)):
        if path.exists() and not replace_existing:
            return validate_resume_preregistration(results_dir, expected)

        if primary_endpoint is None:
            logger.warning(
                "No primary_endpoint declared for runner %s; recording primary_endpoint=null in %s",
                runner,
                path,
            )

        atomic_write_json(path, expected.to_dict())
        return expected
