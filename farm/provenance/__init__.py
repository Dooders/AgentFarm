"""Run provenance helpers: runtime metadata collection and optional FarmNotary notarization."""

from farm.provenance.notary import (
    OFFICIAL_PUBLISH_PATTERNS,
    farm_notary_available,
    notarize,
    notarize_run_dir,
    reproduce,
    verify,
)
from farm.provenance.preregistration import (
    HASHED_FIELDS,
    PREREGISTRATION_FILENAME,
    PreregistrationError,
    PreregistrationManifest,
    PreregistrationMismatchError,
    load_preregistration,
    record_preregistration,
)
from farm.provenance.runtime import (
    CORE_PACKAGE_NAMES,
    begin_run_provenance,
    collect_runtime_provenance,
)

__all__ = [
    "CORE_PACKAGE_NAMES",
    "HASHED_FIELDS",
    "OFFICIAL_PUBLISH_PATTERNS",
    "PREREGISTRATION_FILENAME",
    "PreregistrationError",
    "PreregistrationManifest",
    "PreregistrationMismatchError",
    "begin_run_provenance",
    "collect_runtime_provenance",
    "farm_notary_available",
    "load_preregistration",
    "notarize",
    "notarize_run_dir",
    "record_preregistration",
    "reproduce",
    "verify",
]
