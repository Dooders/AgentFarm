# Pre-registration manifests

Every experiment runner writes `preregistration.json` into its results
directory **before** the first simulation starts. The file records the
planned analysis so a later change of endpoint, arms, or seeds is visible.

## Filename

The artifact is always named `preregistration.json`. That name does not
collide with:

- `run_manifest.json` written by some CLIs
- veil `manifest.json`
- FarmNotary's post-hoc `manifest.json`

## Schema

| Field | Meaning |
|---|---|
| `schema_version` | Manifest schema version |
| `runner` | Runner or experiment name |
| `primary_endpoint` | Pre-registered outcome, or `null` if the caller did not declare one |
| `arms` | Treatment / condition arms |
| `seeds` | Seeds the run will use |
| `planned_analysis` | Planned analysis method, using `farm.stats` names when the runner has one |
| `correction_method` | Multiple-comparison correction, using `farm.stats` names when the runner has one |
| `parameters` | Extra design parameters hashed with the specification |
| `created_at` | UTC ISO-8601 timestamp; excluded from the content hash |
| `git_revision` | Git revision from `farm.provenance.runtime` |
| `content_hash` | SHA-256 of the canonical hashed fields |
| `hashed_fields` | Field names covered by `content_hash` |

Hashed fields are `schema_version`, `runner`, `primary_endpoint`, `arms`,
`seeds`, `planned_analysis`, `correction_method`, and `parameters`.
`created_at` and `git_revision` are recorded but not hashed, so resume
checks stay deterministic.

## Resume

If `preregistration.json` already exists, the runner compares the hashed
specification. A mismatch raises `PreregistrationMismatchError` and the
run does not continue. A matching resume keeps the original file.
Veil `resume=False` is an explicit fresh rerun and replaces the existing
manifest.

## Missing primary endpoint

When a caller or runner does not declare a primary endpoint, the runner
logs a warning and records `"primary_endpoint": null`. Existing scripts
keep working.

## Fingerprint safety

Writing the manifest does not mutate `SimulationConfig`, agent state, or
Python / NumPy / torch RNGs.
