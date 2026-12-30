#!/usr/bin/env python3
"""Secondary contrasts and rival checks from saved run records."""

from __future__ import annotations

import json
from pathlib import Path

from farm.stats import paired_ttest

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "raw" / "main"
RESULTS = ROOT / "results"


def _load() -> list[dict]:
    records = []
    for path in sorted(MAIN.glob("*/*/run_record.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def _paired(records: list[dict], field: str) -> dict:
    seeds = sorted({int(r["seed"]) for r in records})
    local = []
    wide = []
    for seed in seeds:
        local.append(float(next(r[field] for r in records if r["seed"] == seed and r["arm"] == "local")))
        wide.append(float(next(r[field] for r in records if r["seed"] == seed and r["arm"] == "wide")))
    test = paired_ttest(local, wide)
    return {
        "field": field,
        "mean_local": float(test.mean_a),
        "mean_wide": float(test.mean_b),
        "local_minus_wide": float(test.mean_diff),
        "ci_low": float(test.ci_low),
        "ci_high": float(test.ci_high),
        "p_value": float(test.pvalue),
    }


def main() -> None:
    records = _load()
    payload = {
        "successful_shares": _paired(records, "successful_shares"),
        "deaths": _paired(records, "deaths"),
        "failed_no_target": _paired(records, "failed_no_target"),
        "births": _paired(records, "births"),
        "cap_hits": {
            "local": sum(1 for r in records if r["arm"] == "local" and r.get("at_cap")),
            "wide": sum(1 for r in records if r["arm"] == "wide" and r.get("at_cap")),
        },
        "extinctions": {
            "local": sum(1 for r in records if r["arm"] == "local" and r.get("extinct")),
            "wide": sum(1 for r in records if r["arm"] == "wide" and r.get("extinct")),
        },
    }
    (RESULTS / "secondary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
