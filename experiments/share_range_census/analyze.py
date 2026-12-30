#!/usr/bin/env python3
"""Frozen primary analysis. Reads saved run records only."""

from __future__ import annotations

import json
from pathlib import Path

from farm.experiments.share_range_census.analysis import analyze_paired_census
from farm.experiments.share_range_census.constants import HORIZON, SMALLEST_EFFECT

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MAIN = ROOT / "raw" / "main"


def _load_records() -> list[dict]:
    records = []
    for path in sorted(MAIN.glob("*/*/run_record.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def manipulation_ok(records: list[dict]) -> tuple[bool, dict]:
    wide = [r for r in records if r["arm"] == "wide"]
    local = [r for r in records if r["arm"] == "local"]
    config_ok = all(abs(float(r["saved_share_range"]) - 30.0) < 1e-9 for r in wide) and all(
        abs(float(r["saved_share_range"]) - 6.0) < 1e-9 for r in local
    )
    gathering_ok = all(float(r["saved_gathering_range"]) == 6.0 for r in records)
    logged_ok = all(int(r.get("logged_range_mismatch") or 0) == 0 for r in records)
    wide_shared = sum(int(r["successful_shares"]) for r in wide) > 0
    local_shared = sum(int(r["successful_shares"]) for r in local) > 0
    ok = bool(config_ok and gathering_ok and logged_ok and wide_shared and local_shared)
    detail = {
        "config_ok": config_ok,
        "gathering_ok": gathering_ok,
        "logged_ok": logged_ok,
        "wide_successful_shares": sum(int(r["successful_shares"]) for r in wide),
        "local_successful_shares": sum(int(r["successful_shares"]) for r in local),
        "wide_success_beyond_6_step_end": sum(int(r["success_beyond_6"]) for r in wide),
        "local_success_beyond_arm_range_step_end": sum(int(r["success_beyond_arm_range"]) for r in local),
        "manipulation_ok": ok,
        "note": "Step-end distances are approximate because agents can move after sharing.",
    }
    return ok, detail


def main() -> None:
    records = _load_records()
    if not records:
        raise SystemExit("no main run records found")
    seeds = sorted({int(r["seed"]) for r in records})
    local = []
    wide = []
    missing = []
    for seed in seeds:
        loc = next((r for r in records if r["seed"] == seed and r["arm"] == "local"), None)
        wid = next((r for r in records if r["seed"] == seed and r["arm"] == "wide"), None)
        if loc is None or wid is None or loc.get("status") != "ok" or wid.get("status") != "ok":
            missing.append(seed)
            continue
        local.append(float(loc["census"]))
        wide.append(float(wid["census"]))
    ok, detail = manipulation_ok(records)
    result = analyze_paired_census(local, wide, manipulation_ok=ok, smallest_effect=SMALLEST_EFFECT)
    result["horizon"] = HORIZON
    result["seeds"] = seeds
    result["missing_seeds"] = missing
    result["manipulation"] = detail
    result["local_census"] = local
    result["wide_census"] = wide
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("local_minus_wide", "ci_low", "ci_high", "verdict", "n")}, indent=2))


if __name__ == "__main__":
    main()
