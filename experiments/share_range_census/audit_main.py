#!/usr/bin/env python3
"""Audit finished main runs before the frozen analysis."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "raw" / "main"
SEEDS = json.loads((ROOT / "main_seeds.json").read_text(encoding="utf-8"))["seeds"]


def main() -> None:
    missing = []
    records = []
    for seed in SEEDS:
        for arm in ("wide", "local"):
            path = MAIN / arm / str(seed) / "run_record.json"
            if not path.exists():
                missing.append({"arm": arm, "seed": seed})
                continue
            records.append(json.loads(path.read_text(encoding="utf-8")))
    config_mismatches = []
    unhealthy = []
    for rec in records:
        expected = 30.0 if rec["arm"] == "wide" else 6.0
        if abs(float(rec["saved_share_range"]) - expected) > 1e-9:
            config_mismatches.append({"arm": rec["arm"], "seed": rec["seed"], "saved": rec["saved_share_range"]})
        if float(rec["saved_gathering_range"]) != 6.0:
            config_mismatches.append({"arm": rec["arm"], "seed": rec["seed"], "gathering": rec["saved_gathering_range"]})
        if int(rec.get("agents_moved") or 0) < 1 or int(rec.get("deaths") or 0) < 1:
            unhealthy.append({"arm": rec["arm"], "seed": rec["seed"], "moved": rec.get("agents_moved"), "deaths": rec.get("deaths")})
        if int(rec.get("logged_range_mismatch") or 0) != 0:
            config_mismatches.append({"arm": rec["arm"], "seed": rec["seed"], "logged_range_mismatch": rec["logged_range_mismatch"]})
    censuses = [(r["arm"], r["seed"], r["census"]) for r in records]
    unique_census_pairs = len({(r["seed"], r["census"]) for r in records if r["arm"] == "wide"})
    payload = {
        "planned_cells": len(SEEDS) * 2,
        "present_cells": len(records),
        "missing": missing,
        "config_mismatches": config_mismatches,
        "unhealthy": unhealthy,
        "wide_unique_seed_census_pairs": unique_census_pairs,
        "n_records": len(records),
        "all_ok": all(r.get("status") == "ok" for r in records),
        "wall_seconds": sum(float(r.get("wall_seconds") or 0.0) for r in records),
    }
    out = ROOT / "results" / "audit.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if missing or config_mismatches or unhealthy or not payload["all_ok"]:
        raise SystemExit("audit failed")


if __name__ == "__main__":
    main()
