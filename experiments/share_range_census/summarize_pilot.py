#!/usr/bin/env python3
"""Pilot summaries for health, manipulation, and sample-size planning. Not evidence."""

from __future__ import annotations

import json
import math
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "pilot_records.json"
SMALLEST = 3.0


def main() -> None:
    records = json.loads(RECORDS.read_text(encoding="utf-8"))
    ok = [r for r in records if r.get("status") == "ok"]
    seeds = sorted({int(r["seed"]) for r in ok})
    deltas = []
    rows = []
    for seed in seeds:
        local = next(r for r in ok if r["seed"] == seed and r["arm"] == "local")
        wide = next(r for r in ok if r["seed"] == seed and r["arm"] == "wide")
        delta = float(local["census"]) - float(wide["census"])
        deltas.append(delta)
        rows.append(
            {
                "seed": seed,
                "local_census": local["census"],
                "wide_census": wide["census"],
                "delta": delta,
                "local_share_range": local["saved_share_range"],
                "wide_share_range": wide["saved_share_range"],
                "local_success": local["successful_shares"],
                "wide_success": wide["successful_shares"],
                "wide_beyond_6": wide["success_beyond_6"],
                "local_beyond_range": local["success_beyond_arm_range"],
                "local_deaths": local["deaths"],
                "wide_deaths": wide["deaths"],
            }
        )
    n = len(deltas)
    mean = sum(deltas) / n
    var = sum((d - mean) ** 2 for d in deltas) / (n - 1)
    sd = math.sqrt(var)
    # Two-sided 5%, 80% power, normal approximation, then round up.
    z_a = float(stats.norm.ppf(0.975))
    z_b = float(stats.norm.ppf(0.80))
    n_needed = ((z_a + z_b) * sd / SMALLEST) ** 2 if sd > 0 else 2
    n_main = max(20, math.ceil(n_needed))
    wall = sum(float(r.get("wall_seconds") or 0.0) for r in ok)
    payload = {
        "n_ok": len(ok),
        "n_failed": len(records) - len(ok),
        "seeds": seeds,
        "rows": rows,
        "paired_sd": sd,
        "n_needed_80pct": n_needed,
        "n_main": n_main,
        "pilot_wall_seconds": wall,
        "pilot_core_hours": wall / 3600.0,
        "manipulation_wide_beyond_6": sum(int(r["success_beyond_6"]) for r in ok if r["arm"] == "wide"),
        "config_ok": all(
            (r["arm"] == "wide" and float(r["saved_share_range"]) == 30.0)
            or (r["arm"] == "local" and float(r["saved_share_range"]) == 6.0)
            for r in ok
        ),
    }
    (ROOT / "pilot_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("paired_sd", "n_needed_80pct", "n_main", "config_ok", "manipulation_wide_beyond_6", "pilot_core_hours")}, indent=2))


if __name__ == "__main__":
    main()
