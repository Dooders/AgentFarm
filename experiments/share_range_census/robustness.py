#!/usr/bin/env python3
"""Fragility checks: leave-one-seed-out and census at step 300."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from farm.stats import paired_ttest

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "raw" / "main"
RESULTS = ROOT / "results"


def census_at(arm: str, seed: int, horizon: int) -> int:
    run_dir = MAIN / arm / str(seed)
    db = next(run_dir.glob("simulation_*.db"))
    con = sqlite3.connect(db)
    n = con.execute(
        "SELECT COUNT(*) FROM agent_states WHERE step_number = ?",
        (horizon,),
    ).fetchone()[0]
    con.close()
    return int(n)


def main() -> None:
    primary = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    seeds = primary["seeds"]
    local = primary["local_census"]
    wide = primary["wide_census"]
    loo = []
    for i, seed in enumerate(seeds):
        loc = local[:i] + local[i + 1 :]
        wid = wide[:i] + wide[i + 1 :]
        test = paired_ttest(loc, wid)
        loo.append(
            {
                "left_out": seed,
                "local_minus_wide": float(test.mean_diff),
                "ci_low": float(test.ci_low),
                "ci_high": float(test.ci_high),
            }
        )
    local_300 = [census_at("local", seed, 300) for seed in seeds]
    wide_300 = [census_at("wide", seed, 300) for seed in seeds]
    alt = paired_ttest(local_300, wide_300)
    payload = {
        "leave_one_out": loo,
        "loo_min": min(row["local_minus_wide"] for row in loo),
        "loo_max": max(row["local_minus_wide"] for row in loo),
        "census_step_300": {
            "local_minus_wide": float(alt.mean_diff),
            "ci_low": float(alt.ci_low),
            "ci_high": float(alt.ci_high),
            "p_value": float(alt.pvalue),
            "local": local_300,
            "wide": wide_300,
        },
    }
    (RESULTS / "robustness.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("loo_min", "loo_max", "census_step_300") if k != "census_step_300"}, indent=2))
    print(json.dumps(payload["census_step_300"] | {"local": None, "wide": None}, indent=2))


if __name__ == "__main__":
    main()
