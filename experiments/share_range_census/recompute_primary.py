#!/usr/bin/env python3
"""Independent recompute of the primary contrast from run databases."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

from farm.stats import paired_ttest

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "raw" / "main"
HORIZON = 400


def census_at(db_path: Path, horizon: int) -> int:
    con = sqlite3.connect(db_path)
    n = con.execute(
        "SELECT COUNT(*) FROM agent_states WHERE step_number = ?",
        (horizon,),
    ).fetchone()[0]
    con.close()
    return int(n)


def find_db(run_dir: Path) -> Path:
    matches = sorted(run_dir.glob("simulation_*.db"))
    if not matches:
        raise FileNotFoundError(run_dir)
    return matches[0]


def main() -> None:
    seeds = sorted({int(p.name) for p in (MAIN / "local").iterdir() if p.is_dir()})
    local = []
    wide = []
    for seed in seeds:
        local.append(census_at(find_db(MAIN / "local" / str(seed)), HORIZON))
        wide.append(census_at(find_db(MAIN / "wide" / str(seed)), HORIZON))
    test = paired_ttest(local, wide)
    payload = {
        "n": len(seeds),
        "seeds": seeds,
        "local_census": local,
        "wide_census": wide,
        "local_minus_wide": float(test.mean_diff),
        "ci_low": float(test.ci_low),
        "ci_high": float(test.ci_high),
        "p_value": float(test.pvalue),
        "mean_local": float(sum(local) / len(local)),
        "mean_wide": float(sum(wide) / len(wide)),
        "max_abs_delta": max(abs(a - b) for a, b in zip(local, wide)),
        "rms_delta": math.sqrt(sum((a - b) ** 2 for a, b in zip(local, wide)) / len(local)),
    }
    out = ROOT / "results" / "recompute_primary.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("local_minus_wide", "ci_low", "ci_high", "n")}, indent=2))


if __name__ == "__main__":
    main()
