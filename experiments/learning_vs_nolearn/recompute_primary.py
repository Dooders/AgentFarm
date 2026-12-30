#!/usr/bin/env python3
"""Second, separately written primary calculation from the same records."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "results" / "main_records.json"
OUT = ROOT / "results" / "recompute_primary.json"


def main() -> None:
    rows = json.loads(RECORDS.read_text(encoding="utf-8"))
    by_seed: dict[int, dict[str, float]] = {}
    for row in rows:
        by_seed.setdefault(int(row["seed"]), {})[row["arm"]] = float(row["late_census"])
    seeds = sorted(by_seed)
    diffs = np.array([by_seed[s]["learning"] - by_seed[s]["no_learning"] for s in seeds], dtype=float)
    n = diffs.size
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    payload = {
        "n": int(n),
        "mean_diff": mean,
        "ci_low": mean - tcrit * se,
        "ci_high": mean + tcrit * se,
        "seeds": seeds,
        "diffs": diffs.tolist(),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
