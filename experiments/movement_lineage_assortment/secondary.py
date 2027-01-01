#!/usr/bin/env python3
"""Secondary measures and rival checks. Not the primary conclusion."""

from __future__ import annotations

import json
from pathlib import Path

from farm.stats import paired_ttest

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def _pair(records, seeds, key):
    by_key = {(r["arm"], int(r["seed"])): r for r in records}
    slow = [by_key[("slow", s)][key] for s in seeds]
    fast = [by_key[("fast", s)][key] for s in seeds]
    return slow, fast


def _maybe_test(slow, fast):
    if any(v is None for v in slow + fast):
        return {"status": "missing values"}
    test = paired_ttest([float(v) for v in slow], [float(v) for v in fast])
    return {
        "mean_slow": float(test.mean_a),
        "mean_fast": float(test.mean_b),
        "mean_diff_slow_minus_fast": float(test.mean_diff),
        "ci_low": float(test.ci_low),
        "ci_high": float(test.ci_high),
        "p_value": float(test.pvalue),
    }


def main() -> None:
    records = json.loads((RESULTS / "main_records.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in json.loads((ROOT / "main_seeds.json").read_text(encoding="utf-8"))]
    out = {
        "census_window_mean": _maybe_test(*_pair(records, seeds, "census_window_mean")),
        "deaths_window": _maybe_test(*_pair(records, seeds, "deaths_window")),
        "kin_share_fraction_window": _maybe_test(*_pair(records, seeds, "kin_share_fraction_window")),
        "assortment_early": _maybe_test(*_pair(records, seeds, "assortment_early")),
    }
    (RESULTS / "secondary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
