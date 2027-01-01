#!/usr/bin/env python3
"""Check the frozen analysis on made-up paired datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from farm.experiments.movement_lineage_assortment.analysis import analyze_pairs

OUT = Path(__file__).resolve().parent / "fake_data_check.json"
N = 20
N_SIM = 400
SEED = 20270101


def main() -> None:
    rng = np.random.default_rng(SEED)
    true_hits = 0
    false_alarms = 0
    for _ in range(N_SIM):
        fast = rng.normal(0.10, 0.04, size=N)
        slow = fast + 0.08 + rng.normal(0.0, 0.04, size=N)
        result = analyze_pairs(slow.tolist(), fast.tolist(), manipulation_ok=True)
        if result["verdict"] == "Supported":
            true_hits += 1
    for _ in range(N_SIM):
        fast = rng.normal(0.10, 0.04, size=N)
        slow = fast + rng.normal(0.0, 0.04, size=N)
        result = analyze_pairs(slow.tolist(), fast.tolist(), manipulation_ok=True)
        if result["ci_low"] > 0 or result["ci_high"] < 0:
            false_alarms += 1
    report = {
        "n_sim": N_SIM,
        "n_pairs": N,
        "true_effect_supported_rate": true_hits / N_SIM,
        "null_interval_excludes_zero_rate": false_alarms / N_SIM,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["true_effect_supported_rate"] < 0.7:
        raise SystemExit("analysis missed a known effect too often")
    if report["null_interval_excludes_zero_rate"] > 0.12:
        raise SystemExit("false-alarm rate too high")


if __name__ == "__main__":
    main()
