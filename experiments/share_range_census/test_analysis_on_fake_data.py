#!/usr/bin/env python3
"""Check the frozen analysis on made-up paired datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from farm.experiments.share_range_census.analysis import analyze_paired_census

ROOT = Path(__file__).resolve().parent
N_DATASETS = 400
N_SEEDS = 20
TRUE_EFFECT = -4.0
NOISE_SD = 4.0
SEED = 20261230


def _one(rng: np.random.Generator, effect: float) -> dict:
    wide = rng.normal(20.0, 5.0, size=N_SEEDS)
    local = wide + effect + rng.normal(0.0, NOISE_SD, size=N_SEEDS)
    return analyze_paired_census(local.tolist(), wide.tolist(), manipulation_ok=True)


def main() -> None:
    rng = np.random.default_rng(SEED)
    effect_hits = 0
    false_alarms = 0
    half = N_DATASETS // 2
    for _ in range(half):
        result = _one(rng, TRUE_EFFECT)
        if result["verdict"] == "Supported":
            effect_hits += 1
    for _ in range(half):
        result = _one(rng, 0.0)
        if result["verdict"] in {"Supported", "Contradicted"}:
            false_alarms += 1
    payload = {
        "n_effect_datasets": half,
        "n_null_datasets": half,
        "supported_when_effect": effect_hits,
        "supported_rate_when_effect": effect_hits / half,
        "false_alarms": false_alarms,
        "false_alarm_rate": false_alarms / half,
        "true_effect": TRUE_EFFECT,
        "noise_sd": NOISE_SD,
        "n_seeds": N_SEEDS,
    }
    out = ROOT / "fake_data_check.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["supported_rate_when_effect"] < 0.7:
        raise SystemExit("analysis missed too many real effects")
    if payload["false_alarm_rate"] > 0.12:
        raise SystemExit("false alarm rate too high")


if __name__ == "__main__":
    main()
