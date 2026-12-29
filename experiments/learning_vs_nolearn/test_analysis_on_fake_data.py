#!/usr/bin/env python3
"""Check that the frozen analysis finds a known effect and rarely false-alarms."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from farm.experiments.learning_vs_nolearn.analysis import analyze_pairs

OUT = Path(__file__).resolve().parent / "fake_data_check.json"
N_DATASETS = 400
N_SEEDS = 20
TRUE_EFFECT = 4.0
NOISE_SD = 4.0
RNG = np.random.default_rng(20261229)


def _one(effect: float) -> dict:
    no_learning = RNG.normal(30.0, NOISE_SD, size=N_SEEDS)
    learning = no_learning + effect + RNG.normal(0.0, NOISE_SD, size=N_SEEDS)
    return analyze_pairs(learning.tolist(), no_learning.tolist(), manipulation_ok=True)


def main() -> None:
    effect_hits = 0
    null_alarms = 0
    for _ in range(N_DATASETS):
        treated = _one(TRUE_EFFECT)
        if treated["verdict"] == "Supported":
            effect_hits += 1
        null = _one(0.0)
        if null["verdict"] in {"Supported", "Contradicted"}:
            null_alarms += 1
    report = {
        "n_datasets": N_DATASETS,
        "n_seeds": N_SEEDS,
        "true_effect": TRUE_EFFECT,
        "noise_sd": NOISE_SD,
        "supported_when_effect_present": effect_hits / N_DATASETS,
        "directional_alarm_when_null": null_alarms / N_DATASETS,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["supported_when_effect_present"] < 0.70:
        raise SystemExit("analysis missed a known effect too often")
    if report["directional_alarm_when_null"] > 0.12:
        raise SystemExit("analysis false-alarm rate is too high")


if __name__ == "__main__":
    main()
