"""Tests for intrinsic-threshold analysis helpers."""

from __future__ import annotations

import math

import pytest

from farm.analysis.intrinsic_thresholds import (
    aggregate_family_sweep,
    detect_threshold,
    early_warning_indicators,
    habitat_isolation_index,
    lag1_autocorrelation,
    mean_trajectory,
    pad_series,
    rolling_early_warning,
    shannon_diversity,
    summarize_hysteresis,
)


def test_lag1_autocorrelation_detects_smooth_series():
    series = [float(i) for i in range(40)]
    assert lag1_autocorrelation(series) > 0.8


def test_early_warning_variance_rises_on_noisy_tail():
    stable = [20] * 20
    noisy = [20, 4, 22, 3, 19, 2, 21, 5, 18, 1]
    stable_warn = early_warning_indicators(stable, window=10)
    noisy_warn = early_warning_indicators(noisy, window=10)
    assert noisy_warn["variance"] > stable_warn["variance"]
    assert noisy_warn["n_observed"] == 10


def test_early_warning_rejects_tiny_window():
    with pytest.raises(ValueError):
        early_warning_indicators([1, 2, 3], window=1)


def test_shannon_diversity_zero_for_monoculture():
    assert shannon_diversity({"system": 10}) == 0.0
    mixed = shannon_diversity({"system": 5, "independent": 5})
    assert mixed == pytest.approx(math.log(2))


def test_habitat_isolation_higher_for_clustered_layout():
    width = 50.0
    height = 50.0
    spread = [(5.0, 5.0), (45.0, 5.0), (5.0, 45.0), (45.0, 45.0), (25.0, 25.0)]
    clustered = [(10.0, 10.0), (10.5, 10.2), (11.0, 9.8), (40.0, 40.0), (40.4, 39.7)]
    assert habitat_isolation_index(clustered, width=width, height=height) > habitat_isolation_index(
        spread, width=width, height=height
    )


def test_detect_threshold_finds_abrupt_productivity_drop():
    estimate = detect_threshold(
        "ecological_productivity",
        driver_values=[0.02, 0.05, 0.08, 0.12, 0.16],
        persistence=[0.0, 0.0, 1.0, 1.0, 1.0],
    )
    assert estimate.driver_at_threshold == 0.05
    assert estimate.crossing_rule == "largest_adjacent_drop"
    assert estimate.abruptness > 0.0


def test_detect_threshold_orders_fragmentation_as_increasing_stress():
    estimate = detect_threshold(
        "habitat_fragmentation",
        driver_values=[0.0, 0.25, 0.5, 0.75, 1.0],
        persistence=[1.0, 1.0, 1.0, 0.0, 0.0],
    )
    assert estimate.driver_at_threshold == 0.75


def test_aggregate_family_sweep_computes_persistence_probability():
    rows = [
        {
            "driver_value": 0.1,
            "persisted": True,
            "extinct": False,
            "collapsed": False,
            "final_population": 12,
            "type_diversity": 0.8,
            "isolation_index": 0.2,
            "early_warning": {"variance": 1.0},
            "final_gene_statistics": {"learning_rate": {"mean": 0.01}},
        },
        {
            "driver_value": 0.1,
            "persisted": False,
            "extinct": True,
            "collapsed": True,
            "final_population": 0,
            "type_diversity": 0.0,
            "isolation_index": 0.4,
            "early_warning": {"variance": 4.0},
            "final_gene_statistics": {},
        },
        {
            "driver_value": 0.2,
            "persisted": True,
            "extinct": False,
            "collapsed": True,
            "final_population": 20,
            "type_diversity": 1.0,
            "isolation_index": 0.6,
            "early_warning": {"variance": 0.5},
            "final_gene_statistics": {"learning_rate": {"mean": 0.02}},
        },
    ]
    summary = aggregate_family_sweep("ecological_productivity", rows)
    assert summary.levels[0]["persistence_probability"] == pytest.approx(0.5)
    assert summary.levels[0]["collapse_probability"] == pytest.approx(0.5)
    assert summary.levels[1]["collapse_probability"] == pytest.approx(1.0)
    assert summary.levels[1]["mean_final_population"] == pytest.approx(20.0)
    assert summary.levels[0]["mean_isolation_index"] == pytest.approx(0.3)
    assert summary.levels[1]["mean_isolation_index"] == pytest.approx(0.6)
    assert summary.threshold is not None


def test_summarize_hysteresis_flags_failed_recovery():
    result = summarize_hysteresis(
        degraded_final=[2, 1],
        restored_final=[3, 2],
        healthy_final=[20, 18],
    )
    assert result["irreversible"] is True
    assert result["recovery_fraction"] < 0.3
    assert result["hysteresis_gap"] > 10


def test_summarize_hysteresis_full_recovery_when_regimes_match():
    result = summarize_hysteresis(
        degraded_final=[7],
        restored_final=[7],
        healthy_final=[7],
    )
    assert result["recovery_fraction"] == pytest.approx(1.0)
    assert result["irreversible"] is False


def test_summarize_hysteresis_scores_near_match_when_controls_agree():
    result = summarize_hysteresis(
        degraded_final=[10],
        restored_final=[9],
        healthy_final=[10],
    )
    assert result["recovery_fraction"] == pytest.approx(0.9)
    zero = summarize_hysteresis(
        degraded_final=[0],
        restored_final=[0],
        healthy_final=[0],
    )
    assert zero["recovery_fraction"] == pytest.approx(1.0)


def test_mean_trajectory_holds_extinct_runs_at_terminal_census():
    assert pad_series([4, 2, 0], 5) == [4.0, 2.0, 0.0, 0.0, 0.0]
    mean = mean_trajectory([[10, 8, 6], [4, 0]])
    assert mean == pytest.approx([7.0, 4.0, 3.0])


def test_rolling_early_warning_rises_when_population_starts_swinging():
    stable = rolling_early_warning([10] * 12, window=4)
    swinging = rolling_early_warning([10, 10, 10, 10, 4, 12, 3, 11, 2, 13, 1, 14], window=4)
    assert stable["variance"][-1] == pytest.approx(0.0)
    assert swinging["variance"][-1] > stable["variance"][-1]
