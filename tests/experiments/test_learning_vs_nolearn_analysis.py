"""Unit tests for the learning-versus-no-learning analysis helpers."""

from farm.experiments.learning_vs_nolearn.analysis import analyze_pairs, verdict_from_interval


def test_verdict_supported_when_interval_above_zero() -> None:
    assert verdict_from_interval(1.0, 5.0, manipulation_ok=True) == "Supported"


def test_verdict_no_effect_when_interval_inside_sesoi() -> None:
    assert verdict_from_interval(-1.0, 1.5, manipulation_ok=True) == "No effect that matters"


def test_verdict_requires_manipulation() -> None:
    assert verdict_from_interval(4.0, 6.0, manipulation_ok=False) == "No verdict: the test did not happen"


def test_analyze_pairs_detects_clear_positive_shift() -> None:
    learning = [34, 35, 33, 36, 34, 35, 32, 37]
    no_learning = [30, 30, 29, 31, 30, 30, 28, 31]
    result = analyze_pairs(learning, no_learning, manipulation_ok=True)
    assert result["mean_diff"] > 3
    assert result["verdict"] == "Supported"
