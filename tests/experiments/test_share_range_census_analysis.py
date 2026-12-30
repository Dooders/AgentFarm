"""Unit tests for the share-range census analysis helpers."""

from farm.experiments.share_range_census.analysis import analyze_paired_census, verdict_from_interval


def test_supported_when_interval_below_zero() -> None:
    local = [10.0, 11.0, 9.0, 10.0, 8.0, 9.0]
    wide = [16.0, 15.0, 17.0, 16.0, 15.0, 16.0]
    result = analyze_paired_census(local, wide, manipulation_ok=True)
    assert result["local_minus_wide"] < 0
    assert result["verdict"] == "Supported"


def test_manipulation_failure_blocks_verdict() -> None:
    verdict = verdict_from_interval(manipulation_ok=False, ci_low=-8.0, ci_high=-4.0)
    assert verdict == "No verdict: the test did not happen"


def test_small_interval_is_no_effect_that_matters() -> None:
    verdict = verdict_from_interval(manipulation_ok=True, ci_low=-1.0, ci_high=1.5)
    assert verdict == "No effect that matters"
