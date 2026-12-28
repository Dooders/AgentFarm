"""The inheritance ladder's tests, on newborn records with known answers."""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import pytest
from scipy.stats import ttest_1samp

from farm.runners import inheritance_ladder_analysis as analysis
from farm.runners.inheritance_ladder import LADDER_WORLDS, LEAST_TRAINED, MOST_TRAINED, NEWBORN_STARTS

COLD_FOOD = 10.0


def _record(seed: int, host: str, donor: str, start: str, food: float, **overrides) -> dict:
    long_run = start in ("dose_0", "dose_1")
    totals = {"food_gathered": food, "reward": food / 10, "alive": True, "offspring": 0, "training_updates": 3}
    by_age = {"50": totals, "100": {**totals, "food_gathered": food * 2}}
    if long_run:
        by_age["300"] = {**totals, "food_gathered": food * 6, "offspring": 2}
    return {
        "host_world": host,
        "host_seed": seed,
        "donor_world": donor,
        "donor_seed": seed,
        "donor_role": MOST_TRAINED,
        "start": start,
        "repeat": 0,
        "steps": 300 if long_run else 100,
        "newborn_epsilon": 0.2,
        "by_age": by_age,
        **overrides,
    }


def _stage(
    home_gains: list[float],
    away_gains: list[float] | None = None,
    *,
    luck: Callable[[], float] = lambda: 0.0,
    repeats: int = 1,
) -> list[dict]:
    """Return every newborn of each seed, with the given gain from a full dose."""
    away_gains = away_gains or [0.0] * len(home_gains)
    records = []
    for seed, (home, away) in enumerate(zip(home_gains, away_gains, strict=True), start=1):
        for host in LADDER_WORLDS:
            for donor in LADDER_WORLDS:
                for role in (MOST_TRAINED, LEAST_TRAINED):
                    for start in NEWBORN_STARTS:
                        gain = (home if host == donor else away) if start == "dose_1" else 0.0
                        for repeat in range(repeats):
                            food = COLD_FOOD + gain + luck()
                            records.append(
                                _record(seed, host, donor, start, food, donor_role=role, repeat=repeat)
                            )
    return records


def _comparison(seed_means: list[float], wobble: float = 0.0, repeats: int = 2) -> analysis.Comparison:
    """Return a comparison whose repeats sit ``wobble`` above and below each seed's mean."""
    signs = [1 if repeat % 2 else -1 for repeat in range(repeats)]
    return analysis.compare(
        "test",
        {
            seed: {repeat: mean + sign * wobble for repeat, sign in enumerate(signs)}
            for seed, mean in enumerate(seed_means)
        },
    )


def test_primary_tests_match_a_paired_t_test_by_hand():
    home, away = [1.0, 2.0, 4.0, 3.0, 2.5], [0.5, 0.0, 1.5, -0.5, 1.0]

    first, second = analysis.analyze(_stage(home, away))["primary"]

    assert first["mean"] == pytest.approx(2.5)
    assert first["pvalue"] == pytest.approx(ttest_1samp(home, 0).pvalue)
    differences = [h - a for h, a in zip(home, away, strict=True)]
    interval = ttest_1samp(differences, 0).confidence_interval()
    assert second["mean"] == pytest.approx(2.0)
    assert (second["ci_low"], second["ci_high"]) == pytest.approx((interval.low, interval.high))
    # Holm doubles the smaller p-value, and the larger one can never end up below it.
    low, high = sorted((first["pvalue"], second["pvalue"]))
    adjusted = sorted((first["pvalue_holm"], second["pvalue_holm"]))
    assert adjusted == pytest.approx([2 * low, max(2 * low, high)])
    assert first["verdict"] == "higher"


def test_each_seed_averages_both_worlds():
    records = _stage([0.0, 0.0])
    for row in records:
        if row["host_world"] == row["donor_world"] == "patchy" and row["start"] == "dose_1":
            row["by_age"]["50"]["food_gathered"] += 4.0

    seeds = analysis.group_by_seed(records)

    gains = analysis.start_gains(seeds, analysis.total_at("food_gathered", 50), "dose_1", "dose_0")
    assert gains == {1: {0: 2.0}, 2: {0: 2.0}}


def test_repeats_make_a_seed_steadier_but_do_not_count_as_seeds():
    rng = random.Random(4)
    records = _stage([1.0, 2.0, 4.0], luck=lambda: rng.gauss(0, 1), repeats=5)

    first = analysis.analyze(records)["primary"][0]

    assert (first["seeds"], first["repeats"]) == (3, 5)
    # By hand: average a seed's ten home newborns per start, then test three numbers.
    by_seed = []
    for seed in (1, 2, 3):
        food = {
            start: [
                row["by_age"]["50"]["food_gathered"]
                for row in records
                if row["host_seed"] == seed
                and row["host_world"] == row["donor_world"]
                and row["donor_role"] == MOST_TRAINED
                and row["start"] == start
            ]
            for start in ("dose_0", "dose_1")
        }
        assert len(food["dose_1"]) == 10
        by_seed.append(sum(food["dose_1"]) / 10 - sum(food["dose_0"]) / 10)
    assert list(first["by_seed"].values()) == pytest.approx(by_seed)
    assert first["pvalue"] == pytest.approx(ttest_1samp(by_seed, 0).pvalue)


def test_only_repeats_that_both_starts_have_are_compared():
    records = [
        row
        for row in _stage([1.0, 2.0, 3.0], repeats=4)
        if row["repeat"] == 0 or row["start"] in ("cold", "dose_0", "dose_1")
    ]
    for row in records:
        if row["start"] == "dose_0" and row["repeat"] > 0:
            row["by_age"]["50"]["food_gathered"] -= 100

    result = analysis.analyze(records)

    assert result["primary"][0]["repeats"] == 4
    starts = {test["name"]: test for test in result["secondary"]["Food by age 50, each start vs dose_0, at home"]}
    assert (starts["scrambled"]["repeats"], starts["scrambled"]["mean"]) == (1, 0.0)
    assert starts["scrambled"]["missing_seeds"] == []


def test_a_seed_with_fewer_repeats_than_the_others_is_left_out():
    records = [row for row in _stage([1.0, 2.0, 3.0], repeats=3) if (row["host_seed"], row["repeat"]) != (3, 2)]

    first = analysis.analyze(records)["primary"][0]

    assert (first["seeds"], first["repeats"], first["missing_seeds"]) == (2, 3, [3])


def test_a_seed_with_a_missing_run_is_left_out_and_listed():
    records = [
        row
        for row in _stage([1.0, 2.0, 3.0])
        if not (row["host_seed"] == 2 and row["host_world"] == "patchy" and row["start"] == "dose_1")
    ]

    result = analysis.analyze(records)

    assert set(result["primary"][0]["by_seed"]) == {"1", "3"}
    assert result["primary"][0]["missing_seeds"] == [2]
    assert "- Full dose vs none, at home: seeds 2" in analysis.format_report(result)


def test_seeds_left_out_of_a_secondary_comparison_are_listed_too():
    records = [
        row for row in _stage([1.0, 2.0, 3.0]) if not (row["host_seed"] == 2 and row["start"] == "scrambled")
    ]

    result = analysis.analyze(records)
    report = analysis.format_report(result)

    assert all(test["missing_seeds"] == [] for test in result["primary"])
    assert "- scrambled: seeds 2" in report
    assert "- Full dose vs a scrambled one: seeds 2" in report
    assert "Left out" not in analysis.format_report(analysis.analyze(_stage([1.0, 2.0, 3.0])))


def test_comparisons_that_were_never_run_are_named_once():
    records = [
        row
        for row in _stage([1.0, 2.0, 3.0])
        if row["start"] in ("cold", "dose_0", "dose_1") and row["donor_role"] == MOST_TRAINED
    ]

    report = analysis.format_report(analysis.analyze(records))

    assert "No complete seed for: dose_0.25, dose_0.5, dose_0.75, dose_1_memories, scrambled." in report
    assert "nan" not in report
    assert "Left out" not in report


def test_a_primary_test_that_cannot_run_still_counts_in_the_correction():
    records = [row for row in _stage([1.0, 2.0, 4.0, 3.0]) if row["host_world"] == row["donor_world"]]

    first, second = analysis.analyze(records)["primary"]

    assert first["pvalue_holm"] == pytest.approx(2 * first["pvalue"])
    assert math.isnan(second["pvalue_holm"])
    assert second["verdict"] == "not enough seeds"


def test_size_is_not_judged_without_cold_newborns():
    records = [row for row in _stage([5.0, 6.0, 7.0, 6.0]) if row["start"] != "cold"]

    assert analysis.analyze(records)["primary"][0]["verdict"] == "higher, with no cold newborns to judge its size by"


def test_least_trained_parents_do_not_reach_the_primary_tests():
    records = _stage([1.0, 2.0, 3.0])
    before = analysis.analyze(records)["primary"]
    for row in records:
        if row["donor_role"] == LEAST_TRAINED and row["start"] == "dose_1":
            row["by_age"]["50"]["food_gathered"] = 99.0

    assert analysis.analyze(records)["primary"] == before


def test_secondary_measures_use_their_own_ages():
    result = analysis.analyze(_stage([1.0, 2.0, 3.0]))["secondary"]

    reward = result["Reward by age 50"][0]
    assert reward["mean"] == pytest.approx(0.2)
    late = {test["name"]: test for test in result["Full dose vs none at home, by age 300"]}
    # Food by 300 is six times food by 50, so five times the gain comes after age 50.
    assert late["Food from age 51"]["mean"] == pytest.approx(10.0)
    assert late["Offspring"]["mean"] == 0.0
    starts = {test["name"]: test["mean"] for test in result["Food by age 50, each start vs dose_0, at home"]}
    assert starts["dose_1"] == pytest.approx(2.0)
    assert starts["cold"] == starts["scrambled"] == pytest.approx(0.0)


def test_the_longest_run_of_a_newborn_is_kept_and_rates_are_not_mixed():
    records = _stage([1.0, 2.0])
    short = {**records[0], "steps": 50, "by_age": {"50": {"food_gathered": -1.0}}}
    seeds = analysis.group_by_seed([short, *records, short])
    key = (short["host_world"], short["donor_world"], short["donor_role"], short["start"], 0)
    assert seeds[1][key] is records[0]

    explorers = [{**row, "newborn_epsilon": 1.0} for row in records]
    with pytest.raises(ValueError, match="different exploration rates"):
        analysis.analyze([*records, *explorers])
    assert analysis.analyze([*records, *explorers], newborn_epsilon=1.0)["seeds"] == [1, 2]


@pytest.mark.parametrize(
    ("low", "high", "pvalue", "verdict"),
    [
        (0.2, 3.0, 0.01, "higher"),
        (-3.0, -0.2, 0.01, "lower"),
        (0.1, 0.9, 0.01, "higher, but by too little to matter"),
        (-0.9, 0.8, 0.8, "no effect that matters"),
        (-0.9, 1.1, 0.8, "unclear"),
        # Its own interval is clear of zero, but Holm's correction is not.
        (0.1, 3.0, 0.07, "unclear"),
        (math.nan, math.nan, math.nan, "not enough seeds"),
    ],
)
def test_verdicts(low, high, pvalue, verdict):
    comparison = analysis.Comparison("test", {}, (low + high) / 2, low, high, pvalue)

    assert analysis.describe(comparison, pvalue, meaningful=1.0) == verdict


def test_seeds_needed_is_the_smallest_number_that_is_enough():
    needed = analysis.seeds_needed(sd=3.0, difference=1.0)

    assert analysis.smallest_detectable(3.0, needed) <= 1.0 < analysis.smallest_detectable(3.0, needed - 1)
    assert analysis.seeds_needed(sd=3.0, difference=0.0) is None
    assert analysis.seeds_needed(sd=math.nan, difference=1.0) is None


def test_smallest_detectable_is_found_about_four_times_in_five():
    rng = random.Random(0)
    effect = analysis.smallest_detectable(1.0, 24)
    found = 0
    for _ in range(2000):
        sample = [rng.gauss(effect, 1.0) for _ in range(24)]
        found += ttest_1samp(sample, 0).pvalue < analysis.ALPHA / 2

    assert found / 2000 == pytest.approx(analysis.POWER, abs=0.04)


def test_luck_is_told_apart_from_differences_between_seeds():
    # Repeats at mean +/- 3 vary by 18, and half of that is left in each seed's average.
    comparison = _comparison([0.0, 10.0, 20.0], wobble=3.0)

    assert comparison.luck_variance == pytest.approx(18.0)
    assert comparison.seed_variance == pytest.approx(100.0 - 9.0)
    assert comparison.sd_with(6) == pytest.approx(math.sqrt(91.0 + 3.0))
    # Seeds closer together than luck alone would put them: no difference to speak of.
    assert _comparison([0.0, 1.0, 2.0], wobble=3.0).seed_variance == 0.0


def test_stage_1_defaults_to_thirty_seeds():
    assert analysis.STAGE_1_SEEDS == 30
    assert analysis.MAX_REPEATS == 20


def test_repeats_needed_is_the_smallest_number_that_is_enough():
    comparison = _comparison([0.0, 0.1, -0.1, 0.0], wobble=2.0)

    needed = analysis.repeats_needed(comparison, difference=0.75)

    assert 1 < needed <= analysis.MAX_REPEATS
    assert analysis.smallest_detectable(comparison.sd_with(needed), analysis.STAGE_1_SEEDS) <= 0.75
    assert analysis.smallest_detectable(comparison.sd_with(needed - 1), analysis.STAGE_1_SEEDS) > 0.75
    assert needed == analysis.repeats_needed(comparison, difference=0.75, seeds=30)
    # More seeds need fewer repeats for the same luck.
    assert needed < analysis.repeats_needed(comparison, difference=0.75, seeds=24)
    assert analysis.repeats_needed(_comparison([0.0, 0.1], wobble=20.0), difference=0.75) is None
    # One repeat says nothing about luck.
    assert analysis.repeats_needed(_comparison([0.0, 0.1], repeats=1), difference=0.75) is None


def _pilot(gains: list[float], wobble: float = 0.0, repeats: int = 2) -> tuple[str, str]:
    """Judge a pilot whose gains swing by ``wobble`` between repeats. 1 food is what matters."""
    records = _stage(gains, repeats=repeats)
    for row in records:
        if row["start"] == "dose_1":
            row["by_age"]["50"]["food_gathered"] += wobble if row["repeat"] % 2 else -wobble
    return analysis.pilot_report(records)


@pytest.mark.parametrize(
    ("gains", "wobble", "verdict"),
    [
        ([0.1, -0.1, 0.2, -0.2], 0.0, "too_small"),
        # The seeds themselves disagree, and repeats cannot fix that.
        ([5.0, -4.0, 6.0, -5.0], 0.0, "too_noisy"),
        # The seeds agree well enough, but there is more luck than 20 repeats can average out.
        ([1.5, -1.0, 1.0, -0.5], 30.0, "too_noisy"),
        # Luck that repeats can average out.
        ([1.5, -1.0, 1.0, -0.5], 2.0, "passes"),
        # Seeds disagree, but the difference is clear anyway, in either direction.
        ([5.0, 9.0, 4.0, 8.0], 0.0, "passes"),
        ([-5.0, -9.0, -4.0, -8.0], 0.0, "passes"),
        ([2.0], 0.0, "too_few"),
    ],
)
def test_pilot_verdicts(gains, wobble, verdict):
    assert _pilot(gains, wobble)[0] == verdict


def test_a_pilot_needs_a_second_repeat():
    verdict, report = _pilot([1.5, -1.0, 1.0, -0.5], repeats=1)

    assert verdict == "too_few"
    assert "two repeats" in report


def test_pilot_verdict_uses_thirty_seeds_by_default():
    # These seeds disagree enough that 24 seeds would still miss a 10% effect,
    # but 30 seeds would not. The default has to follow the Stage 1 plan.
    comparison = _comparison([-4.0, -4.0, -4.0, 1.0], wobble=0.0)

    assert analysis.pilot_verdict(comparison, meaningful=1.0, stage_1_seeds=24) == "too_noisy"
    assert analysis.pilot_verdict(comparison, meaningful=1.0, stage_1_seeds=30) == "passes"
    assert analysis.pilot_verdict(comparison, meaningful=1.0) == "passes"


def test_pilot_reports_how_many_repeats_each_primary_test_needs():
    report = _pilot([1.5, -1.0, 1.0, -0.5], wobble=2.0)[1]

    assert "over 4 seeds with 2 repeats" in report
    assert "with 30 seeds" in report
    assert "first primary test: about" in report
    assert "second primary test: " in report


def test_pilot_seldom_fails_when_enough_repeats_would_do():
    """Six seeds guess badly at how much seeds differ, so the rule must allow for it."""
    rng = random.Random(2)
    failed = 0
    for _ in range(400):
        gains = {seed: {repeat: rng.gauss(0, 3.8) for repeat in range(10)} for seed in range(6)}
        # This much luck needs about 12 repeats.
        failed += analysis.pilot_verdict(analysis.compare("test", gains), 0.75) == "too_noisy"

    assert failed / 400 < 0.08


def test_a_pilot_without_cold_newborns_cannot_be_judged():
    records = [row for row in _stage([5.0, 6.0, 7.0], repeats=2) if row["start"] != "cold"]

    assert analysis.pilot_report(records)[0] == "too_few"


def test_primary_tests_rarely_find_an_effect_that_is_not_there():
    rng = random.Random(1)
    false_alarms = 0
    for _ in range(300):
        result = analysis.analyze(_stage([0.0] * 8, luck=lambda: rng.gauss(0, 3)))
        false_alarms += any(test["pvalue_holm"] < analysis.ALPHA for test in result["primary"])

    assert false_alarms / 300 < 0.09


def test_no_records_give_a_report_instead_of_an_error():
    result = analysis.analyze([])

    assert [test["verdict"] for test in result["primary"]] == ["not enough seeds"] * 2
    assert "0 seeds" in analysis.format_report(result)
    assert analysis.pilot_report([])[0] == "too_few"
