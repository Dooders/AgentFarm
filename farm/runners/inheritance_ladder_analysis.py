"""Compare newborns that inherited different amounts of what their parent learned.

Reads the records written by :func:`farm.runners.inheritance_ladder.run_newborn`.
Newborns are compared inside a seed first, then across seeds: each seed gives one
number, averaged over both worlds, and the tests are paired t-tests on those
numbers. A seed that is missing a run a comparison needs is left out of that
comparison and listed.

Protocol: ``docs/research/experiments/intrinsic_evolution/inheritance_dose_ladder.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from scipy.stats import t as student_t

from farm.runners.inheritance_ladder import LADDER_WORLDS, LEAST_TRAINED, MOST_TRAINED, NEWBORN_STARTS
from farm.stats import holm_adjust, one_sample_ttest

PRIMARY_AGE = 50
LONG_AGE = 300
# The smallest effect that matters, as a share of what a cold newborn gathers.
MEANINGFUL_SHARE = 0.10
STAGE_1_SEEDS = 24
ALPHA = 0.05
POWER = 0.80

# One seed's runs by (birth world, parent's world, parent's role, start).
SeedRuns = dict[tuple[str, str, str, str], dict[str, Any]]
Measure = Callable[[dict[str, Any]], float | None]


@dataclass(frozen=True)
class Comparison:
    """One difference per seed, and what a paired t-test makes of them."""

    name: str
    by_seed: dict[int, float]
    mean: float
    ci_low: float
    ci_high: float
    pvalue: float

    @property
    def sd(self) -> float:
        """Return the spread of the difference between seeds."""
        values = list(self.by_seed.values())
        if len(values) < 2:
            return math.nan
        return math.sqrt(sum((value - self.mean) ** 2 for value in values) / (len(values) - 1))

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seeds": len(self.by_seed),
            "mean": self.mean,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "pvalue": self.pvalue,
            "by_seed": {str(seed): value for seed, value in self.by_seed.items()},
        }


def group_by_seed(records: Iterable[dict[str, Any]], newborn_epsilon: float | None = None) -> dict[int, SeedRuns]:
    """Index records by seed and newborn. The longest run of a newborn is kept.

    Raises ``ValueError`` if the records mix exploration rates at birth and
    ``newborn_epsilon`` does not say which to use.
    """
    rows = [row for row in records if newborn_epsilon is None or math.isclose(row["newborn_epsilon"], newborn_epsilon)]
    rates = sorted({row["newborn_epsilon"] for row in rows})
    if len(rates) > 1:
        raise ValueError(f"These newborns were born with different exploration rates: {rates}. Choose one.")
    seeds: dict[int, SeedRuns] = {}
    for row in sorted(rows, key=lambda row: (row["host_seed"], row["steps"])):
        key = (row["host_world"], row["donor_world"], row["donor_role"], row["start"])
        seeds.setdefault(int(row["host_seed"]), {})[key] = row
    return seeds


def total_at(name: str, age: int) -> Measure:
    """Measure a newborn's running total at ``age``. A dead newborn keeps what it had."""

    def _measure(row: dict[str, Any]) -> float | None:
        value = (row["by_age"].get(str(age)) or {}).get(name)
        return None if value is None else float(value)

    return _measure


def gained_between(name: str, start_age: int, end_age: int) -> Measure:
    """Measure what a newborn added to a running total between two ages."""
    before, after = total_at(name, start_age), total_at(name, end_age)

    def _measure(row: dict[str, Any]) -> float | None:
        first, last = before(row), after(row)
        return None if first is None or last is None else last - first

    return _measure


def _start_mean(runs: SeedRuns, measure: Measure, start: str, *, at_home: bool, role: str) -> float | None:
    """Average one start over both worlds of a seed, or ``None`` if a run is missing."""
    values = []
    for host in LADDER_WORLDS:
        for donor in LADDER_WORLDS:
            if (host == donor) != at_home:
                continue
            row = runs.get((host, donor, role, start))
            value = None if row is None else measure(row)
            if value is None:
                return None
            values.append(value)
    return sum(values) / len(values)


def start_gain(
    seeds: dict[int, SeedRuns],
    measure: Measure,
    start: str,
    baseline: str,
    *,
    at_home: bool = True,
    role: str = MOST_TRAINED,
) -> dict[int, float]:
    """Return, for each complete seed, how far ``start`` is above ``baseline``."""
    gains = {}
    for seed, runs in seeds.items():
        with_start = _start_mean(runs, measure, start, at_home=at_home, role=role)
        without = _start_mean(runs, measure, baseline, at_home=at_home, role=role)
        if with_start is not None and without is not None:
            gains[seed] = with_start - without
    return gains


def compare(name: str, by_seed: dict[int, float]) -> Comparison:
    """Test whether the per-seed differences average to something other than zero."""
    values = list(by_seed.values())
    if len(values) > 1 and len(set(values)) == 1:
        # No spread to test against, so say directly whether there is a difference.
        pvalue = 1.0 if values[0] == 0 else 0.0
        return Comparison(name, by_seed, values[0], values[0], values[0], pvalue)
    result = one_sample_ttest(values)
    return Comparison(name, by_seed, result.mean_a, result.ci_low, result.ci_high, result.pvalue)


def home_gain(seeds: dict[int, SeedRuns], measure: Measure) -> Comparison:
    """Compare a full dose with none for newborns at home. The first primary test."""
    return compare("Full dose vs none, at home", start_gain(seeds, measure, "dose_1", "dose_0"))


def home_advantage(seeds: dict[int, SeedRuns], measure: Measure) -> Comparison:
    """Compare that gain at home with the gain in the other world. The second primary test."""
    home = start_gain(seeds, measure, "dose_1", "dose_0")
    away = start_gain(seeds, measure, "dose_1", "dose_0", at_home=False)
    return compare(
        "Gain at home vs gain in the other world", {seed: home[seed] - away[seed] for seed in home if seed in away}
    )


def meaningful_food(seeds: dict[int, SeedRuns]) -> float:
    """Return the smallest food difference that matters: a share of a cold newborn's food."""
    food = total_at("food_gathered", PRIMARY_AGE)
    cold = [_start_mean(runs, food, "cold", at_home=True, role=MOST_TRAINED) for runs in seeds.values()]
    known = [value for value in cold if value is not None]
    return MEANINGFUL_SHARE * sum(known) / len(known) if known else math.nan


def smallest_detectable(sd: float, seeds: int) -> float:
    """Return the smallest difference that ``seeds`` seeds would usually find.

    "Usually" is 80% of the time. It uses the 2.5% level, the stricter one that Holm
    can hold either of two tests to.
    """
    if seeds < 2:
        return math.inf
    freedom = seeds - 1
    return float((student_t.ppf(1 - ALPHA / 4, freedom) + student_t.ppf(POWER, freedom)) * sd / math.sqrt(seeds))


def seeds_needed(sd: float, difference: float, limit: int = 100_000) -> int | None:
    """Return the fewest seeds that would usually find ``difference``, or ``None`` past ``limit``."""
    if not (math.isfinite(sd) and difference > 0) or smallest_detectable(sd, limit) > difference:
        return None
    low, high = 2, limit
    while low < high:
        middle = (low + high) // 2
        if smallest_detectable(sd, middle) <= difference:
            high = middle
        else:
            low = middle + 1
    return low


def adjust_primary(tests: list[Comparison]) -> list[float]:
    """Apply Holm's correction for every planned test, including any that could not be run.

    A test with too few seeds still counts towards the number of tests. Leaving it out
    would hold the others to a weaker standard than the protocol sets.
    """
    planned = [test.pvalue if math.isfinite(test.pvalue) else 1.0 for test in tests]
    adjusted = holm_adjust(planned)
    return [value if math.isfinite(test.pvalue) else math.nan for test, value in zip(tests, adjusted, strict=True)]


def describe(comparison: Comparison, adjusted_pvalue: float, meaningful: float) -> str:
    """Say in words what a primary test shows."""
    if not math.isfinite(adjusted_pvalue):
        return "not enough seeds"
    small = max(abs(comparison.ci_low), abs(comparison.ci_high)) < meaningful
    if adjusted_pvalue < ALPHA:
        direction = "higher" if comparison.mean > 0 else "lower"
        if not math.isfinite(meaningful):
            return f"{direction}, with no cold newborns to judge its size by"
        return direction + (", but by too little to matter" if small else "")
    return "no effect that matters" if small else "unclear"


def pilot_verdict(comparison: Comparison, meaningful: float, stage_1_seeds: int = STAGE_1_SEEDS) -> str:
    """Return whether Stage 1 is worth running: ``"passes"`` or why it is not.

    ``"too_few"``: fewer than two complete seeds, or no cold newborns to compare with.
    ``"too_small"``: the pilot already rules out an effect that matters.
    ``"too_noisy"``: the pilot shows no clear difference, and Stage 1 would usually
    miss the smallest effect that matters.
    """
    if len(comparison.by_seed) < 2 or not meaningful > 0:
        return "too_few"
    if max(abs(comparison.ci_low), abs(comparison.ci_high)) < meaningful:
        return "too_small"
    clear = comparison.ci_low > 0 or comparison.ci_high < 0
    return "passes" if clear or smallest_detectable(comparison.sd, stage_1_seeds) <= meaningful else "too_noisy"


def analyze(records: Iterable[dict[str, Any]], newborn_epsilon: float | None = None) -> dict[str, Any]:
    """Run the protocol's primary tests, then every secondary comparison unadjusted."""
    seeds = group_by_seed(records, newborn_epsilon)
    food = total_at("food_gathered", PRIMARY_AGE)
    reward = total_at("reward", PRIMARY_AGE)
    meaningful = meaningful_food(seeds)

    primary = [home_gain(seeds, food), home_advantage(seeds, food)]

    def _entry(test: Comparison) -> dict[str, Any]:
        return {**test.as_dict(), "missing_seeds": sorted(set(seeds) - set(test.by_seed))}

    def _gain(name: str, measure: Measure, start: str = "dose_1", baseline: str = "dose_0", **where: Any) -> Comparison:
        return compare(name, start_gain(seeds, measure, start, baseline, **where))

    secondary = {
        f"Reward by age {PRIMARY_AGE}": [home_gain(seeds, reward), home_advantage(seeds, reward)],
        f"Food by age {PRIMARY_AGE}, each start vs dose_0, at home": [
            _gain(start, food, start) for start in NEWBORN_STARTS if start != "dose_0"
        ],
        f"Food by age {PRIMARY_AGE}, other checks": [
            _gain("Full dose vs none, in the other world", food, at_home=False),
            _gain("Full dose vs none, least trained parents", food, role=LEAST_TRAINED),
            _gain("Full dose vs a scrambled one", food, baseline="scrambled"),
        ],
        f"Full dose vs none at home, by age {LONG_AGE}": [
            _gain("Offspring", total_at("offspring", LONG_AGE)),
            _gain(f"Food from age {PRIMARY_AGE + 1}", gained_between("food_gathered", PRIMARY_AGE, LONG_AGE)),
            _gain("Share alive", total_at("alive", LONG_AGE)),
            _gain("Training updates", total_at("training_updates", LONG_AGE)),
        ],
    }
    return {
        "seeds": sorted(seeds),
        "meaningful_food": meaningful,
        "primary": [
            {**_entry(test), "pvalue_holm": pvalue, "verdict": describe(test, pvalue, meaningful)}
            for test, pvalue in zip(primary, adjust_primary(primary), strict=True)
        ],
        "secondary": {title: [_entry(test) for test in tests] for title, tests in secondary.items()},
    }


def _row(test: dict[str, Any], *extra: str) -> str:
    interval = f"{test['ci_low']:+.3f} to {test['ci_high']:+.3f}"
    cells = [test["name"], f"{test['mean']:+.3f}", interval, *extra, str(test["seeds"])]
    return "| " + " | ".join(cells) + " |"


def _missing_lines(tests: list[dict[str, Any]]) -> list[str]:
    """Name the seeds each comparison had to leave out."""
    left_out = [
        f"- {test['name']}: seeds {', '.join(map(str, test['missing_seeds']))}" for test in tests if test["missing_seeds"]
    ]
    return ["", "Left out because a run is missing:", "", *left_out] if left_out else []


def format_report(result: dict[str, Any]) -> str:
    """Render :func:`analyze` as Markdown."""
    lines = [
        f"{len(result['seeds'])} seeds: {', '.join(map(str, result['seeds'])) or 'none'}.",
        "",
        (
            f"An effect matters from {result['meaningful_food']:.3f} food, "
            f"{MEANINGFUL_SHARE:.0%} of what a cold newborn gathers at home by age {PRIMARY_AGE}."
        ),
    ]
    lines += [
        "",
        f"## Primary tests: food by age {PRIMARY_AGE}, most trained parents",
        "",
        "| Comparison | Difference | 95% interval | p (Holm) | Result | Seeds |",
        "| --- | ---: | --- | ---: | --- | ---: |",
        *(_row(test, f"{test['pvalue_holm']:.4f}", test["verdict"]) for test in result["primary"]),
        *_missing_lines(result["primary"]),
        "",
        "Everything below is secondary, and its intervals are not corrected for the number of comparisons.",
    ]
    for title, tests in result["secondary"].items():
        lines += ["", f"## {title}", "", "| Comparison | Difference | 95% interval | Seeds |", "| --- | ---: | --- | ---: |"]
        lines += [_row(test) for test in tests] + _missing_lines(tests)
    return "\n".join(lines)


def pilot_report(
    records: Iterable[dict[str, Any]], newborn_epsilon: float | None = None, stage_1_seeds: int = STAGE_1_SEEDS
) -> tuple[str, str]:
    """Return the pilot verdict and the lines that explain it."""
    seeds = group_by_seed(records, newborn_epsilon)
    meaningful = meaningful_food(seeds)
    food = home_gain(seeds, total_at("food_gathered", PRIMARY_AGE))
    reward = home_gain(seeds, total_at("reward", PRIMARY_AGE))
    verdict = pilot_verdict(food, meaningful, stage_1_seeds)
    if verdict == "too_few":
        return verdict, "Not enough complete seeds to check. Each needs cold, dose_0 and dose_1 at home in both worlds."
    needed = seeds_needed(food.sd, meaningful)
    summary = {
        "passes": "Passes.",
        "too_small": "Fails: the pilot already rules out an effect that matters.",
        "too_noisy": "Fails: no clear difference, and Stage 1 would usually miss one that matters. "
        f"It would need about {needed if needed is not None else 'more than 100,000'} seeds.",
    }[verdict]
    detectable = smallest_detectable(food.sd, stage_1_seeds)
    return verdict, "\n".join(
        [
            f"Full dose vs none at home, by age {PRIMARY_AGE}, over {len(food.by_seed)} seeds:",
            f"  food   {food.mean:+.3f} (95% interval {food.ci_low:+.3f} to {food.ci_high:+.3f})",
            f"  reward {reward.mean:+.3f} (95% interval {reward.ci_low:+.3f} to {reward.ci_high:+.3f})",
            f"An effect matters from {meaningful:.3f} food. {stage_1_seeds} seeds would usually find {detectable:.3f}.",
            summary,
        ]
    )
