"""Compare newborns that inherited different amounts of what their parent learned.

Reads the records written by :func:`farm.runners.inheritance_ladder.run_newborn`.
Newborns are compared inside a seed first, then across seeds: each seed gives one
number, averaged over both worlds and every repeat, and the tests are paired
t-tests on those numbers. Repeats of one newborn are not independent evidence, so
they make a seed's number steadier but never count as extra seeds. A seed that is
missing a run a comparison needs is left out of that comparison and listed.

Protocol: ``docs/research/experiments/intrinsic_evolution/inheritance_dose_ladder.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from scipy.stats import chi2
from scipy.stats import t as student_t

from farm.runners.inheritance_ladder import LADDER_WORLDS, LEAST_TRAINED, MOST_TRAINED, NEWBORN_STARTS
from farm.stats import holm_adjust, one_sample_ttest

PRIMARY_AGE = 50
LONG_AGE = 300
# The smallest effect that matters, as a share of what a cold newborn gathers.
MEANINGFUL_SHARE = 0.10
STAGE_1_SEEDS = 30
# The most repeats Stage 1 may use. Past this, more seeds are the better buy.
MAX_REPEATS = 20
ALPHA = 0.05
POWER = 0.80

# One seed's runs by (birth world, parent's world, parent's role, start, repeat).
SeedRuns = dict[tuple[str, str, str, str, int], dict[str, Any]]
# How far one start is above another, by seed and then by repeat.
Gains = dict[int, dict[int, float]]
Measure = Callable[[dict[str, Any]], float | None]


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values)


def _variance(values: Sequence[float]) -> float:
    centre = _mean(values)
    return sum((value - centre) ** 2 for value in values) / (len(values) - 1)


@dataclass(frozen=True)
class Comparison:
    """One difference per seed, and what a paired t-test makes of them."""

    name: str
    gains: Gains
    mean: float
    ci_low: float
    ci_high: float
    pvalue: float

    @property
    def by_seed(self) -> dict[int, float]:
        """Return each seed's difference, averaged over its repeats."""
        return {seed: _mean(repeats.values()) for seed, repeats in self.gains.items()}

    @property
    def repeats(self) -> int:
        """Return how many repeats each seed has. It is the same for all of them."""
        return min((len(repeats) for repeats in self.gains.values()), default=0)

    @property
    def luck_variance(self) -> float:
        """Return how much the difference varies between repeats of the same seed."""
        if self.repeats < 2:
            return math.nan
        return _mean(_variance(list(repeats.values())) for repeats in self.gains.values())

    @property
    def seed_variance(self) -> float:
        """Return how much it varies between seeds once luck is taken out."""
        if len(self.gains) < 2:
            return math.nan
        return max(0.0, _variance(list(self.by_seed.values())) - self.luck_variance / self.repeats)

    def sd_with(self, repeats: int) -> float:
        """Return the spread between seeds to expect if each had ``repeats`` repeats."""
        return math.sqrt(self.seed_variance + self.luck_variance / repeats)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seeds": len(self.gains),
            "repeats": self.repeats,
            "mean": self.mean,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "pvalue": self.pvalue,
            "by_seed": {str(seed): value for seed, value in self.by_seed.items()},
        }


def group_by_seed(records: Iterable[dict[str, Any]], newborn_epsilon: float | None = None) -> dict[int, SeedRuns]:
    """Index records by seed, newborn and repeat. The longest run of each is kept.

    Raises ``ValueError`` if the records mix exploration rates at birth and
    ``newborn_epsilon`` does not say which to use.
    """
    rows = [row for row in records if newborn_epsilon is None or math.isclose(row["newborn_epsilon"], newborn_epsilon)]
    rates = sorted({row["newborn_epsilon"] for row in rows})
    if len(rates) > 1:
        raise ValueError(f"These newborns were born with different exploration rates: {rates}. Choose one.")
    seeds: dict[int, SeedRuns] = {}
    for row in sorted(rows, key=lambda row: (row["host_seed"], row["steps"])):
        key = (row["host_world"], row["donor_world"], row["donor_role"], row["start"], row["repeat"])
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


def _start_values(runs: SeedRuns, measure: Measure, start: str, *, at_home: bool, role: str) -> dict[int, float]:
    """Average one start over both worlds of a seed, for each repeat that has every run."""
    cells = [(host, donor) for host in LADDER_WORLDS for donor in LADDER_WORLDS if (host == donor) == at_home]
    by_repeat = {}
    for repeat in sorted({key[-1] for key in runs}):
        rows = [runs.get((host, donor, role, start, repeat)) for host, donor in cells]
        values = [None if row is None else measure(row) for row in rows]
        known = [value for value in values if value is not None]
        if len(known) == len(cells):
            by_repeat[repeat] = _mean(known)
    return by_repeat


def start_gains(
    seeds: dict[int, SeedRuns],
    measure: Measure,
    start: str,
    baseline: str,
    *,
    at_home: bool = True,
    role: str = MOST_TRAINED,
) -> Gains:
    """Return how far ``start`` is above ``baseline`` in each repeat of each complete seed.

    A seed is complete when it has every repeat that any seed has for this comparison.
    Starts may have different numbers of repeats. Only those that both have are used.
    """
    gains: Gains = {}
    for seed, runs in seeds.items():
        with_start = _start_values(runs, measure, start, at_home=at_home, role=role)
        without = _start_values(runs, measure, baseline, at_home=at_home, role=role)
        gains[seed] = {repeat: with_start[repeat] - without[repeat] for repeat in with_start if repeat in without}
    planned = {repeat for repeats in gains.values() for repeat in repeats}
    return {seed: repeats for seed, repeats in gains.items() if repeats and set(repeats) == planned}


def compare(name: str, gains: Gains) -> Comparison:
    """Test whether the per-seed differences average to something other than zero."""
    values = [_mean(repeats.values()) for repeats in gains.values()]
    if len(values) > 1 and len(set(values)) == 1:
        # No spread to test against, so say directly whether there is a difference.
        pvalue = 1.0 if values[0] == 0 else 0.0
        return Comparison(name, gains, values[0], values[0], values[0], pvalue)
    result = one_sample_ttest(values)
    return Comparison(name, gains, result.mean_a, result.ci_low, result.ci_high, result.pvalue)


def home_gain(seeds: dict[int, SeedRuns], measure: Measure) -> Comparison:
    """Compare a full dose with none for newborns at home. The first primary test."""
    return compare("Full dose vs none, at home", start_gains(seeds, measure, "dose_1", "dose_0"))


def home_advantage(seeds: dict[int, SeedRuns], measure: Measure) -> Comparison:
    """Compare that gain at home with the gain in the other world. The second primary test."""
    home = start_gains(seeds, measure, "dose_1", "dose_0")
    away = start_gains(seeds, measure, "dose_1", "dose_0", at_home=False)
    both = {
        seed: {repeat: home[seed][repeat] - away[seed][repeat] for repeat in home[seed] if repeat in away[seed]}
        for seed in home
        if seed in away
    }
    return compare("Gain at home vs gain in the other world", {seed: gains for seed, gains in both.items() if gains})


def meaningful_food(seeds: dict[int, SeedRuns]) -> float:
    """Return the smallest food difference that matters: a share of a cold newborn's food."""
    food = total_at("food_gathered", PRIMARY_AGE)
    cold = [_start_values(runs, food, "cold", at_home=True, role=MOST_TRAINED) for runs in seeds.values()]
    known = [_mean(by_repeat.values()) for by_repeat in cold if by_repeat]
    return MEANINGFUL_SHARE * _mean(known) if known else math.nan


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


def repeats_needed(comparison: Comparison, difference: float, seeds: int = STAGE_1_SEEDS) -> int | None:
    """Return the fewest repeats with which ``seeds`` seeds would usually find ``difference``.

    Returns ``None`` if :data:`MAX_REPEATS` is not enough, or if there is no second
    repeat to measure luck with.
    """
    for repeats in range(1, MAX_REPEATS + 1):
        if smallest_detectable(comparison.sd_with(repeats), seeds) <= difference:
            return repeats
    return None


def beyond_repeats(comparison: Comparison, difference: float, seeds: int = STAGE_1_SEEDS) -> bool:
    """Return whether even :data:`MAX_REPEATS` repeats would clearly not be enough.

    A pilot has too few seeds to measure how much they differ. Its best guess is over
    the limit about one time in four when the truth is not. So this asks for evidence:
    the seeds must differ by more than they would 95% of the time if
    :data:`MAX_REPEATS` were only just enough.
    """
    allowed = (difference / smallest_detectable(1.0, seeds)) ** 2
    luck = comparison.luck_variance
    if luck / MAX_REPEATS > allowed:
        return True
    just_enough = allowed - luck / MAX_REPEATS + luck / comparison.repeats
    freedom = len(comparison.gains) - 1
    return bool(freedom * _variance(list(comparison.by_seed.values())) / just_enough > chi2.ppf(0.95, freedom))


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

    ``"too_few"``: fewer than two complete seeds or two repeats, or no cold newborns.
    ``"too_small"``: the pilot already rules out an effect that matters.
    ``"too_noisy"``: the pilot shows no clear difference, and Stage 1 would usually
    miss the smallest effect that matters, however many repeats it is allowed.
    """
    if len(comparison.gains) < 2 or comparison.repeats < 2 or not meaningful > 0:
        return "too_few"
    if max(abs(comparison.ci_low), abs(comparison.ci_high)) < meaningful:
        return "too_small"
    clear = comparison.ci_low > 0 or comparison.ci_high < 0
    return "passes" if clear or not beyond_repeats(comparison, meaningful, stage_1_seeds) else "too_noisy"


def analyze(records: Iterable[dict[str, Any]], newborn_epsilon: float | None = None) -> dict[str, Any]:
    """Run the protocol's primary tests, then every secondary comparison unadjusted."""
    seeds = group_by_seed(records, newborn_epsilon)
    food = total_at("food_gathered", PRIMARY_AGE)
    reward = total_at("reward", PRIMARY_AGE)
    meaningful = meaningful_food(seeds)

    primary = [home_gain(seeds, food), home_advantage(seeds, food)]

    def _entry(test: Comparison) -> dict[str, Any]:
        return {**test.as_dict(), "missing_seeds": sorted(set(seeds) - set(test.gains))}

    def _gain(name: str, measure: Measure, start: str = "dose_1", baseline: str = "dose_0", **where: Any) -> Comparison:
        return compare(name, start_gains(seeds, measure, start, baseline, **where))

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
    cells = [test["name"], f"{test['mean']:+.3f}", interval, *extra, str(test["seeds"]), str(test["repeats"])]
    return "| " + " | ".join(cells) + " |"


def _missing_lines(tests: list[dict[str, Any]]) -> list[str]:
    """Name the seeds each comparison had to leave out."""
    left_out = [
        f"- {test['name']}: seeds {', '.join(map(str, test['missing_seeds']))}"
        for test in tests
        if test["missing_seeds"]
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
        "| Comparison | Difference | 95% interval | p (Holm) | Result | Seeds | Repeats |",
        "| --- | ---: | --- | ---: | --- | ---: | ---: |",
        *(_row(test, f"{test['pvalue_holm']:.4f}", test["verdict"]) for test in result["primary"]),
        *_missing_lines(result["primary"]),
        "",
        "Everything below is secondary, and its intervals are not corrected for the number of comparisons.",
    ]
    for title, tests in result["secondary"].items():
        measured = [test for test in tests if test["seeds"]]
        lines += ["", f"## {title}"]
        if measured:
            lines += ["", "| Comparison | Difference | 95% interval | Seeds | Repeats |"]
            lines += ["| --- | ---: | --- | ---: | ---: |", *map(_row, measured), *_missing_lines(measured)]
        if len(measured) < len(tests):
            lines += ["", f"No complete seed for: {', '.join(test['name'] for test in tests if not test['seeds'])}."]
    return "\n".join(lines)


def pilot_report(
    records: Iterable[dict[str, Any]], newborn_epsilon: float | None = None, stage_1_seeds: int = STAGE_1_SEEDS
) -> tuple[str, str]:
    """Return the pilot verdict and the lines that explain it."""
    seeds = group_by_seed(records, newborn_epsilon)
    meaningful = meaningful_food(seeds)
    food = total_at("food_gathered", PRIMARY_AGE)
    gain, reward = home_gain(seeds, food), home_gain(seeds, total_at("reward", PRIMARY_AGE))
    verdict = pilot_verdict(gain, meaningful, stage_1_seeds)
    if verdict == "too_few":
        return verdict, (
            "Not enough to check. It needs at least two seeds, each with two repeats of cold, dose_0 and "
            "dose_1, at home in both worlds."
        )
    lines = [
        f"Full dose vs none at home, by age {PRIMARY_AGE}, over {len(gain.gains)} seeds with {gain.repeats} repeats:",
        f"  food   {gain.mean:+.3f} (95% interval {gain.ci_low:+.3f} to {gain.ci_high:+.3f})",
        f"  reward {reward.mean:+.3f} (95% interval {reward.ci_low:+.3f} to {reward.ci_high:+.3f})",
        f"An effect matters from {meaningful:.3f} food.",
        f"Repeats Stage 1 would need to usually find one with {stage_1_seeds} seeds:",
    ]
    for name, test in (("first", gain), ("second", home_advantage(seeds, food))):
        if len(test.gains) >= 2 and test.repeats >= 2:
            needed = repeats_needed(test, meaningful, stage_1_seeds)
            lines.append(f"  {name} primary test: {f'about {needed}' if needed else f'more than {MAX_REPEATS}'}")
    if verdict == "passes":
        lines.append("Passes.")
    elif verdict == "too_small":
        lines.append("Fails: the pilot already rules out an effect that matters.")
    else:
        more = seeds_needed(gain.sd_with(MAX_REPEATS), meaningful)
        lines.append(
            f"Fails: no clear difference, and even {MAX_REPEATS} repeats would usually miss one that matters. "
            f"With {MAX_REPEATS} repeats it would need about {more or 'more than 100,000'} seeds."
        )
    return verdict, "\n".join(lines)
