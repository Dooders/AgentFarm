"""Test whether inheriting helps a whole colony, or only the child (Stage 2 of the dose ladder).

Reads the records written by :func:`farm.runners.inheritance_ladder_colonies.score_colony`.
The unit is the seed: each seed gives one number per test, averaged over both worlds, and
the tests are paired t-tests on those numbers. A seed that is missing something a test
needs in either world is left out of that test and listed.

:func:`check_trial` judges the trial before the main run. It never compares the birth
rules. :func:`analyze_colonies` runs the protocol's tests on the main run.

Protocol: ``docs/research/experiments/intrinsic_evolution/inheritance_dose_ladder.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from statistics import fmean, median
from typing import Any

from scipy.stats import norm
from scipy.stats import t as student_t

from farm.runners.inheritance_ladder import BIRTH_RULES, LADDER_WORLDS
from farm.runners.inheritance_ladder_analysis import (
    ALPHA,
    LONG_AGE,
    MEANINGFUL_SHARE,
    PRIMARY_AGE,
    Comparison,
    adjust_primary,
    compare,
)

# Population and food are scored over this many steps at the end of a run.
SCORED_STEPS = 1000

# The trial's pass marks.
COIN_FLIP_RANGE = (0.45, 0.55)
# What one agent eats in half of the scored steps. A smaller change could not feed one more.
FOOD_LEFT_LIMIT = 75.0
# All-cold colonies that gather more than this share of the food that grows have no room to do better.
NO_ROOM_SHARE = 0.90
# The most that seeds are expected to differ in how much one birth rule adds to the population.
# It is the worst case in the protocol's table, where 40 seeds usually find 2.3 agents.
WORST_POPULATION_SD = 4.6
SEED_CHOICES = (30, 40, 50, 60)

Newborn = dict[str, Any]
Colony = dict[str, Any]
# One seed's colonies by (birth rule, world).
SeedColonies = dict[tuple[str, str], Colony]
# Gives one number for one world of one seed, or None if something it needs is missing.
Measure = Callable[[SeedColonies, str], float | None]
Keep = Callable[[Newborn], bool]

# What the two primary tests mean together, by (child, colony).
CONCLUSIONS = {
    ("up", "up"): "Inheriting learning pays at both scales.",
    ("up", "flat"): "Inheritors win food from others. The colony gains nothing.",
    ("up", "down"): "What is good for each child harms the colony.",
    ("unclear", "up"): (
        "The colony gains, but the child's gain is unclear. The gain may need several generations to build up. "
        "Check it against unbroken inheritance."
    ),
    ("up", "unclear"): "Inheriting helps the child. Make no claim about the colony.",
    ("unclear", "unclear"): "No claim. Check whether the gain follows the parent's training.",
}


def food_supply(world: str) -> float:
    """Return how much food can grow in a world in one step."""
    nodes = LADDER_WORLDS[world]
    return nodes["initial_resources"] * nodes["resource_regen_rate"] * nodes["resource_regen_amount"]


def group_colonies(records: Iterable[Colony]) -> dict[int, SeedColonies]:
    """Index colonies by seed, birth rule and world.

    Raises ``ValueError`` if a colony appears twice, or if colonies differ in anything
    else, such as their length or population cap.
    """
    seeds: dict[int, SeedColonies] = {}
    settings = None
    for record in sorted(records, key=lambda record: record["seed"]):
        theirs = {
            name: record.get(name)
            for name in ("num_steps", "founders", "max_population", "newborn_epsilon", "environment", "control_arm")
        }
        settings = settings or theirs
        differing = [name for name in theirs if theirs[name] != settings[name]]
        if differing:
            raise ValueError(f"These colonies grew with different settings: {', '.join(differing)}.")
        colonies = seeds.setdefault(int(record["seed"]), {})
        key = (record["births"], record["world"])
        if key in colonies:
            raise ValueError(f"Two records for the {describe_colony(record)} colony.")
        colonies[key] = record
    if settings and settings["num_steps"] < SCORED_STEPS:
        raise ValueError(f"These colonies ran for {settings['num_steps']} steps. Scoring needs {SCORED_STEPS}.")
    return seeds


def describe_colony(colony: Colony) -> str:
    return f"{colony['births']} {colony['world']} seed {colony['seed']}"


def missing_colonies(seeds: dict[int, SeedColonies]) -> list[str]:
    """Name every colony that a complete run of these seeds would have."""
    return [
        f"{births} {world} seed {seed}"
        for seed, colonies in seeds.items()
        for births in BIRTH_RULES
        for world in LADDER_WORLDS
        if (births, world) not in colonies
    ]


# ── Measures ──────────────────────────────────────────────────────────────────


def _reached(newborn: Newborn, age: int) -> bool:
    """Return whether a newborn was born early enough to be followed to ``age``."""
    return newborn["food"][str(age)] is not None


def newborn_mean(
    births: str, keep: Keep = lambda newborn: True, total: str = "food", age: int = PRIMARY_AGE
) -> Measure:
    """Average a newborn's running total at ``age`` over the newborns of one colony.

    Counts every newborn that could reach that age, whether or not it lived that long.
    """

    def _measure(colonies: SeedColonies, world: str) -> float | None:
        colony = colonies.get((births, world))
        rows = [row for row in colony["newborns"] if _reached(row, age) and keep(row)] if colony else []
        return fmean(row[total][str(age)] for row in rows) if rows else None

    return _measure


def population(births: str) -> Measure:
    """Average a colony's population over the scored steps. A colony that died out has none."""

    def _measure(colonies: SeedColonies, world: str) -> float | None:
        colony = colonies.get((births, world))
        return fmean(colony["population"][-SCORED_STEPS:]) if colony else None

    return _measure


def difference(first: Measure, second: Measure) -> Measure:
    def _measure(colonies: SeedColonies, world: str) -> float | None:
        a, b = first(colonies, world), second(colonies, world)
        return None if a is None or b is None else a - b

    return _measure


def own_gain(keep: Keep = lambda newborn: True, total: str = "food", age: int = PRIMARY_AGE) -> Measure:
    """Newborns that inherited minus cold ones, inside mixed colonies."""
    return difference(
        newborn_mean("mixed", lambda newborn: newborn["start"] == "full" and keep(newborn), total, age),
        newborn_mean("mixed", lambda newborn: newborn["start"] == "cold" and keep(newborn), total, age),
    )


def _own_gain_where(condition: Callable[[Colony], Keep]) -> Measure:
    """The own gain of newborns that meet a condition minus that of the rest.

    Cold newborns are split in the same way, so anything about the parent that matters
    without inheriting is taken out.
    """

    def _measure(colonies: SeedColonies, world: str) -> float | None:
        colony = colonies.get(("mixed", world))
        if colony is None:
            return None
        meets = condition(colony)
        return difference(own_gain(meets), own_gain(lambda newborn: not meets(newborn)))(colonies, world)

    return _measure


def _parent_more_trained(colony: Colony) -> Keep:
    """Pick newborns whose parent had trained more than the colony's middle parent."""
    updates = [row["parent_training_updates"] or 0 for row in colony["newborns"] if _reached(row, PRIMARY_AGE)]
    middle = median(updates) if updates else 0
    return lambda newborn: (newborn["parent_training_updates"] or 0) > middle


def _parent_inherited(_colony: Colony) -> Keep:
    return lambda newborn: newborn["parent_inherited_in_a_row"] > 0


def _in_a_row(low: int, high: float) -> Keep:
    return lambda newborn: newborn["start"] == "cold" or low <= newborn["inherited_in_a_row"] <= high


# ── Comparisons ───────────────────────────────────────────────────────────────


def compare_colonies(name: str, seeds: dict[int, SeedColonies], measure: Measure, worlds: Sequence[str]) -> Comparison:
    """Test one difference, using each seed's average over ``worlds``."""
    gains = {}
    for seed, colonies in seeds.items():
        values = [measure(colonies, world) for world in worlds]
        known = [value for value in values if value is not None]
        if len(known) == len(worlds):
            gains[seed] = {0: fmean(known)}
    return compare(name, gains)


def _average(seeds: dict[int, SeedColonies], measure: Measure, worlds: Sequence[str]) -> float:
    """Average a measure over seeds and worlds. NaN if no colony has it."""
    values = [measure(colonies, world) for colonies in seeds.values() for world in worlds]
    known = [value for value in values if value is not None]
    return fmean(known) if known else math.nan


def outcome(comparison: Comparison, pvalue: float, meaningful: float) -> str:
    """Say which way a test went: ``"up"``, ``"down"``, ``"flat"``, ``"unclear"`` or ``"untested"``.

    ``"flat"`` means the whole 95% interval is too close to zero to matter, even if it
    does not include zero.
    """
    if not math.isfinite(pvalue):
        return "untested"
    if max(abs(comparison.ci_low), abs(comparison.ci_high)) < meaningful:
        return "flat"
    if pvalue < ALPHA:
        return "up" if comparison.mean > 0 else "down"
    return "unclear"


_IN_WORDS = {
    "up": "higher",
    "down": "lower",
    "flat": "no effect that matters",
    "unclear": "unclear",
    "untested": "not enough seeds",
}


def _entry(comparison: Comparison, seeds: dict[int, SeedColonies], worlds: Sequence[str]) -> dict[str, Any]:
    return {
        "name": comparison.name,
        "worlds": list(worlds),
        "seeds": len(comparison.gains),
        "mean": comparison.mean,
        "ci_low": comparison.ci_low,
        "ci_high": comparison.ci_high,
        "pvalue": comparison.pvalue,
        "by_seed": {str(seed): value for seed, value in comparison.by_seed.items()},
        "missing_seeds": sorted(set(seeds) - set(comparison.gains)),
    }


def _scopes() -> list[list[str]]:
    """Both worlds together, then each alone."""
    return [list(LADDER_WORLDS), *([world] for world in LADDER_WORLDS)]


def cold_gathering_share(seeds: dict[int, SeedColonies], world: str) -> float:
    """Return how much of the food that can grow all-cold colonies gather, over the scored steps."""

    def _gathered(colonies: SeedColonies, world: str) -> float | None:
        colony = colonies.get(("cold", world))
        # Dead colonies gather nothing after they die, which would hide the
        # share of food that the colonies still alive actually ate.
        if colony is None or colony["population"][-1] == 0:
            return None
        return fmean(colony["food_gathered"][-SCORED_STEPS:])

    return _average(seeds, _gathered, [world]) / food_supply(world)


def worlds_without_room(trial: dict[int, SeedColonies]) -> list[str]:
    """Name the worlds where the trial's all-cold colonies already ate nearly all the food."""
    return [world for world in LADDER_WORLDS if cold_gathering_share(trial, world) > NO_ROOM_SHARE]


def analyze_colonies(records: Iterable[Colony], trial: Iterable[Colony] | None = None) -> dict[str, Any]:
    """Run the protocol's two primary tests, then every secondary comparison unadjusted.

    ``trial`` holds the trial's records. They say which worlds had room for a colony to
    gain, and are used for nothing else.
    """
    seeds = group_colonies(records)
    no_room = None if trial is None else worlds_without_room(group_colonies(trial))
    planned = {
        "Inheriting helps the child: food by age 50, inherited vs cold, in mixed colonies": (
            own_gain(),
            newborn_mean("cold"),
        ),
        "Inheriting helps the colony: population, all full vs all cold": (
            difference(population("full"), population("cold")),
            population("cold"),
        ),
    }

    primary = []
    for worlds in _scopes():
        tests = [compare_colonies(name, seeds, measure, worlds) for name, (measure, _) in planned.items()]
        # The correction covers the two planned tests. Each world alone is only reported.
        both = len(worlds) == len(LADDER_WORLDS)
        pvalues = adjust_primary(tests) if both else [test.pvalue for test in tests]
        for test, pvalue, (_, baseline) in zip(tests, pvalues, planned.values(), strict=True):
            meaningful = MEANINGFUL_SHARE * _average(seeds, baseline, worlds)
            primary.append(
                {
                    **_entry(test, seeds, worlds),
                    "pvalue_holm": pvalue if both else None,
                    "meaningful": meaningful,
                    "outcome": outcome(test, pvalue, meaningful),
                }
            )
    child, colony = primary[0], primary[1]
    for entry in primary[1::2]:
        # A flat colony result says nothing where there was no food left to win.
        entry["no_room"] = bool(no_room) and set(entry["worlds"]) <= set(no_room or ())

    full_food, cold_food = newborn_mean("full"), newborn_mean("cold")
    secondary = {
        f"Food by age {PRIMARY_AGE}, in parts": {
            "Own gain: inherited vs cold, in mixed colonies": own_gain(),
            "Shared gain: newborns in all-full vs all-cold colonies": difference(full_food, cold_food),
            "Neighbor cost: cold newborns in mixed vs all-cold colonies": difference(
                newborn_mean("mixed", lambda newborn: newborn["start"] == "cold"), cold_food
            ),
        },
        f"Population over the last {SCORED_STEPS:,} steps": {
            "All full vs all copied": difference(population("full"), population("copied")),
        },
        "What the own gain grows with": {
            "More trained parents vs less trained ones": _own_gain_where(_parent_more_trained),
            "Parents that inherited vs parents that did not": _own_gain_where(_parent_inherited),
        },
        f"Offspring by age {LONG_AGE}, in mixed colonies": {
            "Inherited vs cold": own_gain(total="offspring", age=LONG_AGE),
        },
        f"Food by age {PRIMARY_AGE}, after the same number of births in a row that inherited": {
            f"{title}, {label}": measure
            for low, high, label in ((1, 1, "1 in a row"), (2, 2, "2 in a row"), (3, math.inf, "3 or more"))
            for title, measure in (
                ("Own gain", own_gain(_in_a_row(low, high))),
                ("Shared gain", difference(newborn_mean("full", _in_a_row(low, high)), cold_food)),
            )
        },
    }
    return {
        "seeds": sorted(seeds),
        "missing": missing_colonies(seeds),
        "died_out": [
            f"{describe_colony(colony)}, by step {colony['population'].index(0) + 1:,}"
            for colonies in seeds.values()
            for colony in colonies.values()
            if colony["population"][-1] == 0
        ],
        "at_the_cap": _at_the_cap(seeds),
        "no_room": no_room,
        "primary": primary,
        "conclusion": _conclusion(child, colony, no_room),
        "secondary": {
            title: [
                _entry(compare_colonies(name, seeds, measure, worlds), seeds, worlds)
                for name, measure in measures.items()
                for worlds in _scopes()
            ]
            for title, measures in secondary.items()
        },
    }


def _conclusion(child: dict[str, Any], colony: dict[str, Any], no_room: list[str] | None) -> str:
    """Say what the two primary tests mean together."""
    pair = (child["outcome"], colony["outcome"])
    if "untested" in pair:
        return "Not enough seeds to say."
    if pair[1] == "flat" and colony["no_room"]:
        return "The colonies had no room to show a gain, so this says nothing about whether inheriting helps them."
    text = CONCLUSIONS.get(pair, "The protocol did not plan for this pair of results, so it has no ready conclusion.")
    if pair[1] == "flat" and no_room:
        text += f" There was no room to show a gain in {' or '.join(no_room)}, so read each world's own result first."
    if pair[1] == "flat" and no_room is None:
        text += " Whether the colonies had room to show a gain was not checked, because the trial was not given."
    return text


def _at_the_cap(seeds: dict[int, SeedColonies]) -> list[str]:
    """Name the colonies whose population was ever limited by the cap and not by food."""
    return [
        describe_colony(colony)
        for colonies in seeds.values()
        for colony in colonies.values()
        if colony.get("reached_cap") or max(colony["population"]) >= colony["max_population"]
    ]


def _listed(items: Sequence[Any]) -> str:
    return ", ".join(map(str, items)) or "none"


def _worlds(entry: dict[str, Any]) -> str:
    return "both" if len(entry["worlds"]) == len(LADDER_WORLDS) else entry["worlds"][0]


def _interval(entry: dict[str, Any]) -> list[str]:
    if not entry["seeds"]:
        return ["", ""]
    return [f"{entry['mean']:+.3f}", f"{entry['ci_low']:+.3f} to {entry['ci_high']:+.3f}"]


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    return [f"| {' | '.join(cells)} |" for cells in (header, ["---"] * len(header), *rows)]


def format_colonies_report(result: dict[str, Any]) -> str:
    """Render :func:`analyze_colonies` as Markdown."""

    def _primary_row(entry: dict[str, Any]) -> list[str]:
        words = _IN_WORDS[entry["outcome"]]
        if entry["outcome"] == "flat" and entry.get("no_room"):
            words = "no room to show a gain"
        pvalue = "" if entry["pvalue_holm"] is None else f"{entry['pvalue_holm']:.4f}"
        meaningful = f"{entry['meaningful']:.3f}"
        return [entry["name"], _worlds(entry), *_interval(entry), meaningful, pvalue, words, str(entry["seeds"])]

    lines = [
        f"**{result['conclusion']}**",
        "",
        f"{len(result['seeds'])} seeds: {_listed(result['seeds'])}.",
        f"Colonies that are missing: {_listed(result['missing'])}.",
        f"Colonies that died out, counted as zero agents from then on: {_listed(result['died_out'])}.",
        f"Colonies that reached the population cap: {_listed(result['at_the_cap'])}.",
        "",
        "## Primary tests",
        "",
        *_table(
            ("Test", "Worlds", "Difference", "95% interval", "Matters from", "p (Holm)", "Result", "Seeds"),
            map(_primary_row, result["primary"]),
        ),
        "",
        (
            f"A difference matters from {MEANINGFUL_SHARE:.0%} of the all-cold value. The two tests over both worlds "
            "decide the conclusion. Each world alone is not corrected."
        ),
    ]
    left_out = [entry for entry in result["primary"][:2] if entry["missing_seeds"]]
    if left_out:
        lines += ["", "Left out because a colony or a kind of newborn is missing in one world:", ""]
        lines += [f"- {entry['name']}: seeds {_listed(entry['missing_seeds'])}" for entry in left_out]
    lines += ["", "Everything below is secondary, and is not corrected for the number of comparisons."]
    for title, entries in result["secondary"].items():
        rows = [[entry["name"], _worlds(entry), *_interval(entry), str(entry["seeds"])] for entry in entries]
        lines += ["", f"## {title}", ""]
        lines += _table(("Comparison", "Worlds", "Difference", "95% interval", "Seeds"), rows)
    return "\n".join(lines)


# ── The trial ─────────────────────────────────────────────────────────────────


def chance_of_ruling_out(sd: float, meaningful: float, seeds: int) -> float:
    """Return about how often ``seeds`` seeds would show "no effect that matters" if there is none.

    ``sd`` is how much the difference varies between seeds. It is taken as known, so this
    is slightly generous.
    """
    error = sd / math.sqrt(seeds)
    slack = meaningful / error - float(student_t.ppf(1 - ALPHA / 2, seeds - 1))
    return max(0.0, 2 * float(norm.cdf(slack)) - 1)


def _food_left_change(colonies: Iterable[Colony]) -> float | None:
    """Return how much the average food left changed between the halves of the scored steps.

    Colonies that died out are not counted, because their food stops being simulated.
    """
    half = SCORED_STEPS // 2
    changes = [
        fmean(colony["food_left"][-half:]) - fmean(colony["food_left"][-SCORED_STEPS:-half])
        for colony in colonies
        if None not in colony["food_left"][-SCORED_STEPS:]
    ]
    return fmean(changes) if changes else None


def _counted(colony: Colony) -> list[Newborn]:
    """Return the newborns that count in the first primary test."""
    return [row for row in colony["newborns"] if _reached(row, PRIMARY_AGE)]


def check_trial(records: Iterable[Colony]) -> tuple[bool, str]:
    """Judge the trial by the protocol's four checks.

    Returns whether every check passes, and a Markdown report that also gives what the
    main run's size and time limit depend on. The birth rules are not compared.
    """
    seeds = group_colonies(records)
    colonies = [colony for by_rule in seeds.values() for colony in by_rule.values()]
    if not colonies:
        return False, "No colonies to check."
    mixed = [colony for colony in colonies if colony["births"] == "mixed"]

    starts = [row["start"] for colony in mixed for row in colony["newborns"]]
    share = starts.count("full") / len(starts) if starts else math.nan
    peak = max(max(colony["population"]) for colony in colonies)
    changes = {
        f"{births} {world}": _food_left_change(c for c in colonies if (c["births"], c["world"]) == (births, world))
        for births in BIRTH_RULES
        for world in LADDER_WORLDS
    }
    known = {name: change for name, change in changes.items() if change is not None}
    drifting = [name for name in changes if name not in known or abs(known[name]) >= FOOD_LEFT_LIMIT]
    one_sided = [describe_colony(c) for c in mixed if {row["start"] for row in _counted(c)} != {"cold", "full"}]
    capped, missing = _at_the_cap(seeds), missing_colonies(seeds)
    largest = max(known, key=lambda name: abs(known[name]), default=None)

    checks = [
        ("Every colony is here", not missing, f"missing: {_listed(missing)}", "Run the missing colonies"),
        (
            "Coin flip",
            COIN_FLIP_RANGE[0] <= share <= COIN_FLIP_RANGE[1],
            f"{share:.1%} of {len(starts):,} births in mixed colonies inherited",
            "Treat it as a bug",
        ),
        (
            "Cap",
            not capped,
            f"largest population {peak} of {colonies[0]['max_population']}. Reached it: {_listed(capped)}",
            "Raise it for all four rules and repeat the trial",
        ),
        (
            "Food left in the world",
            not drifting,
            (f"largest change {known[largest]:+.1f}, in {largest}. " if largest else "")
            + f"Not steady: {_listed(drifting)}",
            "Repeat the trial at 6,000 steps",
        ),
        (
            "Births",
            bool(mixed) and not one_sided,
            f"mixed colonies without both kinds of newborn: {_listed(one_sided)}",
            "Revise the design before the main run",
        ),
    ]
    failed = [name for name, passed, _, _ in checks if not passed]
    lines = [
        f"**{f'Failed: {_listed(failed)}.' if failed else 'All checks pass.'}**",
        "",
        f"{len(colonies)} colonies, seeds {_listed(sorted(seeds))}, {colonies[0]['num_steps']:,} steps.",
        "",
        *_table(
            ("Check", "Result", "Found", "If it fails"),
            [[name, "pass" if passed else "FAIL", found, advice] for name, passed, found, advice in checks],
        ),
        "",
        "## How many seeds the main run needs",
        "",
    ]

    cold = _average(seeds, population("cold"), list(LADDER_WORLDS))
    alone = [f"{_average(seeds, population('cold'), [world]):.1f} in {world}" for world in LADDER_WORLDS]
    lines += [
        f"All-cold colonies held {cold:.1f} agents over the last {SCORED_STEPS:,} steps: {' and '.join(alone)}.",
        "If inheriting does nothing for the colony, the main run would show that about this often:",
        "",
        *_table(
            ("Seeds", "Chance"),
            [
                [str(count), f"{chance_of_ruling_out(WORST_POPULATION_SD, MEANINGFUL_SHARE * cold, count):.0%}"]
                for count in SEED_CHOICES
            ],
        ),
        "",
        f"This assumes the protocol's worst case, seeds that differ by {WORST_POPULATION_SD} agents.",
        "",
        "## Room to gain",
        "",
    ]
    no_room = worlds_without_room(seeds)
    lines += _table(
        ("World", "Food that all-cold colonies gather, of what can grow", "A flat result in the main run means"),
        [
            [
                world,
                f"{cold_gathering_share(seeds, world):.0%}",
                "no room to show a gain" if world in no_room else "the colony gains nothing",
            ]
            for world in LADDER_WORLDS
        ],
    )
    lines += ["", "## Births and parents", ""]
    lines += _table(
        ("Colony", "Births", f"Followed to age {PRIMARY_AGE}", "Different parents of those"),
        [
            [
                describe_colony(colony),
                str(len(colony["newborns"])),
                str(len(_counted(colony))),
                str(len({row["parent_id"] for row in _counted(colony)})),
            ]
            for colony in colonies
        ],
    )
    return not failed, "\n".join(lines)
