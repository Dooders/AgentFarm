"""Scoring whole colonies, the Stage 2 trial checks and its tests, on data with known answers."""

from __future__ import annotations

import json
import sqlite3
from itertools import product
from pathlib import Path

import pytest
from scipy.stats import ttest_1samp

from farm.runners import inheritance_ladder_colonies_analysis as analysis
from farm.runners.inheritance_ladder import BIRTH_RULES, LADDER_WORLDS, METADATA_FILENAME, ColonySettings
from farm.runners.inheritance_ladder_analysis import smallest_detectable
from farm.runners.inheritance_ladder_colonies import score_colony
from farm.runners.intrinsic_evolution_experiment import BIRTH_LOG_FILENAME

STEPS = 400


# ── Scoring ───────────────────────────────────────────────────────────────────


def _birth(child: str, parent: str, step: int, start: str = "cold", **overrides) -> dict:
    dose = {"cold": None, "full": 1.0, "copied": 0.0}[start]
    return {
        "step": step,
        "child_id": child,
        "parent_id": parent,
        "mode": "baldwinian" if start == "cold" else "dose",
        "dose": dose,
        "outcome": "cold" if start == "cold" else "applied",
        "parent_age": step,
        "parent_training_updates": step * 2,
        **overrides,
    }


def _colony(
    folder: Path,
    births: list[dict],
    gathers: list[tuple[str, int, float]] = (),
    *,
    population: list[int] | None = None,
    finished: bool = True,
) -> Path:
    """Write a finished colony. ``population`` has one number per simulated step."""
    folder.mkdir()
    ColonySettings("patchy", 7, num_steps=STEPS, births="mixed").write(folder)
    (folder / BIRTH_LOG_FILENAME).write_text("".join(json.dumps(row) + "\n" for row in births), encoding="utf-8")
    population = [5] * STEPS if population is None else population
    if finished:
        (folder / METADATA_FILENAME).write_text(json.dumps({"final_population": population[-1]}), encoding="utf-8")
    con = sqlite3.connect(str(folder / "simulation_sim_1.db"))
    con.execute("CREATE TABLE simulation_steps (step_number INT, total_agents INT, total_resources REAL)")
    con.execute("CREATE TABLE agents (agent_id TEXT, birth_time INT, death_time INT)")
    con.execute("CREATE TABLE agent_actions (agent_id TEXT, step_number INT, action_type TEXT, details TEXT)")
    # A run writes one more row after its last step.
    for step, agents in enumerate([*population, population[-1]]):
        con.execute("INSERT INTO simulation_steps VALUES (?, ?, ?)", (step, agents, 100.0 + step))
    for row in births:
        con.execute("INSERT INTO agents VALUES (?, ?, ?)", (row["child_id"], row["step"], None))
    for agent, step, amount in gathers:
        details = json.dumps({"amount_gathered": amount})
        con.execute("INSERT INTO agent_actions VALUES (?, ?, 'gather', ?)", (agent, step, details))
    con.execute("INSERT INTO agent_actions VALUES ('founder', 1, 'gather', ?)", (json.dumps({"reason": "no food"}),))
    con.execute("INSERT INTO agent_actions VALUES ('founder', 1, 'move', NULL)")
    con.commit()
    con.close()
    return folder


def test_a_newborns_food_counts_from_the_step_after_its_birth(tmp_path):
    gathers = [("a", 100, 50.0), ("a", 101, 1.0), ("a", 150, 2.0), ("a", 151, 4.0), ("late", 399, 8.0)]
    births = [_birth("a", "founder", 100), _birth("just_in_time", "founder", 349), _birth("late", "founder", 350)]
    record = score_colony(_colony(tmp_path / "colony", births, gathers))

    first, just_in_time, late = record["newborns"]
    assert first["food"] == {"10": 1.0, "25": 1.0, "50": 3.0, "100": 7.0, "300": None}
    # Step 399 is the last one, so a newborn needs to be born by step 349 to be followed to age 50.
    assert (just_in_time["food"]["50"], late["food"]["50"]) == (0.0, None)
    assert late["food"]["25"] == 0.0
    assert (record["births"], record["world"], record["seed"]) == ("mixed", "patchy", 7)
    assert [record["food_gathered"][step] for step in (99, 100, 101, 399)] == [0.0, 50.0, 1.0, 8.0]
    assert record["food_left"][:2] == [100.0, 101.0]
    assert record["reached_cap"] is False


def test_a_cap_blocked_birth_is_kept_after_the_population_falls(tmp_path):
    folder = _colony(tmp_path / "colony", [_birth("a", "founder", 5)], population=[5] * STEPS)
    con = sqlite3.connect(str(folder / "simulation_sim_1.db"))
    details = json.dumps({"current_population": 48, "max_population": 48})
    con.execute("INSERT INTO agent_actions VALUES ('founder', 20, 'reproduce', ?)", (details,))
    con.commit()
    con.close()

    record = score_colony(folder)
    assert max(record["population"]) < record["max_population"]
    assert record["reached_cap"] is True


def test_births_in_a_row_restart_after_a_cold_one(tmp_path):
    births = [
        _birth("a", "founder", 10, "full"),
        _birth("b", "a", 20, "full"),
        _birth("c", "b", 30, "cold"),
        _birth("d", "c", 40, "full"),
        _birth("e", "b", 350, "copied"),
    ]
    rows = {row["id"]: row for row in score_colony(_colony(tmp_path / "colony", births))["newborns"]}

    assert {child: row["inherited_in_a_row"] for child, row in rows.items()} == {"a": 1, "b": 2, "c": 0, "d": 1, "e": 3}
    assert rows["c"]["parent_inherited_in_a_row"] == 2
    assert rows["d"]["parent_inherited_in_a_row"] == 0
    assert [rows[child]["start"] for child in "abcde"] == ["full", "full", "cold", "full", "copied"]
    # b had c by age 10. e came too late to count by age 300, and a could not be followed that long.
    assert rows["b"]["offspring"] == {"10": 1.0, "25": 1.0, "50": 1.0, "100": 1.0, "300": 1.0}
    assert rows["a"]["parent_training_updates"] == 20


def test_a_colony_that_died_out_counts_as_empty_from_then_on(tmp_path):
    record = score_colony(_colony(tmp_path / "colony", [_birth("a", "founder", 5)], population=[3, 2, 1] * 20 + [0]))

    assert len(record["population"]) == len(record["food_left"]) == STEPS
    assert record["population"][58:62] == [2, 1, 0, 0]
    assert set(record["population"][60:]) == {0}
    assert record["food_left"][-1] is None
    # Its newborns still count, with the food they had.
    assert record["newborns"][0]["food"]["50"] == 0.0


def test_unusable_colonies_are_refused(tmp_path):
    with pytest.raises(ValueError, match="status: unfinished"):
        score_colony(_colony(tmp_path / "unfinished", [], finished=False))
    with pytest.raises(ValueError, match="holds 101 of 400 steps"):
        score_colony(_colony(tmp_path / "cut_short", [], population=[5] * 100))
    failed = _birth("a", "founder", 5, "full", outcome="incompatible_state")
    with pytest.raises(ValueError, match="a did not get its start: incompatible_state"):
        score_colony(_colony(tmp_path / "failed", [failed]))
    folder = _colony(tmp_path / "lost", [])
    (folder / BIRTH_LOG_FILENAME).write_text(json.dumps(_birth("ghost", "founder", 5)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not in the database, such as ghost"):
        score_colony(folder)
    (folder / "another.db").touch()
    with pytest.raises(ValueError, match="found 2"):
        score_colony(folder)


# ── Tests on scored colonies ──────────────────────────────────────────────────

RUN = 1200
FOUNDER = "founder"


def _newborn(start: str, food: float, *, parent_updates: int = 10, row: int | None = None, parent_row: int = 0) -> dict:
    row = (0 if start == "cold" else 1) if row is None else row
    return {
        "id": "child",
        "parent_id": FOUNDER,
        "start": start,
        "inherited_in_a_row": row,
        "parent_inherited_in_a_row": parent_row,
        "parent_training_updates": parent_updates,
        "food": {"50": food, "300": food * 6},
        "offspring": {"50": 0.0, "300": 1.0 if start == "full" else 0.0},
    }


def _scored(births: str, world: str, seed: int, newborns: list[dict], agents: float = 25, **overrides) -> dict:
    return {
        "births": births,
        "world": world,
        "seed": seed,
        "num_steps": RUN,
        "founders": 24,
        "max_population": 96,
        "newborn_epsilon": 0.2,
        "environment": "development",
        "control_arm": None,
        # The first steps do not count.
        "population": [90] * (RUN - 1000) + [agents] * 1000,
        "food_left": [500.0] * (RUN - 1000) + [100.0] * 1000,
        "food_gathered": [0.0] * (RUN - 1000) + [4.0] * 1000,
        "newborns": newborns,
        **overrides,
    }


def _run(
    own: list[float], colony: list[float], *, neighbor: float = 0.0, shared: float = 1.0, copied: float = 0.0
) -> list[dict]:
    """Every colony of each seed. ``own`` and ``colony`` are each seed's true gains."""
    records = []
    for seed, (gain, extra) in enumerate(zip(own, colony, strict=True), start=41):
        for world in LADDER_WORLDS:
            mixed = [_newborn("cold", 4.0 + neighbor), _newborn("full", 4.0 + neighbor + gain)]
            records += [
                _scored("cold", world, seed, [_newborn("cold", 4.0)], 25),
                _scored("mixed", world, seed, mixed, 26),
                _scored("full", world, seed, [_newborn("full", 4.0 + shared)], 25 + extra),
                _scored("copied", world, seed, [_newborn("copied", 4.0)], 25 + copied),
            ]
    return records


def _find(result: dict, name: str, worlds: str = "both") -> dict:
    wanted = list(LADDER_WORLDS) if worlds == "both" else [worlds]
    entries = [*result["primary"], *(entry for table in result["secondary"].values() for entry in table)]
    return next(entry for entry in entries if entry["name"].startswith(name) and entry["worlds"] == wanted)


def test_the_primary_tests_match_paired_t_tests_by_hand():
    own, colony = [2.0, 3.0, 2.5, 3.5], [4.0, 6.0, 5.0, 3.0]
    result = analysis.analyze_colonies(_run(own, colony))

    child, whole = result["primary"][:2]
    assert child["mean"] == pytest.approx(2.75)
    assert whole["mean"] == pytest.approx(4.5)
    assert child["pvalue"] == pytest.approx(ttest_1samp(own, 0).pvalue)
    # Holm doubles the smaller p-value and leaves the larger one at least as large.
    pvalues = sorted([ttest_1samp(own, 0).pvalue, ttest_1samp(colony, 0).pvalue])
    adjusted = [2 * pvalues[0], max(2 * pvalues[0], pvalues[1])]
    assert sorted([child["pvalue_holm"], whole["pvalue_holm"]]) == pytest.approx(adjusted)
    assert child["by_seed"] == pytest.approx({"41": 2.0, "42": 3.0, "43": 2.5, "44": 3.5})
    # 10% of the all-cold values, which are 4 food and 25 agents.
    assert (child["meaningful"], whole["meaningful"]) == (pytest.approx(0.4), pytest.approx(2.5))
    assert result["conclusion"] == "Inheriting learning pays at both scales."
    assert (result["missing"], result["died_out"], result["at_the_cap"]) == ([], [], [])


@pytest.mark.parametrize(
    ("own", "colony", "words"),
    [
        ([3.0, 3.1, 2.9], [0.1, -0.1, 0.0], "The colony gains nothing"),
        ([3.0, 3.1, 2.9], [-5.0, -5.2, -4.8], "harms the colony"),
        ([3.0, 3.1, 2.9], [9.0, -9.0, 1.0], "Make no claim about the colony"),
        ([3.0, -3.0, 0.5], [5.0, 5.2, 4.8], "several generations"),
        ([3.0, -3.0, 0.5], [9.0, -9.0, 1.0], "No claim"),
        ([-3.0, -3.1, -2.9], [5.0, 5.2, 4.8], "did not plan for this"),
        ([3.0], [5.0], "Not enough seeds"),
    ],
)
def test_each_pair_of_results_has_the_conclusion_the_protocol_gives_it(own, colony, words):
    assert words in analysis.analyze_colonies(_run(own, colony))["conclusion"]


def test_a_flat_colony_result_depends_on_whether_there_was_food_left_to_win():
    records = _run([3.0, 3.1, 2.9], [0.1, -0.1, 0.0])

    def _trial(*full_worlds: str) -> list[dict]:
        eaten = {world: [4.5 if world in full_worlds else 4.0] * RUN for world in LADDER_WORLDS}
        return [_scored("cold", world, 7, [], food_gathered=eaten[world]) for world in LADDER_WORLDS]

    # 4.5 of the 4.8 food that can grow is above 90%, and 4.0 is not.
    room = analysis.analyze_colonies(records, _trial())
    assert (room["no_room"], room["conclusion"]) == (
        [],
        "Inheritors win food from others. The colony gains nothing.",
    )

    some = analysis.analyze_colonies(records, _trial("spread"))
    assert "no room to show a gain in spread" in some["conclusion"]
    assert _find(some, "Inheriting helps the colony", "spread")["no_room"] is True
    assert _find(some, "Inheriting helps the colony", "patchy")["no_room"] is False
    assert analysis.format_colonies_report(some).count("| no room to show a gain |") == 1

    assert "says nothing" in analysis.analyze_colonies(records, _trial("patchy", "spread"))["conclusion"]
    assert "was not checked" in analysis.analyze_colonies(records)["conclusion"]


def test_the_gain_is_split_into_its_parts():
    result = analysis.analyze_colonies(_run([3.0, 3.2], [1.0, 1.2], neighbor=-1.0, shared=0.5, copied=0.75))

    assert _find(result, "Own gain: inherited")["mean"] == pytest.approx(3.1)
    assert _find(result, "Neighbor cost")["mean"] == pytest.approx(-1.0)
    assert _find(result, "Shared gain: newborns")["mean"] == pytest.approx(0.5)
    assert _find(result, "All full vs all copied")["mean"] == pytest.approx(0.35)
    assert _find(result, "Inherited vs cold", "spread")["mean"] == pytest.approx(1.0)


def test_what_the_own_gain_grows_with_is_taken_apart_from_the_parent_itself():
    """A better trained parent adds 5 food to any child here, and 2 more to one that inherits."""
    newborns = [
        _newborn("cold", 4.0),
        _newborn("full", 5.0),
        _newborn("cold", 9.0, parent_updates=90, parent_row=2),
        _newborn("full", 12.0, parent_updates=90, row=3, parent_row=2),
    ]
    records = []
    for seed, world in product((41, 42), LADDER_WORLDS):
        records += [
            _scored("mixed", world, seed, newborns),
            _scored("cold", world, seed, [_newborn("cold", 4.0)]),
            _scored("full", world, seed, [_newborn("full", 6.0), _newborn("full", 10.0, row=2)]),
        ]
    result = analysis.analyze_colonies(records)

    assert _find(result, "More trained parents")["mean"] == pytest.approx(2.0)
    assert _find(result, "Parents that inherited")["mean"] == pytest.approx(2.0)
    # The same number of births in a row: inheritors with 1 and 3, against every cold newborn.
    assert _find(result, "Own gain, 1 in a row")["mean"] == pytest.approx(5.0 - 6.5)
    assert _find(result, "Own gain, 3 or more")["mean"] == pytest.approx(12.0 - 6.5)
    assert _find(result, "Own gain, 2 in a row")["seeds"] == 0
    assert _find(result, "Shared gain, 1 in a row")["mean"] == pytest.approx(2.0)
    assert _find(result, "Shared gain, 2 in a row")["mean"] == pytest.approx(6.0)


def test_a_seed_missing_something_in_one_world_is_left_out_and_named():
    records = _run([3.0, 3.1, 2.9], [5.0, 5.2, 4.8])
    lost = next(r for r in records if (r["births"], r["world"], r["seed"]) == ("full", "patchy", 42))
    records.remove(lost)
    one_sided = next(r for r in records if (r["births"], r["world"], r["seed"]) == ("mixed", "spread", 43))
    one_sided["newborns"] = [row for row in one_sided["newborns"] if row["start"] == "cold"]
    result = analysis.analyze_colonies(records)

    assert result["missing"] == ["full patchy seed 42"]
    child, colony = result["primary"][:2]
    assert (child["missing_seeds"], colony["missing_seeds"]) == ([43], [42])
    assert _find(result, "Inheriting helps the child", "patchy")["missing_seeds"] == []
    report = analysis.format_colonies_report(result)
    assert "missing: full patchy seed 42." in report
    assert "in mixed colonies: seeds 43" in report


def test_newborns_born_too_late_are_not_counted():
    late = _newborn("full", 0.0)
    late["food"] = {"50": None, "300": None}
    records = _run([3.0, 3.1], [5.0, 5.2])
    for record in records:
        if record["births"] == "mixed":
            record["newborns"].append(late)

    assert analysis.analyze_colonies(records)["primary"][0]["mean"] == pytest.approx(3.05)


def test_colonies_that_died_out_or_hit_the_cap_are_named_and_kept():
    records = _run([3.0, 3.1], [5.0, 5.2])
    records[0]["population"] = [10] * 700 + [0] * (RUN - 700)
    records[1]["population"] = [96] + records[1]["population"][1:]
    result = analysis.analyze_colonies(records)

    assert result["died_out"] == ["cold patchy seed 41, by step 701"]
    assert result["at_the_cap"] == ["mixed patchy seed 41"]
    # 500 of the last 1,000 steps had 10 agents: 5 on average, against 30 in the all-full colony.
    assert _find(result, "Inheriting helps the colony", "patchy")["by_seed"]["41"] == pytest.approx(25.0)


def test_colonies_that_cannot_be_compared_are_refused():
    records = _run([3.0, 3.1], [5.0, 5.2])
    with pytest.raises(ValueError, match="different settings: max_population"):
        analysis.analyze_colonies([*records, _scored("cold", "patchy", 99, [], max_population=48)])
    with pytest.raises(ValueError, match="Two records for the cold patchy seed 41 colony"):
        analysis.analyze_colonies([*records, records[0]])
    with pytest.raises(ValueError, match="ran for 400 steps"):
        analysis.analyze_colonies([_scored("cold", "patchy", 41, [], num_steps=400)])


# ── The trial ─────────────────────────────────────────────────────────────────


def _trial_run() -> list[dict]:
    return [
        _scored(births, world, seed, [_newborn("cold", 4.0), _newborn("full", 6.0)] if births == "mixed" else [])
        for births, world, seed in product(BIRTH_RULES, LADDER_WORLDS, (7, 8))
    ]


def _pick(records: list[dict], births: str, world: str = "patchy", seed: int = 7) -> dict:
    return next(r for r in records if (r["births"], r["world"], r["seed"]) == (births, world, seed))


def test_a_good_trial_passes_and_reports_what_the_main_run_needs():
    passed, report = analysis.check_trial(_trial_run())

    assert passed
    assert report.startswith("**All checks pass.**")
    assert "50.0% of 8 births" in report
    assert "All-cold colonies held 25.0 agents" in report
    # The protocol's own figures for 25 agents: up to 65% with 30 seeds and 84% with 40.
    assert "| 30 | 65% |" in report
    assert "| 40 | 84% |" in report
    assert "| patchy | 83% | the colony gains nothing |" in report


def test_dead_cold_colonies_do_not_lower_the_gathering_share():
    records = _trial_run()
    for record in records:
        if record["births"] == "cold" and record["world"] == "patchy" and record["seed"] == 8:
            record["population"] = [0] * record["num_steps"]
            record["food_gathered"] = [0.0] * record["num_steps"]
    passed, report = analysis.check_trial(records)
    assert passed
    assert "| patchy | 83% | the colony gains nothing |" in report
    assert "| mixed patchy seed 7 | 2 | 2 | 1 |" in report


def test_the_assumed_spread_is_the_one_behind_the_protocols_table():
    assert smallest_detectable(analysis.WORST_POPULATION_SD, 40) == pytest.approx(2.3, abs=0.05)
    assert smallest_detectable(analysis.WORST_POPULATION_SD, 30) == pytest.approx(2.7, abs=0.05)


def test_each_trial_check_can_fail():
    def _failures(change) -> str:
        records = _trial_run()
        change(records)
        passed, report = analysis.check_trial(records)
        assert not passed
        return report.splitlines()[0]

    def _all_inherit(records):
        for record in records:
            if record["births"] == "mixed":
                record["newborns"] += [_newborn("full", 6.0)] * 3

    def _one_kind(records):
        # The pooled share stays at half, so only the check on each colony can see it.
        _pick(records, "mixed")["newborns"] = [_newborn("cold", 4.0)] * 2
        _pick(records, "mixed", "spread")["newborns"] = [_newborn("full", 6.0)] * 2

    def _reaches_the_cap(records):
        _pick(records, "full")["population"][50] = 96

    def _hits_the_cap_within_a_step(records):
        colony = _pick(records, "full")
        colony["population"][50] = 95
        colony["reached_cap"] = True

    def _food_piles_up(records):
        for seed in (7, 8):
            _pick(records, "copied", "spread", seed)["food_left"][-500:] = [175.0] * 500

    def _one_is_missing(records):
        del records[-1]

    assert _failures(_all_inherit) == "**Failed: Coin flip.**"
    assert _failures(_one_kind) == "**Failed: Births.**"
    assert _failures(_reaches_the_cap) == "**Failed: Cap.**"
    assert _failures(_hits_the_cap_within_a_step) == "**Failed: Cap.**"
    assert _failures(_food_piles_up) == "**Failed: Food left in the world.**"
    assert _failures(_one_is_missing) == "**Failed: Every colony is here.**"
    assert analysis.check_trial([]) == (False, "No colonies to check.")


def test_food_is_judged_by_the_average_of_the_colonies_that_lasted():
    records = _trial_run()
    # One colony drifts by 100 and its twin by 0, so the average is 50.
    _pick(records, "full")["food_left"][-500:] = [200.0] * 500
    assert analysis.check_trial(records)[0]
    # Without the twin, which died out, only the drifting one is left.
    _pick(records, "full", seed=8)["food_left"][-10:] = [None] * 10
    passed, report = analysis.check_trial(records)
    assert not passed
    assert "largest change +100.0, in full patchy" in report
