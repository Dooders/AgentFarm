"""Command-line plumbing for scripts/run_inheritance_ladder.py."""

from __future__ import annotations

import gc
import json
import sqlite3
import weakref
from itertools import product
from pathlib import Path

import pytest

from farm.runners.inheritance_ladder import (
    COLONY_FILENAME,
    METADATA_FILENAME,
    NEWBORN_STARTS,
    ColonySettings,
    append_record,
    read_records,
)
from scripts import run_inheritance_ladder as script


def _colony(
    root: Path, world: str = "patchy", seed: int = 1, *, survivors: int | None = 30, control_arm: str | None = None
) -> Path:
    """Write a colony's files. ``survivors=None`` leaves it unfinished."""
    target = script.colony_dir(root, world, seed)
    target.mkdir(parents=True)
    ColonySettings(world=world, seed=seed, control_arm=control_arm).write(target)
    if survivors is not None:
        (target / METADATA_FILENAME).write_text(json.dumps({"final_population": survivors}), encoding="utf-8")
    return target


def _newborn_args(tmp_path: Path, *extra: str) -> list[str]:
    return ["newborns", "--colonies", str(tmp_path / "colonies"), "--output-dir", str(tmp_path / "out"), *extra]


def test_full_plan_matches_the_protocol(tmp_path):
    seeds = [str(seed) for seed in range(30)]
    args = script.build_parser().parse_args(_newborn_args(tmp_path, "--seeds", *seeds))

    plan = script.plan_newborns(args)

    # 30 seeds x 2 parent worlds x 2 birth worlds x 2 parents x 8 starts.
    assert len(plan) == 1920
    assert sum(item["steps"] == 300 for item in plan) == 480
    assert {item["start"] for item in plan if item["steps"] == 300} == {"dose_0", "dose_1"}
    assert {item["steps"] for item in plan} == {100, 300}


def test_pilot_check_defaults_to_the_stage_1_seed_count():
    args = script.build_parser().parse_args(["pilot-check", "--newborns", "unused"])

    assert args.stage_1_seeds == 30


def test_repeats_multiply_the_plan_and_finish_one_at_a_time(tmp_path):
    base = ["--seeds", "1", "2", "--starts", "cold", "dose_1", "--donors", "most_trained", "--repeats", "3"]
    plan = script.plan_newborns(script.build_parser().parse_args(_newborn_args(tmp_path, *base)))

    assert len(plan) == 2 * 3 * 4 * 2
    assert [(item["host_seed"], item["repeat"]) for item in plan[::8]] == [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
    with pytest.raises(SystemExit):
        script.build_parser().parse_args(_newborn_args(tmp_path, "--seeds", "1", "--repeats", "0"))


def test_pilot_plan_matches_the_protocol(tmp_path):
    options = "--starts cold dose_0 dose_1 --donors most_trained --steps 50 --long-starts --repeats 10"
    args = _newborn_args(tmp_path, "--seeds", *"123456", *options.split())
    plan = script.plan_newborns(script.build_parser().parse_args(args))

    assert len(plan) == 720
    assert {item["steps"] for item in plan} == {50}


def test_dry_runs_start_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(script, "run_donor_colony", pytest.fail)
    monkeypatch.setattr(script, "run_newborn", pytest.fail)

    assert script.main(["colonies", "--output-dir", str(tmp_path), "--seeds", "1", "2", "--dry-run"]) == 0
    assert capsys.readouterr().out.count("colony ") == 4
    assert script.main(_newborn_args(tmp_path, "--seeds", "1", "--dry-run")) == 0
    assert "64 newborn runs" in capsys.readouterr().out


def test_finished_newborns_are_skipped_on_a_second_run(tmp_path, monkeypatch):
    _colony(tmp_path / "colonies")
    calls = []

    def _fake_run(host, donor, role, start, *, steps, newborn_epsilon, repeat):
        calls.append(f"{start}/{repeat}")
        return {
            "host_world": "patchy",
            "host_seed": 1,
            "donor_world": "patchy",
            "donor_seed": 1,
            "donor_role": role,
            "start": start,
            "repeat": repeat,
            "steps": steps,
            "newborn_epsilon": newborn_epsilon,
        }

    monkeypatch.setattr(script, "run_newborn", _fake_run)
    base = ["--seeds", "1", "--worlds", "patchy", "--donors", "most_trained"]

    script.main(_newborn_args(tmp_path, *base, "--starts", "cold"))
    script.main(_newborn_args(tmp_path, *base, "--starts", "cold", "dose_1"))
    assert calls == ["cold/0", "dose_1/0"]
    assert len(read_records(tmp_path / "out" / "seed_1.jsonl")) == 2

    # Another exploration rate is a different run, not a repeat.
    script.main(_newborn_args(tmp_path, *base, "--starts", "cold", "--newborn-epsilon", "1.0"))
    assert calls == ["cold/0", "dose_1/0", "cold/0"]

    # Asking for more repeats later adds only the new ones.
    calls.clear()
    script.main(_newborn_args(tmp_path, *base, "--starts", "cold", "--repeats", "3"))
    assert calls == ["cold/1", "cold/2"]


class _World:
    """Points at itself, as a simulated world and its agents do."""

    def __init__(self) -> None:
        self.itself = self


@pytest.fixture
def worlds_in_memory():
    """Build a world per call, and list how many earlier ones were still in memory."""
    built: list[weakref.ref] = []
    left_over: list[int] = []

    def _build() -> None:
        left_over.append(sum(world() is not None for world in built))
        built.append(weakref.ref(_World()))

    gc.collect()
    gc.disable()
    try:
        yield _build, left_over
    finally:
        gc.enable()


def test_each_newborn_world_is_freed_before_the_next(tmp_path, monkeypatch, worlds_in_memory):
    _colony(tmp_path / "colonies")
    build_world, left_over = worlds_in_memory

    def _fake_run(host, donor, role, start, *, steps, newborn_epsilon, repeat):
        build_world()
        return {"start": start, "repeat": repeat}

    monkeypatch.setattr(script, "run_newborn", _fake_run)
    monkeypatch.setattr(script, "record_key", lambda record: (record["start"], record["repeat"]))
    base = ["--seeds", "1", "--worlds", "patchy", "--donors", "most_trained", "--starts", "cold"]

    assert script.main(_newborn_args(tmp_path, *base, "--repeats", "3")) == 0
    assert left_over == [0, 0, 0]


def test_each_colony_is_freed_before_the_next(tmp_path, monkeypatch, worlds_in_memory):
    build_world, left_over = worlds_in_memory

    class _Result:
        final_population = 5
        num_steps_completed = 10

    monkeypatch.setattr(script, "run_donor_colony", lambda settings, path, **_: build_world() or _Result())

    assert script.main(["colonies", "--output-dir", str(tmp_path), "--worlds", "patchy", "--seeds", "1", "2"]) == 0
    assert left_over == [0, 0]


def test_newborns_skip_colonies_that_cannot_be_used(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(script, "run_newborn", pytest.fail)
    _colony(tmp_path / "colonies", survivors=0)
    base = ["--worlds", "patchy", "--starts", "cold"]

    # Dying out is a result, so the command still succeeds.
    assert script.main(_newborn_args(tmp_path, *base, "--seeds", "1")) == 0
    assert "died_out" in capsys.readouterr().err
    assert script.main(_newborn_args(tmp_path, *base, "--seeds", "1", "2")) == 1
    assert "missing" in capsys.readouterr().err


def test_newborns_skip_control_colonies(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(script, "run_newborn", pytest.fail)
    _colony(tmp_path / "colonies", control_arm="no_learning")

    assert script.main(_newborn_args(tmp_path, "--worlds", "patchy", "--starts", "cold", "--seeds", "1")) == 1
    assert "control" in capsys.readouterr().err


def test_unfinished_colony_is_kept_unless_asked_to_restart(tmp_path, monkeypatch, capsys):
    target = _colony(tmp_path, survivors=None)
    (target / "partial.db").write_text("x", encoding="utf-8")
    started = []

    class _Result:
        final_population = 5
        num_steps_completed = 10

    monkeypatch.setattr(script, "run_donor_colony", lambda settings, path, **_: started.append(path) or _Result())
    base = ["colonies", "--output-dir", str(tmp_path), "--worlds", "patchy", "--seeds", "1", "2"]

    # The unfinished colony is left alone, and the other seed still runs.
    assert script.main(base) == 1
    assert "--restart-unfinished" in capsys.readouterr().err
    assert (target / "partial.db").exists()
    assert started == [script.colony_dir(tmp_path, "patchy", 2)]

    started.clear()
    assert script.main([*base, "--restart-unfinished"]) == 0
    assert started[0] == target
    assert not (target / "partial.db").exists()


@pytest.mark.parametrize(("survivors", "control_arm"), [(0, None), (30, None), (30, "random")])
def test_finished_colony_is_left_alone(tmp_path, monkeypatch, capsys, survivors, control_arm):
    _colony(tmp_path, survivors=survivors, control_arm=control_arm)
    monkeypatch.setattr(script, "run_donor_colony", pytest.fail)

    assert script.main(["colonies", "--output-dir", str(tmp_path), "--worlds", "patchy", "--seeds", "1"]) == 0
    assert "done already" in capsys.readouterr().out


def _write_db(colony: Path, foods: list[int], children: list[int]) -> None:
    """Write newborns born at step 1 with the given food and number of children."""
    con = sqlite3.connect(str(colony / "simulation_sim_1.db"))
    con.execute("CREATE TABLE agents (agent_id TEXT, birth_time INT, genome_id TEXT)")
    con.execute("CREATE TABLE agent_states (step_number INT)")
    con.execute("CREATE TABLE agent_actions (agent_id TEXT, step_number INT, action_type TEXT, details TEXT)")
    con.execute("INSERT INTO agent_states VALUES (301)")
    for index, (food, brood) in enumerate(zip(foods, children, strict=True)):
        con.execute("INSERT INTO agents VALUES (?, 1, 'founder:1')", (f"n{index}",))
        con.execute(
            "INSERT INTO agent_actions VALUES (?, 5, 'gather', ?)", (f"n{index}", json.dumps({"amount_gathered": food}))
        )
        for child in range(brood):
            con.execute("INSERT INTO agents VALUES (?, 100, ?)", (f"n{index}c{child}", f"n{index}:{child}"))
    con.commit()
    con.close()


@pytest.mark.parametrize(
    ("children", "code", "verdict"), [([0, 1, 2, 3], 0, "passes"), ([3, 2, 1, 0], 1, "fails")]
)
def test_food_check_reports_whether_food_predicts_offspring(tmp_path, capsys, children, code, verdict):
    _write_db(_colony(tmp_path), [1, 2, 3, 4], children)

    assert script.main(["food-check", "--colonies", str(tmp_path)]) == code
    assert verdict in capsys.readouterr().out


def test_food_check_without_enough_newborns_fails(tmp_path, capsys):
    _write_db(_colony(tmp_path), [2], [0])

    assert script.main(["food-check", "--colonies", str(tmp_path)]) == 1
    assert "enough newborns" in capsys.readouterr().out


def test_every_start_is_offered():
    choices = script.build_parser().parse_args(["newborns", "--colonies", "c", "--output-dir", "o", "--seeds", "1"])

    assert choices.starts == list(NEWBORN_STARTS)
    assert COLONY_FILENAME.endswith(".json")


def _newborn_file(tmp_path: Path, gains: list[float]) -> Path:
    """Write a complete pilot in which a full dose adds each seed's gain, twice."""
    folder = tmp_path / "newborns"
    for seed, gain in enumerate(gains, start=1):
        for host in ("patchy", "spread"):
            for donor in ("patchy", "spread"):
                for start, repeat in product(("cold", "dose_0", "dose_1"), range(2)):
                    food = 10.0 + (gain if start == "dose_1" else 0.0)
                    append_record(
                        folder / f"seed_{seed}.jsonl",
                        {
                            "host_world": host,
                            "host_seed": seed,
                            "donor_world": donor,
                            "donor_seed": seed,
                            "donor_role": "most_trained",
                            "start": start,
                            "repeat": repeat,
                            "steps": 100,
                            "newborn_epsilon": 0.2,
                            "by_age": {"50": {"food_gathered": food, "reward": food / 10}},
                        },
                    )
    return folder


@pytest.mark.parametrize(
    ("gains", "code", "words"),
    [
        ([2.0, 3.0, 2.5, 3.5, 2.0, 3.0], 0, "Passes"),
        ([0.1, -0.1, 0.2, -0.2, 0.1, -0.1], 1, "already rules out"),
        ([6.0, -5.0, 4.0, -6.0, 5.0, -3.0], 1, "even 20 repeats would usually miss"),
    ],
)
def test_pilot_check_reports_whether_stage_1_is_worth_running(tmp_path, capsys, gains, code, words):
    folder = _newborn_file(tmp_path, gains)

    assert script.main(["pilot-check", "--newborns", str(folder)]) == code
    assert words in capsys.readouterr().out


def test_analyze_prints_the_tests_and_saves_them(tmp_path, capsys):
    folder = _newborn_file(tmp_path, [2.0, 3.0, 2.5, 3.5])
    saved = tmp_path / "results" / "stage_1.json"

    assert script.main(["analyze", "--newborns", str(folder), "--output", str(saved)]) == 0

    assert "Primary tests" in capsys.readouterr().out
    result = json.loads(saved.read_text(encoding="utf-8"), parse_constant=pytest.fail)
    assert result["primary"][0]["mean"] == pytest.approx(2.75)
    assert result["primary"][0]["by_seed"] == {"1": 2.0, "2": 3.0, "3": 2.5, "4": 3.5}


def test_analyze_without_records_fails(tmp_path, capsys):
    assert script.main(["analyze", "--newborns", str(tmp_path)]) == 1
    assert "No newborn records" in capsys.readouterr().err


def test_colonies_pass_on_their_birth_rule_and_whether_to_keep_a_checkpoint(tmp_path, monkeypatch):
    grown = []

    class _Result:
        final_population = 5
        num_steps_completed = 10

    def _fake_run(settings, path, *, keep_checkpoint):
        grown.append((settings.births, settings.num_steps, settings.max_population, keep_checkpoint))
        return _Result()

    monkeypatch.setattr(script, "run_donor_colony", _fake_run)
    base = ["colonies", "--output-dir", str(tmp_path), "--worlds", "patchy", "--seeds", "1"]

    assert script.main(base) == 0
    stage_2 = ["--births", "copied", "--num-steps", "4000", "--max-population", "96", "--no-checkpoint"]
    assert script.main([*base, *stage_2]) == 0
    assert grown == [("cold", 3000, 48, True), ("copied", 4000, 96, False)]


def test_a_colony_grown_under_another_birth_rule_is_not_taken_for_this_one(tmp_path, monkeypatch, capsys):
    target = _colony(tmp_path, survivors=None)
    monkeypatch.setattr(script, "run_donor_colony", pytest.fail)
    base = ["colonies", "--output-dir", str(tmp_path), "--worlds", "patchy", "--seeds", "1", "--births", "full"]

    # Not even to delete and grow it again.
    assert script.main([*base, "--restart-unfinished"]) == 1
    assert "has --births cold" in capsys.readouterr().err
    assert (target / COLONY_FILENAME).exists()


def test_a_finished_colony_with_other_steps_or_cap_is_not_reused(tmp_path, monkeypatch, capsys):
    _colony(tmp_path, survivors=30)
    monkeypatch.setattr(script, "run_donor_colony", pytest.fail)

    command = ["colonies", "--output-dir", str(tmp_path), "--worlds", "patchy", "--seeds", "1"]
    assert script.main([*command, "--num-steps", "4000", "--max-population", "96"]) == 1
    err = capsys.readouterr().err
    assert "grew for 3000 steps with cap 48" in err


def test_score_saves_one_record_per_colony_and_names_the_ones_it_cannot(tmp_path, monkeypatch, capsys):
    colonies, scores = tmp_path / "colonies", tmp_path / "scores"
    for seed in (1, 2):
        _colony(colonies / "cold", seed=seed)

    def _fake_score(folder):
        settings = ColonySettings.read(folder)
        if settings.seed == 2:
            raise ValueError("steps are missing")
        return {"births": settings.births, "world": settings.world, "seed": settings.seed, "newborns": [{}, {}]}

    monkeypatch.setattr(script, "score_colony", _fake_score)

    assert script.main(["score", "--colonies", str(colonies), "--output-dir", str(scores)]) == 1
    printed = capsys.readouterr()
    assert "2 newborns" in printed.out
    assert "seed_2: steps are missing" in printed.err
    assert [path.name for path in scores.iterdir()] == ["cold_patchy_seed_1.json"]
    assert script.main(["score", "--colonies", str(tmp_path / "none"), "--output-dir", str(scores)]) == 1


def _score_files(folder: Path, seeds: list[int], *, gain: float = 3.0) -> Path:
    """Write every colony of each seed, with newborns that gain by inheriting in mixed ones."""
    folder.mkdir()
    for births, world, seed in product(("cold", "mixed", "full", "copied"), ("patchy", "spread"), seeds):
        starts = {"mixed": ("cold", "full")}.get(births, (births,))
        record = {
            "births": births,
            "world": world,
            "seed": seed,
            "num_steps": 1000,
            "max_population": 96,
            "population": [25 + (seed % 3 + 5 if births == "full" else 0)] * 1000,
            "food_left": [100.0] * 1000,
            "food_gathered": [4.0] * 1000,
            "newborns": [
                {
                    "parent_id": "founder",
                    "start": start,
                    "inherited_in_a_row": int(start != "cold"),
                    "parent_inherited_in_a_row": 0,
                    "parent_training_updates": 5,
                    "food": {"50": 4.0 + (gain + seed % 3 if start == "full" else 0.0), "300": None},
                    "offspring": {"50": 0.0, "300": None},
                }
                for start in starts
            ],
        }
        (folder / f"{births}_{world}_seed_{seed}.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def test_trial_check_says_whether_the_main_run_can_go_ahead(tmp_path, capsys):
    scores = _score_files(tmp_path / "trial", [7, 8])
    assert script.main(["trial-check", "--scores", str(scores)]) == 0
    assert "All checks pass" in capsys.readouterr().out

    (scores / "cold_patchy_seed_7.json").unlink()
    assert script.main(["trial-check", "--scores", str(scores)]) == 1
    assert "missing: cold patchy seed 7" in capsys.readouterr().out


def test_analyze_colonies_prints_the_tests_and_saves_them(tmp_path, capsys):
    scores, trial = _score_files(tmp_path / "main", [41, 42, 43, 44]), _score_files(tmp_path / "trial", [7])
    saved = tmp_path / "results" / "stage_2.json"
    command = ["analyze-colonies", "--scores", str(scores), "--trial", str(trial), "--output", str(saved)]

    assert script.main(command) == 0
    assert "Inheriting learning pays at both scales." in capsys.readouterr().out
    result = json.loads(saved.read_text(encoding="utf-8"), parse_constant=pytest.fail)
    assert (result["seeds"], result["no_room"]) == ([41, 42, 43, 44], [])

    (tmp_path / "empty").mkdir()
    assert script.main(["analyze-colonies", "--scores", str(scores), "--trial", str(tmp_path / "empty")]) == 1
    assert "No scored colonies" in capsys.readouterr().err
