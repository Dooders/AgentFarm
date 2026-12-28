"""Command-line plumbing for scripts/run_inheritance_ladder.py."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from farm.runners.inheritance_ladder import (
    COLONY_FILENAME,
    METADATA_FILENAME,
    NEWBORN_STARTS,
    ColonySettings,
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
    seeds = [str(seed) for seed in range(24)]
    args = script.build_parser().parse_args(_newborn_args(tmp_path, "--seeds", *seeds))

    plan = script.plan_newborns(args)

    # 24 seeds x 2 parent worlds x 2 birth worlds x 2 parents x 8 starts.
    assert len(plan) == 1536
    assert sum(item["steps"] == 300 for item in plan) == 384
    assert {item["start"] for item in plan if item["steps"] == 300} == {"dose_0", "dose_1"}
    assert {item["steps"] for item in plan} == {100, 300}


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

    def _fake_run(host, donor, role, start, *, steps, newborn_epsilon):
        calls.append(start)
        return {
            "host_world": "patchy",
            "host_seed": 1,
            "donor_world": "patchy",
            "donor_seed": 1,
            "donor_role": role,
            "start": start,
            "steps": steps,
            "newborn_epsilon": newborn_epsilon,
        }

    monkeypatch.setattr(script, "run_newborn", _fake_run)
    base = ["--seeds", "1", "--worlds", "patchy", "--donors", "most_trained"]

    script.main(_newborn_args(tmp_path, *base, "--starts", "cold"))
    script.main(_newborn_args(tmp_path, *base, "--starts", "cold", "dose_1"))
    assert calls == ["cold", "dose_1"]
    assert len(read_records(tmp_path / "out" / "seed_1.jsonl")) == 2

    # Another exploration rate is a different run, not a repeat.
    script.main(_newborn_args(tmp_path, *base, "--starts", "cold", "--newborn-epsilon", "1.0"))
    assert calls == ["cold", "dose_1", "cold"]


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

    monkeypatch.setattr(script, "run_donor_colony", lambda settings, path: started.append(path) or _Result())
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
