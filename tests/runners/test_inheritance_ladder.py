"""Donor colonies and matched newborn runs for the inheritance ladder."""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch

from farm.core.decision.decision import TIANSHOU_AVAILABLE
from farm.core.policy_inheritance import draws_cold_birth
from farm.runners import inheritance_ladder as ladder
from farm.runners.inheritance_ladder import (
    BIRTH_RULES,
    LADDER_WORLDS,
    LEAST_TRAINED,
    MOST_TRAINED,
    NEWBORN_STARTS,
    ColonySettings,
    append_record,
    colony_status,
    donor_training_updates,
    read_colony_config,
    read_records,
    record_key,
    run_donor_colony,
    run_newborn,
    select_donors,
    write_colony_config,
)
from farm.runners.inheritance_ladder_colonies import score_colony
from farm.runners.intrinsic_evolution_checkpoint import load_checkpoint_payload, restore_environment_from_checkpoint
from farm.runners.intrinsic_evolution_experiment import (
    BIRTH_LOG_FILENAME,
    IntrinsicEvolutionExperimentConfig,
    IntrinsicEvolutionPolicy,
    _append_births,
    _reset_birth_log,
)

SEED = 11
# Past the 32 experiences a DQN needs before its first update.
COLONY_STEPS = 48

requires_tianshou = pytest.mark.skipif(not TIANSHOU_AVAILABLE, reason="Tianshou required for live DQN modules")


def _settings(world: str, **overrides) -> ColonySettings:
    return ColonySettings(
        **{
            "world": world,
            "seed": SEED,
            "num_steps": COLONY_STEPS,
            "founders": 6,
            "max_population": 10,
            "environment": "testing",
            **overrides,
        }
    )


@pytest.fixture(scope="module")
def colonies(tmp_path_factory) -> dict[str, Path]:
    """One small finished colony in each world."""
    root = tmp_path_factory.mktemp("colonies")
    with pytest.MonkeyPatch.context() as patch:
        # Well-fed founders breed within a few steps, so short colonies have births.
        patch.setattr(ladder, "FOUNDER_FOOD", 40)
        for world in LADDER_WORLDS:
            run_donor_colony(_settings(world), root / world)
    return {world: root / world for world in LADDER_WORLDS}


def _birth_moment(monkeypatch, colony: Path, start: str, *, repeat: int = 0) -> tuple[dict, dict]:
    """Return the newborn just before its first step, and the run's record."""
    seen = {}

    def _stop_before_the_first_step(**kwargs):
        environment = kwargs["environment"]
        seen["newborn"] = list(environment.alive_agent_objects)[-1]
        seen["python_state"] = random.getstate()
        seen["torch_state"] = torch.get_rng_state()
        seen["regrowth"] = [
            environment.resource_manager._seeded_regen_mask(step, 0.5).tolist() for step in range(1000, 1010)
        ]

    monkeypatch.setattr(ladder, "run_simulation", _stop_before_the_first_step)
    record = run_newborn(colony, colony, MOST_TRAINED, start, steps=1, ages=(1,), repeat=repeat)
    return seen, record


def _online_weights(agent) -> dict[str, torch.Tensor]:
    policy = agent.behavior.decision_module.algorithm.policy
    return {key: value for key, value in policy.state_dict().items() if not key.startswith("model_old.")}


def test_both_worlds_grow_the_same_food():
    supply = {
        world: node["initial_resources"] * node["resource_regen_rate"] * node["resource_regen_amount"]
        for world, node in LADDER_WORLDS.items()
    }

    assert supply["patchy"] == pytest.approx(supply["spread"]) == pytest.approx(4.8)


def test_settings_reach_the_config_and_survive_a_round_trip(tmp_path):
    settings = _settings("patchy")
    settings.write(tmp_path)
    config = ColonySettings.read(tmp_path).build_config()

    assert ColonySettings.read(tmp_path) == settings
    assert config.resources.initial_resources == 8
    assert config.resources.resource_regen_rate == 0.20
    assert config.resources.resource_regen_amount == 3
    assert (config.population.independent_agents, config.population.max_population) == (6, 10)
    assert config.population.system_agents == config.population.control_agents == 0
    policy = settings.build_policy()
    assert policy.mutation_rate == 0.0
    assert policy.newborn_epsilon == 0.2
    assert policy.tracks_birth_policy is True


def test_saved_config_keeps_every_setting(tmp_path):
    config = _settings("spread").build_config()
    config.learning.prior_strength = 0.7
    config.learning.explore_by_action_weight = False
    write_colony_config(config, tmp_path)

    restored = read_colony_config(tmp_path)

    assert restored.to_dict() == config.to_dict()
    assert (restored.learning.prior_strength, restored.learning.explore_by_action_weight) == (0.7, False)


def test_a_colony_without_saved_settings_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Grow it again"):
        read_colony_config(tmp_path)


def test_colonies_may_differ_only_in_world_and_seed(tmp_path):
    def _saved(name: str, settings: ColonySettings, **learning) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        config = settings.build_config()
        for field, value in learning.items():
            setattr(config.learning, field, value)
        settings.write(folder)
        write_colony_config(config, folder)
        return folder

    host = _saved("host", _settings("patchy"))
    ladder._check_same_settings(host, _saved("other_world", _settings("spread", seed=SEED + 1)))

    with pytest.raises(ValueError, match="different settings: learning.prior_strength"):
        ladder._check_same_settings(host, _saved("other_learning", _settings("spread"), prior_strength=0.0))
    # These two are not in the simulation config, but change what a parent learned.
    with pytest.raises(ValueError, match="different settings: newborn_epsilon"):
        ladder._check_same_settings(host, _saved("other_exploration", _settings("spread", newborn_epsilon=1.0)))
    with pytest.raises(ValueError, match="different settings: num_steps"):
        ladder._check_same_settings(host, _saved("other_length", _settings("spread", num_steps=COLONY_STEPS + 1)))


def test_settings_reject_unknown_worlds_and_impossible_sizes():
    with pytest.raises(ValueError, match="world must be one of"):
        _settings("desert")
    with pytest.raises(ValueError, match="no more than max_population"):
        _settings("patchy", founders=11)
    with pytest.raises(ValueError, match="control_arm must be one of"):
        IntrinsicEvolutionExperimentConfig(control_arm="asleep")
    with pytest.raises(ValueError, match="births must be one of"):
        _settings("patchy", births="warm")


def test_cold_colonies_keep_the_policy_that_stage_1_ran_with():
    assert ColonySettings("patchy", 11).build_policy() == IntrinsicEvolutionPolicy(
        mutation_rate=0.0,
        mutation_scale=0.0,
        selection_pressure="none",
        inheritance_mode="baldwinian",
        newborn_epsilon=0.2,
        track_birth_policy=True,
        log_births=True,
        seed=11,
    )


def test_a_colony_saved_before_birth_rules_is_a_cold_one(tmp_path):
    _settings("patchy").write(tmp_path)
    path = tmp_path / ladder.COLONY_FILENAME
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["births"]
    path.write_text(json.dumps(saved), encoding="utf-8")

    assert ColonySettings.read(tmp_path).births == "cold"


def test_newborns_are_not_tested_in_colonies_that_inherit(monkeypatch, tmp_path):
    monkeypatch.setattr(ladder, "_load_colony", lambda _folder: (_settings("patchy", births="mixed"), {}))

    with pytest.raises(ValueError, match="every other birth starts cold"):
        run_newborn(tmp_path, tmp_path, MOST_TRAINED, "cold")


def _record(agent_id: str, updates: int, *, birth_policy: bool = True) -> dict:
    return {
        "agent_id": agent_id,
        "model_state": {"target_update_iter": updates},
        "birth_policy_state": {"model.w": torch.zeros(1)} if birth_policy else None,
    }


def test_donors_are_the_most_and_least_trained_with_ties_to_the_lower_id():
    donors = select_donors(
        {"agents": [_record("d", 1), _record("c", 9), _record("b", 9), _record("a", 1), _record("z", 50, birth_policy=False)]}
    )

    assert donors[MOST_TRAINED]["agent_id"] == "b"
    assert donors[LEAST_TRAINED]["agent_id"] == "a"


def test_two_equally_trained_agents_are_still_two_donors():
    donors = select_donors({"agents": [_record("a", 0), _record("b", 0)]})

    assert {donor["agent_id"] for donor in donors.values()} == {"a", "b"}


def test_donor_selection_needs_two_agents_with_birth_networks():
    with pytest.raises(ValueError, match="found 1"):
        select_donors({"agents": [_record("a", 3), _record("b", 3, birth_policy=False)]})


def test_newborn_run_rejects_unknown_roles_starts_and_lengths(tmp_path):
    with pytest.raises(ValueError, match="donor_role"):
        run_newborn(tmp_path, tmp_path, "oldest", "cold")
    with pytest.raises(ValueError, match="start_name"):
        run_newborn(tmp_path, tmp_path, MOST_TRAINED, "warm")
    with pytest.raises(ValueError, match="steps"):
        run_newborn(tmp_path, tmp_path, MOST_TRAINED, "cold", steps=0)
    with pytest.raises(ValueError, match="repeat"):
        run_newborn(tmp_path, tmp_path, MOST_TRAINED, "cold", repeat=-1)
    with pytest.raises(ValueError, match="status: missing"):
        run_newborn(tmp_path, tmp_path, MOST_TRAINED, "cold")


def test_colony_status_tells_stopped_extinct_and_ready_apart(tmp_path):
    metadata = tmp_path / ladder.METADATA_FILENAME
    assert colony_status(tmp_path) == "missing"

    _settings("patchy").write(tmp_path)
    # A run that was stopped can leave a checkpoint behind.
    (tmp_path / "intrinsic_evolution_checkpoint.json").write_text("{}", encoding="utf-8")
    assert colony_status(tmp_path) == "unfinished"

    metadata.write_text(json.dumps({"final_population": 1}), encoding="utf-8")
    assert colony_status(tmp_path) == "died_out"
    metadata.write_text(json.dumps({"final_population": 2}), encoding="utf-8")
    assert colony_status(tmp_path) == "ready"


def test_control_colonies_cannot_take_newborns(tmp_path):
    _settings("patchy", control_arm="random").write(tmp_path)
    (tmp_path / ladder.METADATA_FILENAME).write_text(json.dumps({"final_population": 9}), encoding="utf-8")

    assert colony_status(tmp_path) == "control"
    with pytest.raises(ValueError, match="status: control"):
        run_newborn(tmp_path, tmp_path, MOST_TRAINED, "cold")


def test_records_round_trip_and_skip_a_line_cut_short(tmp_path):
    path = tmp_path / "newborns" / "seed_1.jsonl"
    record = {
        "host_world": "patchy",
        "host_seed": 1,
        "donor_world": "spread",
        "donor_seed": 1,
        "donor_role": MOST_TRAINED,
        "start": "cold",
        "repeat": 3,
        "steps": 100,
        "newborn_epsilon": 0.2,
    }
    append_record(path, record)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"host_world": "pat')

    assert read_records(path) == [record]
    # The next record is not joined to the broken line.
    append_record(path, {**record, "start": "dose_1"})
    assert [row["start"] for row in read_records(path)] == ["cold", "dose_1"]
    assert record_key(record) == ("patchy", 1, "spread", 1, MOST_TRAINED, "cold", 3, 100, 0.2)
    assert read_records(tmp_path / "missing.jsonl") == []


def test_birth_log_drops_births_that_a_resumed_run_will_repeat(tmp_path):
    _append_births(str(tmp_path), [{"step": 3}, {"step": 7}, {"step": 9}])
    with (tmp_path / BIRTH_LOG_FILENAME).open("a", encoding="utf-8") as handle:
        handle.write('{"step": 1')

    _reset_birth_log(str(tmp_path), keep_before_step=7)
    lines = (tmp_path / BIRTH_LOG_FILENAME).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in lines] == [3]

    _reset_birth_log(str(tmp_path), keep_before_step=0)
    assert (tmp_path / BIRTH_LOG_FILENAME).read_text(encoding="utf-8") == ""


@requires_tianshou
@pytest.mark.ml
def test_colony_keeps_a_final_checkpoint_with_birth_networks(colonies, tmp_path):
    payload = load_checkpoint_payload(str(colonies["patchy"]))

    assert payload is not None
    assert payload["logical_step"] == COLONY_STEPS
    assert colony_status(colonies["patchy"]) == "ready"
    assert max(donor_training_updates(agent) for agent in payload["agents"]) > 0
    for agent in payload["agents"]:
        birth = agent["birth_policy_state"]
        assert birth and not any(key.startswith("model_old.") for key in birth)

    settings = ColonySettings.read(colonies["patchy"])
    environment = restore_environment_from_checkpoint(
        payload,
        config=settings.build_config(),
        path=str(tmp_path),
        policy=settings.build_policy(),
        policy_rng=random.Random(0),
    )
    restored = {agent.agent_id: agent for agent in environment.alive_agent_objects}
    for agent in payload["agents"]:
        live = restored[agent["agent_id"]]
        assert live.food_gathered == agent["food_gathered"]
        for key, value in agent["birth_policy_state"].items():
            assert torch.equal(live.birth_policy_state[key], value)


@requires_tianshou
@pytest.mark.ml
def test_colony_logs_every_birth_as_a_cold_start(colonies):
    rows = [
        json.loads(line)
        for colony in colonies.values()
        for line in (colony / BIRTH_LOG_FILENAME).read_text(encoding="utf-8").splitlines()
    ]

    assert rows, "well-fed founders should have bred"
    for row in rows:
        assert row["mode"] == "baldwinian"
        assert row["outcome"] == "cold"
        assert row["dose"] is None
        assert row["child_epsilon"] == pytest.approx(0.2)
        assert row["parent_age"] >= 0
        assert row["parent_training_updates"] >= 0
        assert row["child_generation"] >= 1


@requires_tianshou
@pytest.mark.ml
def test_colony_stopped_partway_is_not_used(monkeypatch, tmp_path):
    from farm.runners import intrinsic_evolution_experiment as experiment_module

    run_simulation = experiment_module.run_simulation

    def _stop_partway(*args, **kwargs):
        on_step_end = kwargs["on_step_end"]

        def _on_step_end(environment, step):
            on_step_end(environment, step)
            if step == 3:
                raise KeyboardInterrupt

        return run_simulation(*args, **{**kwargs, "on_step_end": _on_step_end})

    monkeypatch.setattr(experiment_module, "run_simulation", _stop_partway)
    # Checkpoint every step, as a stop signal would at the step it arrives.
    monkeypatch.setattr(IntrinsicEvolutionExperimentConfig, "resolved_checkpoint_interval", lambda _self: 1)
    with pytest.raises(KeyboardInterrupt):
        run_donor_colony(_settings("spread"), tmp_path / "stopped")

    assert load_checkpoint_payload(str(tmp_path / "stopped"))["logical_step"] == 4
    assert colony_status(tmp_path / "stopped") == "unfinished"
    with pytest.raises(ValueError, match="status: unfinished"):
        run_newborn(tmp_path / "stopped", tmp_path / "stopped", MOST_TRAINED, "cold")


@requires_tianshou
@pytest.mark.ml
def test_colony_directory_is_never_overwritten(colonies):
    with pytest.raises(FileExistsError, match="already holds a colony"):
        run_donor_colony(_settings("patchy"), colonies["patchy"])


@requires_tianshou
@pytest.mark.ml
def test_no_learning_colony_never_trains(monkeypatch, tmp_path):
    from farm.core import simulation

    learning_pass = simulation._run_deferred_learning_updates
    controlled = []

    def _check_everyone_is_controlled(environment, *args, **kwargs):
        controlled.extend(
            getattr(agent.behavior.decision_module, "_control_learning_disabled", False)
            and not agent.behavior.decision_module.algorithm.training_enabled
            for agent in environment.alive_agent_objects
        )
        return learning_pass(environment, *args, **kwargs)

    monkeypatch.setattr(simulation, "_run_deferred_learning_updates", _check_everyone_is_controlled)
    monkeypatch.setattr(ladder, "FOUNDER_FOOD", 40)
    run_donor_colony(_settings("spread", control_arm="no_learning", num_steps=40), tmp_path / "control")

    # Newborns included, from the step they are born.
    assert (tmp_path / "control" / BIRTH_LOG_FILENAME).read_text(encoding="utf-8"), "founders should have bred"
    assert controlled and all(controlled)
    payload = load_checkpoint_payload(str(tmp_path / "control"))
    assert payload["agents"]
    assert all(donor_training_updates(agent) == 0 for agent in payload["agents"])


@requires_tianshou
@pytest.mark.ml
def test_newborns_get_exactly_the_network_their_start_names(monkeypatch, colonies):
    donor = select_donors(load_checkpoint_payload(str(colonies["patchy"])))[MOST_TRAINED]
    birth, current = donor["birth_policy_state"], donor["model_state"]["policy_state_dict"]
    assert any(not torch.equal(birth[key], current[key]) for key in birth), "the donor must have learned something"

    weights = {
        start: _online_weights(_birth_moment(monkeypatch, colonies["patchy"], start)[0]["newborn"])
        for start in NEWBORN_STARTS
    }

    for key in birth:
        assert torch.equal(weights["dose_0"][key], birth[key])
        assert torch.equal(weights["dose_1"][key], current[key])
        assert torch.equal(weights["dose_1_memories"][key], current[key])
        torch.testing.assert_close(weights["dose_0.5"][key], birth[key] + 0.5 * (current[key] - birth[key]))
    for start in ("cold", "scrambled"):
        assert any(not torch.equal(weights[start][key], birth[key]) for key in birth)
        assert any(not torch.equal(weights[start][key], current[key]) for key in birth)


@requires_tianshou
@pytest.mark.ml
def test_every_start_begins_from_the_same_moment(monkeypatch, colonies):
    moments = [_birth_moment(monkeypatch, colonies["patchy"], start) for start in ("cold", "dose_1", "scrambled")]
    (first, first_record), *others = moments

    for seen, record in others:
        assert seen["python_state"] == first["python_state"]
        assert torch.equal(seen["torch_state"], first["torch_state"])
        assert seen["regrowth"] == first["regrowth"]
        for name in ("newborn_id", "born_beside", "born_at_step", "newborn_epsilon", "donor_id"):
            assert record[name] == first_record[name]
        assert seen["newborn"].position == first["newborn"].position
    assert first_record["newborn_epsilon"] == pytest.approx(0.2)
    assert first_record["born_beside"] == first_record["donor_id"]


@requires_tianshou
@pytest.mark.ml
def test_each_repeat_has_its_own_luck_and_the_same_inheritance(monkeypatch, colonies):
    colony = colonies["patchy"]
    first, first_record = _birth_moment(monkeypatch, colony, "dose_1")
    second, second_record = _birth_moment(monkeypatch, colony, "dose_1", repeat=1)
    matched, _ = _birth_moment(monkeypatch, colony, "dose_0", repeat=1)

    assert (first_record["repeat"], second_record["repeat"]) == (0, 1)
    assert second["python_state"] != first["python_state"]
    assert not torch.equal(second["torch_state"], first["torch_state"])
    assert second["regrowth"] != first["regrowth"]
    # The same newborn in the same place, with the same inherited network.
    assert second_record["donor_id"] == first_record["donor_id"]
    assert second["newborn"].position == first["newborn"].position
    for key, value in _online_weights(first["newborn"]).items():
        assert torch.equal(_online_weights(second["newborn"])[key], value)
    # Within a repeat, starts are still matched.
    assert matched["python_state"] == second["python_state"]
    assert matched["regrowth"] == second["regrowth"]

    cold = [_online_weights(_birth_moment(monkeypatch, colony, "cold", repeat=r)[0]["newborn"]) for r in (0, 1)]
    assert any(not torch.equal(cold[0][key], cold[1][key]) for key in cold[0])


@requires_tianshou
@pytest.mark.ml
def test_newborns_use_the_settings_their_colony_grew_with(monkeypatch, colonies, tmp_path):
    """A colony grown before a default changed must not pick up the new default."""
    colony = tmp_path / "older_colony"
    shutil.copytree(colonies["patchy"], colony)
    config = read_colony_config(colony)
    assert config.learning.prior_strength != 0.0
    assert config.learning.explore_by_action_weight is True
    config.learning.prior_strength = 0.0
    config.learning.explore_by_action_weight = False
    write_colony_config(config, colony)

    newborn = _birth_moment(monkeypatch, colony, "dose_1")[0]["newborn"]

    decision = newborn.behavior.decision_module.config
    assert decision.prior_strength == 0.0
    assert decision.explore_by_action_weight is False
    # A parent from a colony with other settings would mix the two.
    with pytest.raises(ValueError, match="different settings"):
        run_newborn(colonies["spread"], colony, MOST_TRAINED, "dose_1", steps=1)


@requires_tianshou
@pytest.mark.ml
def test_reward_counts_from_birth(monkeypatch, colonies):
    seen, record = _birth_moment(monkeypatch, colonies["patchy"], "dose_1")
    assert record["by_age"]["1"]["reward"] == 0.0
    assert seen["newborn"].total_reward == 0.0
    monkeypatch.undo()

    lived = run_newborn(colonies["patchy"], colonies["patchy"], MOST_TRAINED, "dose_1", steps=3, ages=(1, 3))

    assert lived["by_age"]["3"]["reward"] != 0.0


@requires_tianshou
@pytest.mark.ml
def test_the_same_run_twice_gives_the_same_record(colonies):
    runs = [
        run_newborn(colonies["patchy"], colonies["patchy"], MOST_TRAINED, "dose_1_memories", steps=6, ages=(2, 6, 50))
        for _ in range(2)
    ]

    assert runs[0] == runs[1]
    assert set(runs[0]["by_age"]) == {"2", "6"}
    assert runs[0]["by_age"]["6"]["food_gathered"] >= runs[0]["by_age"]["2"]["food_gathered"]


@requires_tianshou
@pytest.mark.ml
def test_newborn_can_be_born_in_the_other_world(colonies):
    records = [
        run_newborn(colonies["spread"], colonies["patchy"], LEAST_TRAINED, start, steps=2, ages=(2,), newborn_epsilon=1.0)
        for start in ("dose_0", "dose_1")
    ]

    for record in records:
        assert (record["host_world"], record["donor_world"], record["at_home"]) == ("spread", "patchy", False)
        assert record["newborn_epsilon"] == pytest.approx(1.0)
    assert records[0]["born_beside"] == records[1]["born_beside"]


@requires_tianshou
@pytest.mark.ml
def test_a_start_that_cannot_be_applied_is_an_error(monkeypatch, colonies):
    build = ladder.build_agent_from_record

    def _forget_the_birth_network(*args, **kwargs):
        donor = build(*args, **kwargs)
        donor.birth_policy_state = None
        return donor

    monkeypatch.setattr(ladder, "build_agent_from_record", _forget_the_birth_network)
    with pytest.raises(RuntimeError, match="no_birth_policy"):
        run_newborn(colonies["patchy"], colonies["patchy"], MOST_TRAINED, "dose_1", steps=1)


def _give_birth(colony: Path, births: str, scratch: Path) -> dict:
    """Restore a colony under a birth rule and have its most trained agent breed once."""
    settings = replace(ColonySettings.read(colony), births=births)
    payload = load_checkpoint_payload(str(colony))
    config = read_colony_config(colony)
    config.population.max_population = 50  # Leave room for the child.
    environment = restore_environment_from_checkpoint(
        payload, config=config, path=str(scratch), policy=settings.build_policy(), policy_rng=random.Random(SEED)
    )
    parent_id = select_donors(payload)[MOST_TRAINED]["agent_id"]
    parent = next(agent for agent in environment.alive_agent_objects if agent.agent_id == parent_id)
    parent.get_component("resource").add(100)
    # Not the colony's own seed: that would build its first founder's network again.
    ladder._seed_everything(SEED + 1)

    assert parent.reproduce() is True

    (birth,) = environment.inheritance_telemetry.drain_births()
    child = next(agent for agent in environment.alive_agent_objects if agent.agent_id == birth["child_id"])
    return {
        "birth": birth,
        "child": _online_weights(child),
        "parent_now": _online_weights(parent),
        "parent_at_birth": parent.birth_policy_state,
        "child_at_birth": child.birth_policy_state,
        "luck": (
            random.getstate(),
            np.random.get_state()[1].tolist(),
            torch.get_rng_state().tolist(),
            environment.intrinsic_evolution_rng.getstate(),
        ),
    }


def _same(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(first[key], second[key]) for key in second)


@requires_tianshou
@pytest.mark.ml
def test_every_agent_of_a_cold_colony_starts_with_a_network_of_its_own(colonies):
    for colony in colonies.values():
        networks = [agent["birth_policy_state"] for agent in load_checkpoint_payload(str(colony))["agents"]]

        assert len(networks) > 1
        assert not any(_same(first, second) for first, second in combinations(networks, 2))


@requires_tianshou
@pytest.mark.ml
def test_each_birth_rule_gives_the_network_it_names(colonies, tmp_path):
    born = {rule: _give_birth(colonies["patchy"], rule, tmp_path / rule) for rule in BIRTH_RULES}

    for case in born.values():
        assert not _same(case["parent_now"], case["parent_at_birth"]), "the parent must have learned something"
        assert _same(case["child"], case["child_at_birth"])
    assert _same(born["full"]["child"], born["full"]["parent_now"])
    assert _same(born["copied"]["child"], born["copied"]["parent_at_birth"])
    assert not _same(born["cold"]["child"], born["cold"]["parent_now"])
    assert not _same(born["cold"]["child"], born["cold"]["parent_at_birth"])

    # The log holds the start each child got, not the colony's setting.
    logged = {rule: tuple(case["birth"][name] for name in ("mode", "dose", "outcome")) for rule, case in born.items()}
    assert logged["cold"] == ("baldwinian", None, "cold")
    assert logged["full"] == ("dose", 1.0, "applied")
    assert logged["copied"] == ("dose", 0.0, "applied")
    drew = "cold" if draws_cold_birth(0.5, SEED, born["mixed"]["birth"]["child_id"]) else "full"
    assert logged["mixed"] == logged[drew]
    assert _same(born["mixed"]["child"], born[drew]["child"])


@requires_tianshou
@pytest.mark.ml
def test_every_birth_rule_uses_up_the_same_random_numbers(colonies, tmp_path):
    luck = [_give_birth(colonies["patchy"], rule, tmp_path / rule)["luck"] for rule in BIRTH_RULES]

    assert all(state == luck[0] for state in luck)


@requires_tianshou
@pytest.mark.ml
def test_a_mixed_colony_repeats_exactly_and_is_scored_as_it_was_lived(monkeypatch, tmp_path):
    from farm.runners import intrinsic_evolution_experiment as experiment_module

    monkeypatch.setattr(ladder, "FOUNDER_FOOD", 40)
    run_simulation = experiment_module.run_simulation
    lived = {}

    def _watch(*args, **kwargs):
        on_step_end = kwargs["on_step_end"]
        population, food_left, food_at_10 = [], [], {}
        lived.update(population=population, food_left=food_left, food_at_10=food_at_10)

        def _on_step_end(environment, step):
            on_step_end(environment, step)
            alive = list(environment.alive_agent_objects)
            population.append(len(alive))
            food_left.append(sum(node.amount for node in environment.resources))
            for agent in alive:
                if step == agent.birth_time + 10:
                    food_at_10[agent.agent_id] = agent.food_gathered

        return run_simulation(*args, **{**kwargs, "on_step_end": _on_step_end})

    monkeypatch.setattr(experiment_module, "run_simulation", _watch)
    settings = _settings("spread", births="mixed", max_population=30)
    records = []
    for name in ("first", "second"):
        run_donor_colony(settings, tmp_path / name)
        records.append(score_colony(tmp_path / name))

    record = records[0]
    assert record == records[1]
    assert record["births"] == "mixed"
    assert record["newborns"], "well-fed founders should have bred"
    for newborn in record["newborns"]:
        assert newborn["start"] == ("cold" if draws_cold_birth(0.5, SEED, newborn["id"]) else "full")
    assert record["population"] == lived["population"]
    assert record["food_left"] == pytest.approx(lived["food_left"], abs=1e-3)
    followed = {row["id"]: row["food"]["10"] for row in record["newborns"] if row["id"] in lived["food_at_10"]}
    assert followed, "some newborns should have lived to age 10"
    assert followed == pytest.approx({child: lived["food_at_10"][child] for child in followed}, abs=1e-3)
