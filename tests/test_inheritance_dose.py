"""The inheritance dose: parent's birth network plus a share of what it learned (#1330)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium
import numpy as np
import pytest
import torch

from farm.config import SimulationConfig
from farm.core.agent.core import AgentCore
from farm.core.decision.config import DecisionConfig
from farm.core.decision.decision import TIANSHOU_AVAILABLE, DecisionModule
from farm.core.policy_inheritance import (
    WARMSTART_REASON_NO_BIRTH_POLICY,
    apply_dosed_policy_warmstart,
    apply_p3_policy_warmstart,
    capture_birth_policy,
    dosed_policy_state,
    draws_cold_birth,
    training_updates,
)
from farm.runners.intrinsic_evolution_experiment import (
    BIRTH_LOG_FILENAME,
    InitialConditionsConfig,
    IntrinsicEvolutionExperiment,
    IntrinsicEvolutionExperimentConfig,
    IntrinsicEvolutionPolicy,
)

STATE_DIM = 8
N_ACTIONS = 4
BATCH_SIZE = 16

requires_tianshou = pytest.mark.skipif(not TIANSHOU_AVAILABLE, reason="Tianshou required for live DQN modules")


def _agent(agent_id: str, seed: int) -> SimpleNamespace:
    """Return an agent with its own real DQN."""
    torch.manual_seed(seed)
    module = DecisionModule(
        agent=SimpleNamespace(agent_id=agent_id),
        action_space=gymnasium.spaces.Discrete(N_ACTIONS),
        observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(STATE_DIM,)),
        config=DecisionConfig(algorithm_type="dqn", rl_batch_size=BATCH_SIZE),
    )
    return SimpleNamespace(agent_id=agent_id, behavior=SimpleNamespace(decision_module=module))


def _algorithm(agent):
    return agent.behavior.decision_module.algorithm


def _weights(agent) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in _algorithm(agent).policy.state_dict().items()}


def _move_weights(agent, seed: int) -> None:
    """Change every weight, the target network's differently from the online one's."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for tensor in _algorithm(agent).policy.state_dict().values():
            tensor.add_(torch.randn(tensor.shape, generator=generator))


def _train(agent, steps: int = 48) -> None:
    algorithm = _algorithm(agent)
    rng = np.random.default_rng(0)
    # The learner logs a failed update and carries on. Here a failure is an error.
    updates = 0
    with patch("farm.core.decision.algorithms.tianshou.logger") as learner_log:
        for _ in range(steps):
            state, next_state = rng.normal(size=(2, STATE_DIM)).astype(np.float32)
            algorithm.store_experience(state, int(rng.integers(N_ACTIONS)), float(rng.normal()), next_state, False)
            updates += int(algorithm.train({}))
    assert not learner_log.warning.called, learner_log.warning.call_args_list[0]
    assert updates > 0, {
        "stored": len(algorithm.replay_buffer),
        "batch_size": algorithm.batch_size,
        "step_count": algorithm.step_count,
        "last_train": algorithm._last_train_step_count,
        "last_failed": algorithm._last_failed_train_step_count,
    }
    assert training_updates(agent) >= updates, {
        "updates": updates,
        "policy": {key: value for key, value in vars(algorithm.policy).items() if isinstance(value, (int, float, bool))},
    }


def _adam_tensors(agent) -> list[torch.Tensor]:
    return [
        value
        for optimizer in _algorithm(agent)._get_policy_optimizers().values()
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    ]


@pytest.fixture
def family():
    """A parent that has changed since birth, its weights at birth, and a newborn."""
    parent, child = _agent("parent", seed=1), _agent("child", seed=2)
    at_birth = _weights(parent)
    assert capture_birth_policy(parent) is True
    _move_weights(parent, seed=3)
    return parent, at_birth, child


@requires_tianshou
def test_dose_zero_gives_the_parents_birth_network_exactly(family):
    parent, at_birth, child = family

    assert apply_dosed_policy_warmstart(parent, child, dose=0.0) is None

    for key, value in _weights(child).items():
        assert torch.equal(value, at_birth[key.replace("model_old.", "model.", 1)]), key


@requires_tianshou
def test_dose_one_gives_the_parents_current_network_exactly(family):
    parent, _, child = family

    assert apply_dosed_policy_warmstart(parent, child, dose=1.0) is None

    current = _weights(parent)
    for key, value in _weights(child).items():
        assert torch.equal(value, current[key]), key


@requires_tianshou
def test_partial_dose_moves_part_of_the_way(family):
    parent, at_birth, child = family

    assert apply_dosed_policy_warmstart(parent, child, dose=0.25) is None

    current = _weights(parent)
    for key, value in _weights(child).items():
        birth = at_birth[key.replace("model_old.", "model.", 1)]
        torch.testing.assert_close(value, birth + 0.25 * (current[key] - birth))


@requires_tianshou
def test_later_changes_to_the_parent_do_not_reach_the_child(family):
    parent, _, child = family
    apply_dosed_policy_warmstart(parent, child, dose=1.0)
    capture_birth_policy(child)
    before = _weights(child)

    _move_weights(parent, seed=4)

    for key, value in _weights(child).items():
        assert torch.equal(value, before[key]), key
    for key, value in child.birth_policy_state.items():
        assert torch.equal(value, before[key]), key


@requires_tianshou
def test_scramble_keeps_the_size_of_the_change_but_not_its_content(family):
    parent, at_birth, child = family
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()[1].copy()

    assert apply_dosed_policy_warmstart(parent, child, dose=1.0, scramble=True) is None

    # A control must not shift the simulation's random numbers.
    assert torch.equal(torch.get_rng_state(), torch_state)
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_state)
    current = _weights(parent)
    for key, value in _weights(child).items():
        birth = at_birth[key.replace("model_old.", "model.", 1)]
        learned, scrambled = current[key] - birth, value - birth
        torch.testing.assert_close(scrambled.flatten().sort().values, learned.flatten().sort().values, atol=1e-5, rtol=0)
        assert not torch.allclose(scrambled, learned, atol=1e-3)


@requires_tianshou
def test_scramble_is_repeatable_for_one_child_and_differs_between_children(family):
    parent, _, child = family
    twin, sibling = _agent("child", seed=5), _agent("sibling", seed=6)
    for newborn in (child, twin, sibling):
        apply_dosed_policy_warmstart(parent, newborn, dose=1.0, scramble=True)

    key = next(iter(_weights(child)))
    assert torch.equal(_weights(child)[key], _weights(twin)[key])
    assert not torch.equal(_weights(child)[key], _weights(sibling)[key])


@requires_tianshou
def test_parent_without_a_saved_birth_network_is_skipped():
    parent, child = _agent("parent", seed=1), _agent("child", seed=2)
    before = _weights(child)

    assert apply_dosed_policy_warmstart(parent, child, dose=0.5) == WARMSTART_REASON_NO_BIRTH_POLICY
    for key, value in _weights(child).items():
        assert torch.equal(value, before[key]), key


@pytest.mark.parametrize("dose", [-0.1, 1.1, float("nan")])
def test_dose_outside_the_unit_interval_is_rejected(dose):
    with pytest.raises(ValueError, match="dose must be between 0 and 1"):
        dosed_policy_state({}, {}, dose)
    with pytest.raises(ValueError, match="warmstart_dose must be between 0 and 1"):
        IntrinsicEvolutionPolicy(inheritance_mode="dose", warmstart_dose=dose)


def test_non_float_entries_are_copied_from_the_current_network():
    current = {"model.steps": torch.tensor(7), "model.w": torch.tensor([3.0])}

    dosed = dosed_policy_state({"model.w": torch.tensor([1.0])}, current, 0.5)

    assert int(dosed["model.steps"]) == 7
    assert float(dosed["model.w"]) == 2.0


@requires_tianshou
def test_p3_child_does_not_share_the_parents_optimizer_state():
    parent, child = _agent("parent", seed=1), _agent("child", seed=2)
    _train(parent)
    assert training_updates(parent) > 0
    before = [tensor.clone() for tensor in _adam_tensors(parent)]
    assert before, "the parent must have Adam state for this test to mean anything"

    assert apply_p3_policy_warmstart(parent, child, replay_buffer_limit=32) is None
    _train(child, steps=8)

    assert training_updates(child) > 0
    for tensor, original in zip(_adam_tensors(parent), before, strict=True):
        assert torch.equal(tensor, original)


@requires_tianshou
def test_training_updates_counts_only_the_agents_own_updates():
    parent, child = _agent("parent", seed=1), _agent("child", seed=2)
    capture_birth_policy(parent)
    _train(parent)

    apply_dosed_policy_warmstart(parent, child, dose=1.0)

    assert training_updates(parent) > 0
    assert training_updates(child) == 0
    assert training_updates(SimpleNamespace()) is None


def test_birth_network_tracking_is_off_by_default_and_implied_by_dose_mode():
    assert IntrinsicEvolutionPolicy().tracks_birth_policy is False
    assert IntrinsicEvolutionPolicy(track_birth_policy=True).tracks_birth_policy is True
    assert IntrinsicEvolutionPolicy(inheritance_mode="dose").tracks_birth_policy is True


def test_agents_without_a_network_have_no_birth_policy():
    assert capture_birth_policy(SimpleNamespace()) is False


def test_food_counter_adds_up_successful_gathers_only():
    agent = object.__new__(AgentCore)
    for result in (
        {"success": True, "details": {"amount_gathered": 3}},
        {"success": True, "details": {"amount_gathered": 1.5}},
        {"success": False, "details": {}},
        {"success": False, "error": "Action execution failed"},
        None,
    ):
        agent._record_food_gathered(result)

    assert agent.food_gathered == 4.5


def test_cold_births_are_drawn_from_the_seed_and_the_childs_id():
    children = [f"agent_{number}" for number in range(4000)]
    draws = [draws_cold_birth(0.5, 11, child) for child in children]

    assert draws == [draws_cold_birth(0.5, 11, child) for child in children]
    assert draws != [draws_cold_birth(0.5, 12, child) for child in children]
    assert 0.47 < sum(draws) / len(draws) < 0.53
    assert not any(draws_cold_birth(0.0, 11, child) for child in children)
    assert all(draws_cold_birth(1.0, 11, child) for child in children)


def test_a_share_of_cold_births_must_be_a_share_and_needs_a_seed():
    assert IntrinsicEvolutionPolicy().cold_birth_share == 0.0
    assert IntrinsicEvolutionPolicy(cold_birth_share=1.0).seed is None
    with pytest.raises(ValueError, match="cold_birth_share must be between 0 and 1"):
        IntrinsicEvolutionPolicy(cold_birth_share=1.5, seed=1)
    with pytest.raises(ValueError, match="so set one"):
        IntrinsicEvolutionPolicy(cold_birth_share=0.5)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _breeding_config(seed: int) -> SimulationConfig:
    """A small testing world whose well-fed founders breed within a few steps."""
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.debug = False
    config.verbose_logging = False
    config.seed = seed
    population = config.population
    for agent_type in ("system_agents", "control_agents", "order_agents", "chaos_agents"):
        setattr(population, agent_type, 0)
    population.independent_agents = 6
    population.max_population = 10
    config.agent_behavior.initial_resource_level = 40
    config.database.use_in_memory_db = True
    return config


@requires_tianshou
@pytest.mark.ml
def test_all_cold_births_in_dose_mode_skip_the_warm_start(tmp_path):
    """A dose run that draws every birth cold starts each child as baldwinian."""
    seed = 11
    steps = 40
    IntrinsicEvolutionExperiment(
        _breeding_config(seed),
        IntrinsicEvolutionExperimentConfig(
            num_steps=steps,
            snapshot_interval=steps,
            install_default_initial_diversity=False,
            initial_conditions=InitialConditionsConfig(profile="legacy"),
            policy=IntrinsicEvolutionPolicy(
                mutation_rate=0.0,
                mutation_scale=0.0,
                selection_pressure="none",
                inheritance_mode="dose",
                warmstart_dose=1.0,
                cold_birth_share=1.0,
                log_births=True,
                seed=seed,
            ),
            output_dir=str(tmp_path),
            seed=seed,
        ),
    ).run()

    rows = _read_jsonl(tmp_path / BIRTH_LOG_FILENAME)
    assert rows, "founders should have bred"
    for row in rows:
        assert row["mode"] == "baldwinian"
        assert row["outcome"] == "cold"
        assert row["dose"] is None

    metadata = json.loads((tmp_path / "intrinsic_evolution_metadata.json").read_text(encoding="utf-8"))
    metrics = metadata["policy_inheritance_metrics"]
    assert metrics["warmstart_applied"] == 0
    assert metrics["warmstart_skipped"] == 0
