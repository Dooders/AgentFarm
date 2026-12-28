"""Tests for the M5-F DQN learning evaluation harness."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from farm.core.agent.core import AgentCore
from farm.core.channels import DEFAULT_OBSERVATION_CHANNELS
from farm.core.decision.algorithms.tianshou import TianshouWrapper
from farm.core.decision.decision import DecisionModule
from scripts import evaluate_dqn_learning as harness
from scripts.evaluate_dqn_learning import (
    ARMS,
    BOTH_ARM,
    CHANNELS_ARM,
    DEATH_CAUSES,
    DECISION_ARMS,
    EXPLORE_ARM,
    NO_TRAINING_ARMS,
    POOLED_ARM,
    PREREGISTERED_SEEDS,
    PRIOR_ARM,
    PRIOR_ARM_STRENGTH,
    ArmRecorder,
    action_share,
    aggregate_runs,
    apply_pooling_decision_rule,
    build_parser,
    build_report,
    collect_run_metrics,
    current_rss_mb,
    format_summary_table,
    installed_arm,
    json_safe,
    main,
    masked_argmax,
    normalize_masked,
    parse_arms,
    parse_seeds,
    run_harness,
    sample_control_action,
    shannon_entropy,
    split_reward_by_choice,
    split_reward_by_source,
)


def test_shannon_entropy_uniform_matches_log_n():
    n = 8
    assert shannon_entropy(np.full(n, 1.0 / n)) == pytest.approx(math.log(n))


def test_masked_argmax_respects_mask():
    values = np.array([0.1, 0.9, 0.8])
    mask = np.array([True, False, True])
    assert masked_argmax(values, mask) == 2


def test_normalize_masked_falls_back_to_uniform_valid():
    dist = normalize_masked(np.zeros(4), np.array([True, False, True, False]))
    assert dist.tolist() == pytest.approx([0.5, 0.0, 0.5, 0.0])


def test_action_share_defend_by_name():
    names = ["attack", "move", "gather", "reproduce", "share", "defend", "pass", "communicate"]
    share = action_share([5, 5, 2, 5], 8, names)
    assert share["defend"] == pytest.approx(0.75)
    assert share["gather"] == pytest.approx(0.25)


def test_parse_seeds_and_arms():
    assert parse_seeds("42, 7,13") == [42, 7, 13]
    assert parse_arms("learning,random") == ["learning", "random"]
    assert parse_arms("learning_pooled") == ["learning_pooled"]
    with pytest.raises(ValueError):
        parse_arms("learning,bandit")
    args = build_parser().parse_args(["--seeds", "42", "--steps", "4"])
    assert args.seeds == "42"
    assert args.steps == 4
    pooled_args = build_parser().parse_args(["--include-pooled"])
    assert pooled_args.include_pooled is True
    assert PREREGISTERED_SEEDS[:2] == (42, 7)
    assert len(PREREGISTERED_SEEDS) >= 5


def _stub_module(num_actions: int = 4) -> Mock:
    module = Mock()
    module.num_actions = num_actions
    module._create_action_mask.side_effect = lambda enabled: (
        np.ones(num_actions, dtype=bool)
        if not enabled
        else np.isin(np.arange(num_actions), enabled)
    )
    module._advance_epsilon_if_available = Mock()
    module._map_to_enabled_index.side_effect = lambda chosen, enabled: (
        enabled.index(chosen) if enabled else chosen
    )
    return module


def test_weights_only_ignores_q_and_samples_prior():
    module = _stub_module()
    weights = np.array([0.0, 0.0, 1.0, 0.0])
    np.random.seed(0)
    chosen = {sample_control_action(module, None, weights, "weights_only") for _ in range(12)}
    assert chosen == {2}


def test_random_arm_respects_action_mask():
    module = _stub_module()
    enabled = [1, 3]
    np.random.seed(1)
    chosen = [sample_control_action(module, enabled, None, "random") for _ in range(40)]
    assert set(chosen) <= {0, 1}
    assert set(chosen) == {0, 1}


def test_installed_arm_restores_default_decision_methods():
    original_decide = DecisionModule.decide_action
    original_train = DecisionModule.train_if_ready
    recorder = ArmRecorder(arm="random")
    with installed_arm("random", recorder):
        assert DecisionModule.decide_action is not original_decide
    assert DecisionModule.decide_action is original_decide
    assert DecisionModule.train_if_ready is original_train


@pytest.mark.parametrize("arm", sorted(NO_TRAINING_ARMS))
def test_no_learning_train_if_ready_is_blocked(arm):
    recorder = ArmRecorder(arm=arm)
    module = Mock()
    with installed_arm(arm, recorder):
        assert DecisionModule.train_if_ready(module) is False


def _metric_row(**overrides):
    row = {
        "greedy_agreement": 0.2,
        "softmax_entropy": 2.0,
        "uniform_entropy": math.log(8),
        "probe_greedy_defend_share_early": 0.1,
        "probe_greedy_defend_share_late": 0.4,
        "replay_stores": 10,
        "learn_steps": 2,
        "trained_agent_fraction": 0.5,
        "alive_count": 4,
        "mean_step_reward": 0.12,
        "mean_step_reward_last_100": 0.11,
        "peak_rss_mb": 100.0,
        "step_time_ms": 12.0,
        "ms_per_agent_step": 0.4,
        "move_count": 8,
        "gather_count": 5,
        "move_rate": 0.2,
        "gather_rate": 0.1,
        "mean_alive_resources": 3.0,
    }
    row.update(overrides)
    return row


def test_report_schema_and_summary_table():
    runs = [
        {"seed": 42, "arm": arm, "metrics": _metric_row(learn_steps=0 if arm == "no_learning" else 2)}
        for arm in ARMS
    ]
    report = build_report(runs, seeds=[42], steps=8, environment="testing", arms=ARMS)
    assert report["schema_version"] == 1
    assert report["preregistered"]["seeds"] == list(PREREGISTERED_SEEDS)
    assert report["preregistered"]["primary_endpoint"] == "mean_step_reward"
    assert set(report["summary"]) == set(ARMS)
    table = format_summary_table(report)
    assert "weights_only" in table
    assert "no_learning" in table
    summary = aggregate_runs(runs)
    assert summary["no_learning"]["learn_steps"]["mean"] == 0.0


@pytest.mark.ml
def test_harness_smoke_all_arms_and_json(tmp_path: Path):
    report = run_harness(seeds=[42], steps=6, environment="testing", arms=ARMS, max_probes=8)
    assert [run["arm"] for run in report["runs"]] == list(ARMS)
    for run in report["runs"]:
        metrics = run["metrics"]
        assert metrics["n_decisions"] > 0
        assert metrics["uniform_entropy"] == pytest.approx(math.log(metrics["n_actions"]))
        assert 0.0 <= metrics["greedy_agreement"] <= 1.0
        assert metrics["softmax_entropy"] >= 0.0
        assert "defend" in metrics["probe_greedy_action_distribution_late"]
        assert metrics["replay_stores"] > 0
        assert metrics["peak_rss_mb"] > 0.0
        assert metrics["step_time_ms"] > 0.0
        assert "move_count" in metrics
        assert "gather_count" in metrics
        if run["arm"] == "no_learning":
            assert metrics["learn_steps"] == 0
            assert metrics["trained_agent_fraction"] == 0.0
    out = tmp_path / "learning_eval.json"
    rc = main(["--seeds", "42", "--steps", "4", "--environment", "testing", "--output", str(out)])
    assert rc == 0
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == 1
    assert loaded["arms"] == list(ARMS)


_NONDETERMINISTIC_METRIC_KEYS = frozenset({"peak_rss_mb", "wall_seconds", "step_time_ms", "ms_per_agent_step"})


def _stable_runs(report):
    stable = []
    for run in report["runs"]:
        metrics = {key: value for key, value in run["metrics"].items() if key not in _NONDETERMINISTIC_METRIC_KEYS}
        stable.append({"seed": run["seed"], "arm": run["arm"], "metrics": metrics})
    return stable


@pytest.mark.ml
def test_harness_is_deterministic_for_same_seed():
    kwargs = {"seeds": [7], "steps": 4, "environment": "testing", "arms": ["learning", "random"], "max_probes": 4}
    first = run_harness(**kwargs)
    second = run_harness(**kwargs)
    assert _stable_runs(first) == _stable_runs(second)
    assert DecisionModule.decide_action.__name__ == "decide_action"


def test_score_probes_without_alive_agents_is_missing_not_zero():
    recorder = ArmRecorder(arm="learning")
    recorder.probes = [np.zeros((1, 4), dtype=np.float32)]
    env = Mock()
    env.alive_agent_objects = []
    scored = recorder.score_probes(env)
    assert scored["n_evals"] == 0
    assert scored["defend_share"] is None


def test_missing_early_checkpoint_is_not_filled_from_late():
    recorder = ArmRecorder(arm="learning")
    recorder.probe_late = {"n_evals": 4, "defend_share": 0.5, "action_distribution": {"defend": 0.5}}
    env = Mock()
    env.agent_objects = []
    env.alive_agent_objects = []
    metrics = harness.collect_run_metrics(env, recorder, steps=8)
    assert metrics["probe_greedy_defend_share_early"] is None
    assert metrics["probe_greedy_defend_share_late"] == 0.5
    summary = aggregate_runs([{"seed": 1, "arm": "learning", "metrics": {**_metric_row(), **metrics}}])
    assert summary["learning"]["probe_greedy_defend_share_early"]["n"] == 0


def test_failed_train_on_batch_does_not_count_as_learning():
    recorder = ArmRecorder(arm="learning")
    original = harness._ORIG_TRAIN_BATCH

    def _fail(self, batch, **kwargs):
        return {"loss": 0.0}

    harness._ORIG_TRAIN_BATCH = _fail
    try:
        wrapper = Mock()
        wrapper._eval_agent_id = "a1"
        with installed_arm("learning", recorder):
            TianshouWrapper.train_on_batch(wrapper, {})
        assert recorder.learn_steps == 0
        assert recorder.trained_agents == set()
    finally:
        harness._ORIG_TRAIN_BATCH = original


def test_installed_arm_puts_back_the_real_methods(monkeypatch):
    names = ("store_experience", "train_on_batch")
    before = [getattr(TianshouWrapper, name) for name in names]
    monkeypatch.setattr(harness, "_ORIG_TRAIN_BATCH", lambda *_args, **_kwargs: {"loss": 0.0})

    with installed_arm("learning", ArmRecorder(arm="learning")):
        assert TianshouWrapper.train_on_batch is not before[1]

    assert [getattr(TianshouWrapper, name) for name in names] == before


def test_successful_train_on_batch_counts_gradient_step():
    recorder = ArmRecorder(arm="learning")
    original = harness._ORIG_TRAIN_BATCH

    def _ok(self, batch, **kwargs):
        return {"loss": 0.2, "replay_beta": 0.4}

    harness._ORIG_TRAIN_BATCH = _ok
    try:
        wrapper = Mock()
        wrapper._eval_agent_id = "a1"
        with installed_arm("learning", recorder):
            TianshouWrapper.train_on_batch(wrapper, {})
        assert recorder.learn_steps == 1
        assert recorder.trained_agents == {"a1"}
    finally:
        harness._ORIG_TRAIN_BATCH = original


def test_pooling_decision_rule_stops_when_learning_does_not_beat_control():
    analysis = {
        "learning_gain": {"mean_difference": -0.001},
        "pooled_minus_current": {"mean_difference": 0.01, "ci_low": 0.0, "ci_high": 0.02},
    }
    decision = apply_pooling_decision_rule(analysis)
    assert decision["verdict"] == "stop"


def test_pooling_decision_rule_adopts_when_interval_clears_half_gain():
    analysis = {
        "learning_gain": {"mean_difference": 0.01},
        "pooled_minus_current": {"mean_difference": -0.001, "ci_low": -0.004, "ci_high": 0.002},
    }
    decision = apply_pooling_decision_rule(analysis)
    assert decision["verdict"] == "adopt_pooling"
    assert decision["threshold"] == pytest.approx(-0.005)


def test_pooling_decision_rule_is_underpowered_when_interval_straddles_threshold():
    analysis = {
        "learning_gain": {"mean_difference": 0.01},
        "pooled_minus_current": {"mean_difference": -0.004, "ci_low": -0.008, "ci_high": 0.001},
    }
    decision = apply_pooling_decision_rule(analysis)
    assert decision["verdict"] == "underpowered"


@pytest.mark.ml
def test_pooled_arm_enables_spatial_pooling_and_records_metrics():
    report = run_harness(
        seeds=[42],
        steps=4,
        environment="testing",
        arms=["learning", POOLED_ARM],
        max_probes=4,
    )
    assert [run["arm"] for run in report["runs"]] == ["learning", POOLED_ARM]
    pooled = report["runs"][1]["metrics"]
    current = report["runs"][0]["metrics"]
    assert pooled["n_decisions"] > 0
    assert current["n_decisions"] > 0
    assert "learning_gain" in report["analysis"]
    assert "pooled_minus_current" in report["analysis"]
    assert report["analysis"]["decision"]["verdict"] == "incomplete"
    table = format_summary_table(report)
    assert POOLED_ARM in table


def test_last_window_uses_completed_steps_after_early_stop():
    recorder = ArmRecorder(arm="learning")
    recorder.rewards = [0.1, 0.2, 0.3, 0.4]
    recorder.reward_steps = [1, 2, 3, 4]
    env = Mock()
    env.agent_objects = []
    env.alive_agent_objects = []
    env.time = 4
    metrics = collect_run_metrics(env, recorder, steps=500)
    assert metrics["completed_steps"] == 4
    assert metrics["last_window_start_step"] == 1
    assert metrics["mean_step_reward_last_100"] == pytest.approx(0.25)


def test_missing_no_learning_baseline_is_incomplete():
    report = build_report(
        [
            {"seed": 42, "arm": "learning", "metrics": _metric_row(mean_step_reward=0.2)},
            {"seed": 42, "arm": POOLED_ARM, "metrics": _metric_row(mean_step_reward=0.1)},
        ],
        seeds=[42],
        steps=8,
        environment="testing",
        arms=["learning", POOLED_ARM],
    )
    assert report["analysis"]["decision"]["verdict"] == "incomplete"


def test_json_safe_replaces_nan_and_report_dump_is_strict():
    report = build_report(
        [{"seed": 42, "arm": "learning", "metrics": _metric_row()}],
        seeds=[42],
        steps=8,
        environment="testing",
        arms=["learning"],
    )
    dumped = json.dumps(json_safe(report), allow_nan=False)
    loaded = json.loads(dumped)
    assert loaded["analysis"]["learning_gain"]["ci_low"] is None
    assert current_rss_mb() > 0.0


def test_split_reward_by_choice_separates_greedy_from_exploratory():
    split = split_reward_by_choice([1.0, 3.0, 10.0, 99.0], [True, True, False, None])
    assert split["greedy_decision_rate"] == pytest.approx(2 / 3)
    assert split["mean_reward_greedy"] == pytest.approx(2.0)
    assert split["mean_reward_exploratory"] == pytest.approx(10.0)


def test_split_reward_by_choice_is_missing_not_zero_without_flags():
    assert split_reward_by_choice([1.0], [None], "_last_100") == {
        "greedy_decision_rate_last_100": None,
        "mean_reward_greedy_last_100": None,
        "mean_reward_exploratory_last_100": None,
    }


def _decide(recorder: ArmRecorder, agent_id: str, greedy: bool | None) -> None:
    module = Mock()
    module.agent_id = agent_id
    module.num_actions = 2
    module.algorithm.last_action_was_greedy = greedy
    module.algorithm._policy_q_values.return_value = np.array([0.0, 1.0])
    module._create_action_mask.return_value = np.ones(2, dtype=bool)
    module._normalize_state_for_algorithm.return_value = np.zeros((1, 2), dtype=np.float32)
    module._policy_probs.return_value = np.array([0.5, 0.5])
    recorder.record_decision(module, None, None, 1)


def test_rewards_are_credited_to_the_decision_that_earned_them():
    recorder = ArmRecorder(arm="learning")
    _decide(recorder, "a", True)
    _decide(recorder, "b", False)
    recorder.record_reward(0.2, "b")
    recorder.record_reward(0.1, "a")
    # A second reward with no new decision is an off-turn death.
    recorder.record_reward(-1.0, "a")
    assert recorder.reward_greedy == [False, True, None]
    assert recorder.reward_from_decision == [True, True, False]


def test_control_arms_split_deaths_but_have_no_greedy_flag():
    recorder = ArmRecorder(arm="weights_only")
    _decide(recorder, "a", True)
    recorder.record_reward(0.2, "a")
    recorder.record_reward(-10.0, "a")
    assert recorder.reward_greedy == [None, None]
    assert recorder.reward_from_decision == [True, False]


def test_split_reward_by_source_adds_up_to_the_mean():
    rewards = [0.2, 0.4, -10.0]
    split = split_reward_by_source(rewards, [True, True, False])
    assert split["mean_decision_reward"] == pytest.approx(0.3)
    assert split["off_turn_deaths"] == 1
    assert split["reward_from_decisions"] + split["reward_from_off_turn_deaths"] == pytest.approx(np.mean(rewards))
    assert split_reward_by_source([], [])["mean_decision_reward"] is None


def test_gather_success_counts_takes_not_choices():
    recorder = ArmRecorder(arm="learning")
    recorder.record_gather({"success": True, "details": {"amount_gathered": 3}})
    recorder.record_gather({"success": False, "details": {}})
    recorder.record_gather(None)
    env = Mock()
    env.agent_objects = []
    env.alive_agent_objects = []
    metrics = collect_run_metrics(env, recorder, steps=1)
    assert metrics["gather_success_count"] == 1
    assert metrics["gather_success_rate"] == pytest.approx(1 / 3)
    assert metrics["food_gathered"] == pytest.approx(3.0)
    assert collect_run_metrics(env, ArmRecorder(arm="learning"), steps=1)["gather_success_rate"] is None


def _dying_agent(health: float = 5.0, hunger: int = 0, in_flight: bool = False) -> Mock:
    agent = Mock(agent_id="a", _action_in_flight=in_flight, _pending_transition=None)
    resource = Mock(starvation_counter=hunger)
    resource.config.starvation_threshold = 10
    agent.get_component.side_effect = {"combat": Mock(health=health), "resource": resource}.get
    return agent


@pytest.mark.parametrize(
    "agent, cause",
    [(_dying_agent(health=0.0), "combat"), (_dying_agent(hunger=10), "starvation"), (_dying_agent(), "other")],
)
def test_deaths_are_counted_by_cause(agent, cause):
    recorder = ArmRecorder(arm="learning")
    recorder.record_death(agent)
    assert recorder.deaths == {**dict.fromkeys(DEATH_CAUSES, 0), cause: 1}


def test_off_turn_death_does_not_inherit_a_decision_that_never_stored():
    recorder = ArmRecorder(arm="learning")
    _decide(recorder, "a", True)
    recorder.record_death(_dying_agent(hunger=10))
    recorder.record_reward(-10.0, "a")
    assert recorder.reward_from_decision == [False]
    assert recorder.reward_greedy == [None]


def test_death_during_own_action_stays_credited_to_that_decision():
    recorder = ArmRecorder(arm="learning")
    _decide(recorder, "a", False)
    recorder.record_death(_dying_agent(health=0.0, in_flight=True))
    recorder.record_reward(-10.0, "a")
    assert recorder.reward_from_decision == [True]
    assert recorder.reward_greedy == [False]


@pytest.mark.parametrize("name", ["_record_food_gathered", "terminate"])
def test_installed_arm_restores_agent_hooks(name):
    original = getattr(AgentCore, name)
    with installed_arm("learning", ArmRecorder(arm="learning")):
        assert getattr(AgentCore, name) is not original
    assert getattr(AgentCore, name) is original


def test_report_pairs_learning_with_every_control():
    rewards = {"learning": 0.05, "weights_only": 0.09, "no_learning": 0.02, "random": 0.05, PRIOR_ARM: 0.08}
    runs = [
        {"seed": seed, "arm": arm, "metrics": _metric_row(mean_step_reward=value + seed / 1000)}
        for seed in (1, 2, 3)
        for arm, value in rewards.items()
    ]
    report = build_report(runs, seeds=[1, 2, 3], steps=8, environment="testing", arms=[*ARMS, PRIOR_ARM])
    pairs = {
        (pair["left_arm"], pair["right_arm"]): pair["mean_difference"]
        for pair in report["analysis"]["versus_controls"]
        if pair["metric"] == "mean_step_reward"
    }
    assert pairs[("learning", "weights_only")] == pytest.approx(-0.04)
    assert pairs[(PRIOR_ARM, "weights_only")] == pytest.approx(-0.01)
    assert pairs[(PRIOR_ARM, "learning")] == pytest.approx(0.03)
    assert len(pairs) == 7
    assert "learning - weights_only mean_step_reward: -0.0400" in format_summary_table(report)


@pytest.mark.ml
def test_decision_arms_change_only_their_own_settings():
    seen: dict[str, set[tuple[float, bool]]] = {}
    original = harness._ORIG_DECIDE

    def _spy(self, *args, **kwargs):
        seen.setdefault(harness._RECORDER.arm, set()).add(
            (self.config.prior_strength, self.config.explore_by_action_weight)
        )
        return original(self, *args, **kwargs)

    harness._ORIG_DECIDE = _spy
    try:
        report = run_harness(
            seeds=[42], steps=4, environment="testing", arms=[*DECISION_ARMS, "learning"], max_probes=4
        )
    finally:
        harness._ORIG_DECIDE = original
    assert seen == {
        "learning_uniform": {(0.0, False)},
        "no_learning_uniform": {(0.0, False)},
        PRIOR_ARM: {(PRIOR_ARM_STRENGTH, False)},
        EXPLORE_ARM: {(0.0, True)},
        BOTH_ARM: {(PRIOR_ARM_STRENGTH, True)},
        "no_learning_explore": {(0.0, True)},
        "no_learning_both": {(PRIOR_ARM_STRENGTH, True)},
        "learning_both_0.1": {(0.1, True)},
        "learning_both_0.25": {(0.25, True)},
        "no_learning_both_0.1": {(0.1, True)},
        "no_learning_both_0.25": {(0.25, True)},
        "learning": {(0.1, True)},
    }
    for run in report["runs"]:
        metrics = run["metrics"]
        assert 0.0 <= metrics["greedy_decision_rate"] <= 1.0
        assert metrics["food_gathered"] >= 0.0
        assert metrics["gather_success_count"] <= metrics["gather_count"]
        assert metrics["off_turn_deaths"] == metrics["replay_stores"] - metrics["n_decisions"]
        assert sum(metrics[f"deaths_{cause}"] for cause in DEATH_CAUSES) >= metrics["off_turn_deaths"]
        assert metrics["agents_ever_alive"] >= metrics["alive_count"]
        assert metrics["reward_from_decisions"] + metrics["reward_from_off_turn_deaths"] == pytest.approx(
            metrics["mean_step_reward"]
        )


def test_channels_arm_requires_a_channel():
    with pytest.raises(ValueError, match="needs at least one extra channel"):
        harness._config_for_arm(CHANNELS_ARM, "testing")


@pytest.mark.ml
def test_channels_arm_adds_channels_to_the_default_set_only_for_its_own_arm():
    defaults = list(DEFAULT_OBSERVATION_CHANNELS)
    config = harness._config_for_arm(CHANNELS_ARM, "testing", ["DAMAGE_HEAT"])
    assert config.observation.channels == [*defaults, "DAMAGE_HEAT"]
    learning = harness._config_for_arm("learning", "testing", ["DAMAGE_HEAT"])
    assert learning.observation is None or learning.observation.channels in (None, defaults)
    report = run_harness(
        seeds=[42], steps=4, environment="testing", arms=[CHANNELS_ARM], max_probes=4, extra_channels=["DAMAGE_HEAT"]
    )
    assert report["extra_channels"] == ["DAMAGE_HEAT"]
    assert report["runs"][0]["metrics"]["replay_stores"] > 0


def test_trained_arms_are_paired_with_their_untrained_twins():
    runs = [
        {"seed": seed, "arm": arm, "metrics": _metric_row(mean_step_reward=value + seed / 1000)}
        for seed in (1, 2, 3)
        for arm, value in {EXPLORE_ARM: 0.09, BOTH_ARM: 0.10, "no_learning_explore": 0.05, "no_learning_both": 0.08}.items()
    ]
    pairs = {
        (pair["left_arm"], pair["right_arm"]): pair["mean_difference"]
        for pair in harness.analyze_learning_report({"runs": runs})["versus_controls"]
        if pair["metric"] == "mean_step_reward"
    }
    assert pairs == {
        (EXPLORE_ARM, "no_learning_explore"): pytest.approx(0.04),
        (BOTH_ARM, "no_learning_both"): pytest.approx(0.02),
    }
