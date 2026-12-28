"""Wiring tests for the previously-latent Tier 1 chromosome genes.

Each test exercises one of the four follow-up wiring changes and asserts the
gene actually controls a runtime artifact rather than just being declared on
``DecisionConfig``.
"""

from __future__ import annotations

import unittest
import warnings
from unittest.mock import Mock, patch

import gymnasium
import numpy as np

from farm.config import SimulationConfig
from farm.core.agent.config.component_configs import AgentComponentConfig
from farm.core.decision.config import DecisionConfig
from farm.core.decision.decision import DecisionModule, TIANSHOU_AVAILABLE


class _FakeAgent:
    """Minimal stand-in accepted by :class:`DecisionModule`."""

    def __init__(self, agent_id: str = "test_agent") -> None:
        self.agent_id = agent_id


def _make_module(config: DecisionConfig) -> DecisionModule:
    return DecisionModule(
        agent=_FakeAgent(),
        action_space=gymnasium.spaces.Discrete(4),
        observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(8,)),
        config=config,
    )


class TestDQNConfigurationWarnings(unittest.TestCase):
    def test_default_dqn_warns_and_does_not_pass_n_step(self):
        with patch("farm.core.decision.decision.TIANSHOU_AVAILABLE", True), patch.dict(
            "farm.core.decision.decision._ALGORITHM_REGISTRY", {"dqn": Mock()}
        ) as registry:
            with self.assertWarnsRegex(RuntimeWarning, "ignores tau.*target_update_freq"):
                _make_module(DecisionConfig(algorithm_type="dqn"))
            algorithm_config = registry["dqn"].call_args.kwargs["algorithm_config"]
            self.assertNotIn("n_step", algorithm_config)

    def test_fallback_does_not_warn_about_tau(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _make_module(DecisionConfig(algorithm_type="fallback", tau=0.2))
        self.assertFalse(any("ignores tau" in str(w.message) for w in caught))


@unittest.skipUnless(TIANSHOU_AVAILABLE, "Tianshou required for DQN target-update wiring tests")
class TestTargetUpdateFreqWiring(unittest.TestCase):
    """`DecisionConfig.target_update_freq` must reach the live DQN policy."""

    def _read_freq(self, module: DecisionModule) -> int:
        # Tianshou stores target_update_freq on _freq (versioned attr name).
        policy = module.algorithm.policy
        for attr in ("_freq", "target_update_freq"):
            if hasattr(policy, attr):
                return int(getattr(policy, attr))
        raise AssertionError(
            f"Could not locate target_update_freq on {type(policy).__name__}"
        )

    def test_default_target_update_freq_propagates(self):
        cfg = DecisionConfig(algorithm_type="dqn")
        module = _make_module(cfg)
        self.assertEqual(self._read_freq(module), int(cfg.target_update_freq))

    def test_overridden_target_update_freq_propagates(self):
        cfg = DecisionConfig(algorithm_type="dqn", target_update_freq=250)
        module = _make_module(cfg)
        self.assertEqual(self._read_freq(module), 250)

    def test_distinct_values_yield_distinct_policies(self):
        m1 = _make_module(DecisionConfig(algorithm_type="dqn", target_update_freq=50))
        m2 = _make_module(DecisionConfig(algorithm_type="dqn", target_update_freq=750))
        self.assertNotEqual(self._read_freq(m1), self._read_freq(m2))

    def test_tau_warns_and_dqn_uses_hard_updates(self):
        cfg = DecisionConfig(algorithm_type="dqn", tau=0.2, target_update_freq=250)
        with self.assertWarnsRegex(RuntimeWarning, "ignores tau.*target_update_freq"):
            module = _make_module(cfg)
        self.assertEqual(self._read_freq(module), 250)
        self.assertEqual(module.algorithm.algorithm_config["n_step"], 1)

    def test_custom_n_step_is_still_forced_to_one(self):
        cfg = DecisionConfig(algorithm_type="dqn", algorithm_params={"n_step": 3})
        module = _make_module(cfg)
        self.assertEqual(module.algorithm.algorithm_config["n_step"], 1)


class TestEnsembleSizeWiring(unittest.TestCase):
    """`DecisionConfig.ensemble_size` must control RandomForest n_estimators."""

    def test_random_forest_uses_ensemble_size(self):
        cfg = DecisionConfig(algorithm_type="random_forest", ensemble_size=7, seed=0)
        module = _make_module(cfg)
        self.assertEqual(type(module.algorithm).__name__, "RandomForestActionSelector")
        self.assertEqual(module.algorithm.model.n_estimators, 7)

    def test_random_forest_ensemble_size_is_evolvable(self):
        m1 = _make_module(DecisionConfig(algorithm_type="random_forest", ensemble_size=5, seed=0))
        m2 = _make_module(DecisionConfig(algorithm_type="random_forest", ensemble_size=12, seed=0))
        self.assertEqual(m1.algorithm.model.n_estimators, 5)
        self.assertEqual(m2.algorithm.model.n_estimators, 12)

    def test_explicit_algorithm_params_n_estimators_wins_over_ensemble_size(self):
        cfg = DecisionConfig(
            algorithm_type="random_forest",
            ensemble_size=10,
            algorithm_params={"n_estimators": 3},
            seed=0,
        )
        module = _make_module(cfg)
        self.assertEqual(module.algorithm.model.n_estimators, 3)

    def test_naive_bayes_does_not_get_n_estimators(self):
        # naive_bayes is reachable through the new traditional-ML route but
        # is not in the ensemble whitelist, so n_estimators must NOT be
        # injected into its constructor.
        cfg = DecisionConfig(algorithm_type="naive_bayes", ensemble_size=99)
        module = _make_module(cfg)
        self.assertEqual(type(module.algorithm).__name__, "NaiveBayesActionSelector")
        self.assertFalse(hasattr(module.algorithm.model, "n_estimators"))


@unittest.skipUnless(TIANSHOU_AVAILABLE, "Tianshou required for DQN epsilon-greedy wiring tests")
class TestEpsilonGreedyWiring(unittest.TestCase):
    """`DecisionConfig.epsilon_*` must drive the live Tianshou DQN policy."""

    def test_initial_eps_matches_epsilon_start(self):
        cfg = DecisionConfig(
            algorithm_type="dqn",
            epsilon_start=0.7,
            epsilon_min=0.05,
            epsilon_decay=0.99,
        )
        module = _make_module(cfg)
        # Before any action selection, ``policy.eps`` should reflect
        # ``epsilon_start``; previously it stayed at the Tianshou default 0.0.
        self.assertAlmostEqual(float(module.algorithm.policy.eps), 0.7, places=5)

    def test_eps_decays_per_action_call(self):
        cfg = DecisionConfig(
            algorithm_type="dqn",
            epsilon_start=0.7,
            epsilon_min=0.05,
            epsilon_decay=0.5,
        )
        module = _make_module(cfg)
        algo = module.algorithm

        import numpy as np

        state = np.zeros((1, 8), dtype=np.float32)
        mask = np.ones(4, dtype=bool)

        algo.select_action_with_mask(state, mask)
        first = float(algo.policy.eps)
        algo.select_action_with_mask(state, mask)
        second = float(algo.policy.eps)

        self.assertAlmostEqual(first, 0.7 * 0.5, places=5)
        self.assertAlmostEqual(second, 0.7 * 0.5 * 0.5, places=5)

    def test_first_action_uses_epsilon_start_before_decay(self):
        cfg = DecisionConfig(
            algorithm_type="dqn",
            epsilon_start=0.7,
            epsilon_min=0.05,
            epsilon_decay=0.5,
        )
        module = _make_module(cfg)
        algo = module.algorithm

        import numpy as np
        import torch

        # After the 2026-05-22 decision-path fix, ``select_action_with_mask``
        # reads Q-values through ``policy.model(state_tensor)`` for DQN
        # rather than calling the policy directly. The spy therefore exposes
        # a callable ``model`` that returns a length-``num_actions`` tensor
        # and records the epsilon value it observed at call time.
        class _EpsilonSpyPolicy:
            def __init__(self, num_actions: int):
                self.eps = 0.0
                self.eps_seen: list[float] = []
                self._num_actions = num_actions

            def set_eps(self, value: float) -> None:
                self.eps = float(value)

            def _record(self) -> None:
                self.eps_seen.append(float(self.eps))

            class _Model:
                def __init__(self, outer):
                    self._outer = outer

                def __call__(self, state_tensor):
                    self._outer._record()
                    return torch.zeros((1, self._outer._num_actions))

            @property
            def model(self):
                return self._Model(self)

        spy = _EpsilonSpyPolicy(algo.num_actions)
        algo.policy = spy
        algo._apply_eps_to_policy(initial=True)

        state = np.zeros((1, 8), dtype=np.float32)
        mask = np.ones(4, dtype=bool)

        # Force the greedy branch: exploration steps never evaluate the model.
        with patch("numpy.random.random", return_value=1.0):
            algo.select_action_with_mask(state, mask)

        self.assertEqual(len(spy.eps_seen), 1)
        self.assertAlmostEqual(spy.eps_seen[0], 0.7, places=5)
        self.assertAlmostEqual(float(spy.eps), 0.35, places=5)

    def test_eps_floor_at_epsilon_min(self):
        cfg = DecisionConfig(
            algorithm_type="dqn",
            epsilon_start=0.2,
            epsilon_min=0.1,
            epsilon_decay=0.5,
        )
        module = _make_module(cfg)
        algo = module.algorithm

        import numpy as np

        state = np.zeros((1, 8), dtype=np.float32)
        mask = np.ones(4, dtype=bool)
        for _ in range(20):
            algo.select_action_with_mask(state, mask)

        self.assertAlmostEqual(float(algo.policy.eps), 0.1, places=5)

    def test_eval_mode_uses_eps_test(self):
        cfg = DecisionConfig(
            algorithm_type="dqn",
            epsilon_start=0.9,
            epsilon_min=0.02,
        )
        module = _make_module(cfg)
        module.algorithm.set_train_mode(False)
        self.assertAlmostEqual(float(module.algorithm.policy.eps), 0.02, places=5)

    def test_q_failure_propagates_without_decaying_eps(self):
        """A failed Q evaluation must not advance epsilon."""
        cfg = DecisionConfig(
            algorithm_type="dqn",
            epsilon_start=1.0,
            epsilon_min=0.1,
            epsilon_decay=0.5,
        )
        module = _make_module(cfg)

        import numpy as np

        state = np.zeros(8, dtype=np.float32)
        action_weights = np.ones(4, dtype=np.float64) / 4.0

        eps_before = float(module.algorithm.policy.eps)
        with (
            patch("numpy.random.random", return_value=1.0),  # greedy branch
            patch.object(module.algorithm, "_policy_q_values", side_effect=RuntimeError("boom")),
            self.assertRaises(RuntimeError),
        ):
            module.decide_action(state, action_weights=action_weights)

        self.assertAlmostEqual(float(module.algorithm.policy.eps), eps_before, places=5)

    def test_weighted_decision_q_values_see_initial_eps(self):
        cfg = DecisionConfig(
            algorithm_type="dqn",
            epsilon_start=0.8,
            epsilon_min=0.1,
            epsilon_decay=0.5,
        )
        module = _make_module(cfg)

        import numpy as np

        observed_eps: list[float] = []

        def _q_values(_state):
            observed_eps.append(float(module.algorithm.policy.eps))
            return np.zeros(4, dtype=np.float64)

        state = np.zeros(8, dtype=np.float32)
        action_weights = np.ones(4, dtype=np.float64) / 4.0
        with (
            patch("numpy.random.random", return_value=1.0),  # greedy branch
            patch.object(module.algorithm, "_policy_q_values", side_effect=_q_values),
        ):
            module.decide_action(state, action_weights=action_weights)

        self.assertEqual(len(observed_eps), 1)
        self.assertAlmostEqual(observed_eps[0], 0.8, places=5)
        self.assertAlmostEqual(float(module.algorithm.policy.eps), 0.4, places=5)

    def test_exploration_skips_q_evaluation(self):
        """Exploration steps must not pay for a forward pass they discard."""
        import numpy as np

        module = _make_module(DecisionConfig(epsilon_start=1, epsilon_min=0, epsilon_decay=0.5))
        with (
            patch("numpy.random.random", return_value=0.0),  # exploration branch
            patch.object(module.algorithm, "_policy_q_values") as q_values,
        ):
            action = module.decide_action(np.zeros(8, dtype=np.float32), [3, 1])

        q_values.assert_not_called()
        self.assertIn(action, (0, 1))
        self.assertAlmostEqual(float(module.algorithm.policy.eps), 0.5, places=5)

    def test_all_false_mask_skips_q_evaluation(self):
        """An all-false mask returns 0 without evaluating the Q-network."""
        module = _make_module(DecisionConfig(epsilon_start=1, epsilon_min=0, epsilon_decay=0.5))
        algo = module.algorithm
        mask = np.zeros(algo.num_actions, dtype=bool)
        with patch.object(algo, "_policy_q_values") as q_values:
            action = algo.select_action_with_mask(np.zeros(8, dtype=np.float32), mask)

        q_values.assert_not_called()
        self.assertEqual(action, 0)
        self.assertAlmostEqual(float(algo.policy.eps), 0.5, places=5)

    def test_lazy_q_evaluation_matches_eager_selection(self):
        """Skipping the forward must not change actions or the NumPy RNG stream."""
        import numpy as np

        epsilon_start, epsilon_min, decay = 1.0, 0.05, 0.98
        module = _make_module(
            DecisionConfig(epsilon_start=epsilon_start, epsilon_min=epsilon_min, epsilon_decay=decay)
        )
        algo = module.algorithm
        inputs = np.random.default_rng(7)
        states = inputs.normal(size=(300, 8)).astype(np.float32)
        masks = inputs.random((300, algo.num_actions)) < 0.7
        masks[0] = False  # no enabled action: neither branch may draw

        # Reference: evaluate Q-values on every step, then roll for exploration.
        np.random.seed(42)
        expected = []
        epsilon = epsilon_start
        for state, mask in zip(states, masks):
            q_values = algo._policy_q_values(state)
            valid = np.flatnonzero(mask)
            if valid.size == 0:
                expected.append(0)
            elif np.random.random() < epsilon:
                expected.append(int(np.random.choice(valid)))
            else:
                expected.append(int(np.argmax(np.where(mask, q_values, -np.inf))))
            epsilon = max(epsilon_min, epsilon * decay)
        expected_next_draw = np.random.random()

        np.random.seed(42)
        with patch.object(algo, "_policy_q_values", wraps=algo._policy_q_values) as q_values:
            actual = [algo.select_action_with_mask(state, mask) for state, mask in zip(states, masks)]

        self.assertEqual(actual, expected)
        self.assertEqual(np.random.random(), expected_next_draw)
        self.assertGreater(q_values.call_count, 0)
        self.assertLess(q_values.call_count, len(states))

    def test_live_greedy_mask_and_optional_prior(self):
        import numpy as np

        module = _make_module(DecisionConfig(epsilon_start=0, epsilon_min=0))
        state = np.zeros(8, dtype=np.float32)
        weights = np.array([1.0, 0.01, 0.01, 0.01])
        with patch.object(module.algorithm, "_policy_q_values", return_value=np.array([0.0, 1.0, 3.0, 2.0])):
            self.assertEqual(module.decide_action(state, action_weights=weights), 2)
            self.assertEqual(module.decide_action(state, [3, 1], weights), 0)
            module.config.prior_strength = 1.0
            self.assertEqual(module.decide_action(state, action_weights=weights), 0)
            self.assertEqual(module.decide_action(state, [3, 1], weights), 0)

    def test_live_epsilon_decay_changes_action_mix(self):
        import numpy as np

        state = np.zeros(8, dtype=np.float32)
        counts = []
        for decay in (0.5, 1.0):
            module = _make_module(DecisionConfig(epsilon_start=1, epsilon_min=0, epsilon_decay=decay))
            np.random.seed(42)
            with patch.object(module.algorithm, "_policy_q_values", return_value=np.array([0.0, 1.0, 3.0, 2.0])):
                actions = [module.decide_action(state, [3, 2]) for _ in range(200)]
            counts.append(actions.count(1))
        self.assertGreater(counts[0], 190)
        self.assertLess(counts[1], 130)

    def test_exploration_is_uniform_over_enabled_actions_even_with_prior(self):
        import numpy as np

        module = _make_module(DecisionConfig(
            epsilon_start=1, epsilon_min=1, epsilon_decay=1, prior_strength=10, explore_by_action_weight=False
        ))
        np.random.seed(42)
        with patch.object(module.algorithm, "_policy_q_values", return_value=np.array([0.0, 1.0, 3.0, 2.0])):
            actions = [
                module.decide_action(np.zeros(8), [3, 1], np.array([0.0, 1.0, 0.0, 0.0]))
                for _ in range(500)
            ]
        self.assertGreater(actions.count(0), 200)
        self.assertGreater(actions.count(1), 200)

    def test_default_learner_uses_a_light_prior_and_weighted_exploration(self):
        for config in (
            DecisionConfig(),
            AgentComponentConfig.from_simulation_config(SimulationConfig()).decision,
            AgentComponentConfig.from_simulation_config(SimulationConfig.from_centralized_config()).decision,
        ):
            self.assertEqual(config.prior_strength, 0.1)
            self.assertIs(config.explore_by_action_weight, True)

        # A light prior settles near-ties but does not override a clear preference.
        module = _make_module(DecisionConfig(epsilon_start=0, epsilon_min=0))
        weights = np.array([0.7, 0.1, 0.1, 0.1])
        with patch.object(module.algorithm, "_policy_q_values", return_value=np.array([1.0, 1.05, 0.0, 0.0])):
            self.assertEqual(module.decide_action(np.zeros(8), action_weights=weights), 0)
        with patch.object(module.algorithm, "_policy_q_values", return_value=np.array([1.0, 1.5, 0.0, 0.0])):
            self.assertEqual(module.decide_action(np.zeros(8), action_weights=weights), 1)

    def test_learning_config_can_restore_q_alone_with_uniform_exploration(self):
        config = SimulationConfig()
        config.learning.prior_strength = 0.0
        config.learning.explore_by_action_weight = False
        projected = AgentComponentConfig.from_simulation_config(config).decision
        self.assertEqual(projected.prior_strength, 0.0)
        self.assertIs(projected.explore_by_action_weight, False)
        restored = SimulationConfig.from_dict(config.to_dict())
        self.assertEqual(restored.learning.prior_strength, 0.0)
        self.assertIs(restored.learning.explore_by_action_weight, False)

    def test_weighted_exploration_follows_weights_within_the_mask(self):
        import numpy as np

        module = _make_module(DecisionConfig(
            epsilon_start=1, epsilon_min=1, epsilon_decay=1, explore_by_action_weight=True
        ))
        weights = np.array([0.6, 0.3, 0.0, 0.1])
        np.random.seed(42)
        full = [module.decide_action(np.zeros(8), action_weights=weights) for _ in range(2000)]
        for action, share in enumerate(weights):
            self.assertAlmostEqual(full.count(action) / 2000, share, delta=0.04)
        # Actions 3 and 1 keep their 1:3 ratio once the rest are masked out.
        masked = [module.decide_action(np.zeros(8), [3, 1], weights) for _ in range(2000)]
        self.assertAlmostEqual(masked.count(0) / 2000, 0.25, delta=0.04)
        self.assertFalse(module.algorithm.last_action_was_greedy)

    def test_weighted_exploration_falls_back_to_uniform_without_usable_weights(self):
        import numpy as np

        module = _make_module(DecisionConfig(
            epsilon_start=1, epsilon_min=1, epsilon_decay=1, explore_by_action_weight=True
        ))
        np.random.seed(42)
        for weights in (None, np.array([1.0, 0.0, 0.0, 0.0])):
            actions = [module.decide_action(np.zeros(8), [3, 1], weights) for _ in range(500)]
            self.assertGreater(actions.count(0), 200)
            self.assertGreater(actions.count(1), 200)
        with self.assertRaisesRegex(ValueError, "finite non-negative"):
            module.decide_action(np.zeros(8), action_weights=np.array([1.0, -1.0, 0.0, 0.0]))

    def test_weighted_exploration_leaves_greedy_steps_alone(self):
        import numpy as np

        module = _make_module(DecisionConfig(epsilon_start=0, epsilon_min=0, explore_by_action_weight=True))
        with patch.object(module.algorithm, "_policy_q_values", return_value=np.array([0.0, 1.0, 3.0, 2.0])):
            action = module.decide_action(np.zeros(8), action_weights=np.array([1.0, 0.0, 0.0, 0.0]))
        self.assertEqual(action, 2)
        self.assertTrue(module.algorithm.last_action_was_greedy)

    def test_evaluation_uses_test_epsilon_without_decay(self):
        import numpy as np

        module = _make_module(DecisionConfig(epsilon_start=0.8, epsilon_min=0, epsilon_decay=0.5))
        module.algorithm.set_train_mode(False)
        with patch.object(module.algorithm, "_policy_q_values", return_value=np.array([0.0, 1.0, 3.0, 2.0])):
            self.assertTrue(all(module.decide_action(np.zeros(8)) == 2 for _ in range(10)))
        self.assertEqual(module.algorithm._eps_current, 0.8)
        module.algorithm._eps_test = 1.0
        with patch.object(module.algorithm, "_policy_q_values", return_value=np.array([0.0, 1.0, 3.0, 2.0])):
            np.random.seed(42)
            actions = [module.decide_action(np.zeros(8), [3, 1]) for _ in range(200)]
        self.assertGreater(actions.count(0), 70)
        self.assertGreater(actions.count(1), 70)
        self.assertEqual(module.algorithm._eps_current, 0.8)


@unittest.skipUnless(TIANSHOU_AVAILABLE, "Tianshou required for DQN hidden-size wiring tests")
class TestDqnHiddenSizeWiring(unittest.TestCase):
    """`DecisionConfig.dqn_hidden_size` must control the Q-network width."""

    def _hidden_widths(self, module: DecisionModule):
        import torch.nn as nn

        layers = list(module.algorithm.policy.model.q_layers)
        widths = []
        for layer in layers:
            if isinstance(layer, nn.Linear):
                widths.append((layer.in_features, layer.out_features))
        return widths

    def test_hidden_size_changes_layer_widths(self):
        m_small = _make_module(DecisionConfig(algorithm_type="dqn", dqn_hidden_size=16))
        m_large = _make_module(DecisionConfig(algorithm_type="dqn", dqn_hidden_size=64))
        widths_small = self._hidden_widths(m_small)
        widths_large = self._hidden_widths(m_large)
        self.assertNotEqual(widths_small, widths_large)
        # The narrowest hidden width should equal ``dqn_hidden_size`` (last
        # FC layer's input dimension before the action head).
        last_in_small = widths_small[-1][0]
        last_in_large = widths_large[-1][0]
        self.assertEqual(last_in_small, 16)
        self.assertEqual(last_in_large, 64)


class TestReplayBufferWiring(unittest.TestCase):
    """YAML ``learning.memory_size`` / ``batch_size`` must reach the Tianshou
    DQN replay buffer (previously they were silently dropped)."""

    def test_yaml_memory_size_drives_rl_buffer_size(self):
        from farm.config import SimulationConfig
        from farm.core.agent.config.component_configs import AgentComponentConfig

        cfg = SimulationConfig.from_centralized_config(environment="development")
        cfg.learning.memory_size = 1234
        cfg.learning.batch_size = 17
        decision_cfg = AgentComponentConfig.from_simulation_config(cfg).decision
        self.assertEqual(decision_cfg.rl_buffer_size, 1234)
        self.assertEqual(decision_cfg.rl_batch_size, 17)
        # Legacy fields still receive the value too, for the legacy DQN module.
        self.assertEqual(decision_cfg.memory_size, 1234)
        self.assertEqual(decision_cfg.batch_size, 17)


if __name__ == "__main__":
    unittest.main()
