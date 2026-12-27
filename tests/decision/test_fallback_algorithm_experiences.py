"""Regression tests for bounded FallbackAlgorithm.experiences (#1279)."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from gymnasium import spaces

from farm.core.action import get_action_count
from farm.core.decision.config import DecisionConfig
from farm.core.decision.decision import FALLBACK_EXPERIENCE_CAP, DecisionModule

pytestmark = pytest.mark.unit

_STORE_CALLS = 3000


def _fallback_module() -> DecisionModule:
    mock_agent = Mock()
    mock_agent.agent_id = "fallback_experiences_agent"
    mock_env = Mock()
    mock_env.action_space = spaces.Discrete(get_action_count())
    mock_agent.environment = mock_env
    observation_space = spaces.Box(low=-1, high=1, shape=(8,), dtype=np.float32)
    return DecisionModule(
        mock_agent,
        mock_env.action_space,
        observation_space,
        DecisionConfig(algorithm_type="fallback"),
    )


def test_fallback_store_experience_is_bounded_after_repeated_calls():
    """Repeated store_experience() calls must not grow experiences without a cap."""
    module = _fallback_module()
    algorithm = module.algorithm
    assert algorithm is not None
    assert len(algorithm.experiences) == 0

    state = np.zeros(8, dtype=np.float32)
    for step in range(_STORE_CALLS):
        algorithm.store_experience(
            state=state,
            action=0,
            reward=0.0,
            next_state=state,
            done=False,
            step=step,
        )

    assert len(algorithm.experiences) == FALLBACK_EXPERIENCE_CAP
    assert len(algorithm.experiences) < _STORE_CALLS
    assert algorithm.experiences[0]["step"] == _STORE_CALLS - FALLBACK_EXPERIENCE_CAP
    assert algorithm.experiences[-1]["step"] == _STORE_CALLS - 1

    algorithm.store_experience(
        state=state,
        action=1,
        reward=1.0,
        next_state=state,
        done=True,
        step=_STORE_CALLS,
    )
    assert len(algorithm.experiences) == FALLBACK_EXPERIENCE_CAP
    assert algorithm.experiences[-1]["step"] == _STORE_CALLS


def test_fallback_decision_module_update_keeps_experiences_bounded():
    """The live DecisionModule.update path must also leave fallback experiences bounded."""
    module = _fallback_module()
    state = torch.zeros(8, dtype=torch.float32)

    for _ in range(_STORE_CALLS):
        module.update(state=state, action=0, reward=0.0, next_state=state, done=False, log_action=False)

    assert module.algorithm is not None
    assert len(module.algorithm.experiences) == FALLBACK_EXPERIENCE_CAP
    assert len(module.algorithm.experiences) < _STORE_CALLS
