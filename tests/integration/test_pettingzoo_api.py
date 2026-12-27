"""PettingZoo API compliance for the AgentFarm AEC adapter.

``tests/conftest.py`` auto-marks ``tests/integration/**`` as ``integration``,
so PR CI runs this module through an explicit ``tests.yml`` step.
"""

from __future__ import annotations

import warnings

from pettingzoo.test import api_test

from farm.core.pettingzoo_adapter import make_pettingzoo_environment, make_small_simulation_config


def test_pettingzoo_api_test_passes_on_adapter():
    config = make_small_simulation_config(seed=42, max_steps=50, environment_name="development")
    env = make_pettingzoo_environment(config, seed=42, num_agents=3, max_steps=50)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            api_test(env, num_cycles=50)
    finally:
        env.close()
