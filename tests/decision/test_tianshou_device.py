"""Tianshou policies honour the configured simulation device."""

from __future__ import annotations

from unittest.mock import Mock, patch

import pytest
import torch

from farm.config import SimulationConfig
from farm.config.config import DeviceConfig
from farm.core import device_utils
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.decision.config import DecisionConfig
from farm.core.decision.decision import DecisionModule
from farm.core.environment import Environment

pytest.importorskip("tianshou")


@pytest.fixture(autouse=True)
def reset_global_device_manager():
    device_utils._global_device_manager = None
    yield
    device_utils._global_device_manager = None


def _learning_agent(config: SimulationConfig):
    config.database.use_in_memory_db = True
    environment = Environment(
        width=12,
        height=12,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
    )
    services = AgentServices(
        spatial_service=environment.spatial_service,
        time_service=getattr(environment, "time_service", None),
        metrics_service=getattr(environment, "metrics_service", None),
        logging_service=getattr(environment, "logging_service", None),
        validation_service=getattr(environment, "validation_service", None),
        lifecycle_service=getattr(environment, "lifecycle_service", None),
    )
    agent_config = AgentComponentConfig.from_simulation_config(config)
    agent = AgentFactory(services).create_learning_agent(
        "learner",
        (3.0, 3.0),
        config=agent_config,
        environment=environment,
    )
    return agent


def _policy_device(agent) -> str:
    algorithm = agent.behavior.decision_module.algorithm
    return str(algorithm.algorithm_config["device"])


def test_from_simulation_config_copies_device_preference():
    config = SimulationConfig()
    config.device = DeviceConfig(device_preference="cpu", cpu_threads=1)

    projected = AgentComponentConfig.from_simulation_config(config)

    assert projected.device_preference == "cpu"
    assert not hasattr(projected, "cpu_threads")


def test_default_cpu_run_builds_policy_on_cpu():
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.device.device_preference = "cpu"
    config.seed = 11

    agent = _learning_agent(config)

    assert agent.device.type == "cpu"
    assert _policy_device(agent) == "cpu"
    policy = agent.behavior.decision_module.algorithm.policy
    param_device = next(policy.model.parameters()).device
    assert param_device.type == "cpu"


def test_mocked_cuda_preference_builds_policy_on_cuda():
    """Issue #1066: SimulationConfig CUDA preference places the policy on CUDA.

    The host has no GPU, so CUDA availability and device placement are mocked.
    The wrapper must still receive the resolved CUDA device and move the policy
    onto it.
    """
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.device.device_preference = "cuda"
    config.device.device_fallback = False
    config.seed = 11

    moved_to: list[str] = []
    real_module_to = torch.nn.Module.to
    real_tensor = torch.tensor

    def fake_is_available():
        return True

    def fake_device_count():
        return 1

    def fake_tensor(*args, **kwargs):
        device = kwargs.get("device")
        if device is not None and str(device).startswith("cuda"):
            kwargs = dict(kwargs)
            kwargs["device"] = "cpu"
        return real_tensor(*args, **kwargs)

    def tracking_to(module, *args, **kwargs):
        target = kwargs.get("device", args[0] if args else None)
        if target is not None:
            moved_to.append(str(target))
            if str(target).startswith("cuda"):
                return real_module_to(module, "cpu")
        return real_module_to(module, *args, **kwargs)

    class _FakeCudaProps:
        name = "mocked-cuda"
        total_memory = 1 << 30

    with (
        patch("torch.cuda.is_available", side_effect=fake_is_available),
        patch("torch.cuda.device_count", side_effect=fake_device_count),
        patch("torch.cuda.empty_cache", return_value=None),
        patch("torch.cuda.get_device_properties", return_value=_FakeCudaProps()),
        patch("torch.tensor", side_effect=fake_tensor),
        patch.object(torch.nn.Module, "to", tracking_to),
    ):
        agent = _learning_agent(config)

    assert str(agent.device).startswith("cuda")
    assert _policy_device(agent).startswith("cuda")
    assert any(device.startswith("cuda") for device in moved_to)


def test_algorithm_params_can_override_device():
    mock_agent = Mock()
    mock_agent.agent_id = "override_agent"
    mock_agent.device = torch.device("cpu")
    mock_agent.actions = [Mock(name=f"action_{i}") for i in range(4)]

    action_space = Mock()
    action_space.n = 4
    observation_space = Mock()
    observation_space.shape = (8,)

    captured = {}

    def fake_wrapper(**kwargs):
        captured.update(kwargs)
        algorithm = Mock()
        algorithm.predict_proba.return_value = [0.25, 0.25, 0.25, 0.25]
        return algorithm

    with (
        patch("farm.core.decision.decision.TIANSHOU_AVAILABLE", True),
        patch.dict(
            "farm.core.decision.decision._ALGORITHM_REGISTRY",
            {"dqn": fake_wrapper},
            clear=False,
        ),
    ):
        DecisionModule(
            mock_agent,
            action_space,
            observation_space,
            DecisionConfig(algorithm_type="dqn", algorithm_params={"device": "cpu"}),
        )

    assert captured["algorithm_config"]["device"] == "cpu"
