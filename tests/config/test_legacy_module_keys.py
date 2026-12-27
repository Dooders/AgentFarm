"""Tests for live module config fields and warn-and-ignore legacy keys."""

import json
from pathlib import Path
from unittest.mock import patch

import yaml

from farm.config.config import (
    LIVE_MODULE_CONFIG_FIELDS,
    ModuleConfig,
    SimulationConfig,
)
from farm.core.decision.config import DecisionConfig


REPO_ROOT = Path(__file__).resolve().parents[2]


def _legacy_warning_keys(mock_warning) -> list[str]:
    keys: list[str] = []
    for call in mock_warning.call_args_list:
        if call.args and call.args[0] == "Ignoring unused legacy module config keys":
            keys.extend(call.kwargs.get("keys", []))
    return keys


def test_module_config_exposes_only_live_sharing_fields():
    assert set(ModuleConfig.__dataclass_fields__) == set(LIVE_MODULE_CONFIG_FIELDS)
    config = ModuleConfig()
    assert config.share_range == 30.0
    assert config.share_amount == 2
    assert config.min_keep_resources == 5


def test_default_yaml_loads_without_legacy_module_warnings():
    with patch("farm.config.config.logger.warning") as mock_warning:
        config = SimulationConfig.from_yaml(str(REPO_ROOT / "farm/config/default.yaml"))

    assert _legacy_warning_keys(mock_warning) == []
    assert config.modules.share_range == 30.0
    assert config.modules.share_amount == 2
    assert config.modules.min_keep_resources == 5
    assert config.combat.attack_kill_reward == 5.0
    assert config.curriculum.curriculum_phases == []
    assert DecisionConfig().curriculum_phases == []


def test_default_json_and_ant_colony_preset_load_cleanly():
    with patch("farm.config.config.logger.warning") as mock_warning:
        default_json = SimulationConfig.from_dict(
            json.loads((REPO_ROOT / "default_config.json").read_text())
        )
        ant_colony = SimulationConfig.from_dict(
            json.loads((REPO_ROOT / "ant_colony_preset.json").read_text())
        )

    assert _legacy_warning_keys(mock_warning) == []
    assert default_json.modules.share_range == 30.0
    assert ant_colony.modules.share_range == 15.0
    assert ant_colony.combat.attack_kill_reward == 3.0
    assert ant_colony.combat.attack_range == 10.0


def test_legacy_flat_yaml_warns_and_ignores_removed_module_keys(tmp_path):
    legacy = {
        "width": 40,
        "share_range": 12.0,
        "share_amount": 4,
        "min_keep_resources": 7,
        "move_learning_rate": 0.01,
        "gather_success_reward": 0.9,
        "share_altruism_factor": 1.5,
        "attack_defense_boost": 3.0,
        "attack_kill_reward": 6.0,
    }
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(legacy), encoding="utf-8")

    with patch("farm.config.config.logger.warning") as mock_warning:
        config = SimulationConfig.from_yaml(str(path))

    warned = set(_legacy_warning_keys(mock_warning))
    assert warned == {
        "move_learning_rate",
        "gather_success_reward",
        "share_altruism_factor",
        "attack_defense_boost",
    }
    assert config.environment.width == 40
    assert config.modules.share_range == 12.0
    assert config.modules.share_amount == 4
    assert config.modules.min_keep_resources == 7
    assert config.combat.attack_kill_reward == 6.0
    assert not hasattr(config.modules, "move_learning_rate")


def test_legacy_nested_and_dotted_module_keys_warn_and_ignore():
    nested = {
        "modules": {
            "share_range": 9.0,
            "share_amount": 3,
            "min_keep_resources": 4,
            "move_learning_rate": 0.02,
            "gather_dqn_hidden_size": 128,
        }
    }
    dotted = {
        "modules.share_range": 11.0,
        "modules.share_amount": 5,
        "modules.min_keep_resources": 6,
        "modules.attack_learning_rate": 0.05,
        "modules.attack_range": 8.0,
        "combat.attack_range": 14.0,
    }

    with patch("farm.config.config.logger.warning") as mock_warning:
        nested_config = SimulationConfig.from_dict(nested)
        dotted_config = SimulationConfig.from_dict(dotted)

    warned = set(_legacy_warning_keys(mock_warning))
    assert "move_learning_rate" in warned
    assert "gather_dqn_hidden_size" in warned
    assert "attack_learning_rate" in warned
    assert "attack_range" in warned
    assert nested_config.modules.share_range == 9.0
    assert dotted_config.modules.share_amount == 5
    assert dotted_config.combat.attack_range == 14.0
    assert not hasattr(nested_config.modules, "move_learning_rate")


def test_legacy_keys_do_not_raise():
    with patch("farm.config.config.logger.warning"):
        config = SimulationConfig.from_dict({"move_memory_size": 123, "share_range": 18.0})
    assert config.modules.share_range == 18.0
