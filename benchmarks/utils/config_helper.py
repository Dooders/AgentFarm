"""
Configuration helper utilities for benchmarks.
"""

from typing import Any, Dict, Optional, Tuple

from farm.config import SimulationConfig

# Flat SimulationConfig keys that actually live on nested sub-configs.
_NESTED_CONFIG_ATTRS: Dict[str, Tuple[str, str]] = {
    "width": ("environment", "width"),
    "height": ("environment", "height"),
    "system_agents": ("population", "system_agents"),
    "independent_agents": ("population", "independent_agents"),
    "control_agents": ("population", "control_agents"),
    "initial_resources": ("resources", "initial_resources"),
    "use_in_memory_db": ("database", "use_in_memory_db"),
    "persist_db_on_completion": ("database", "persist_db_on_completion"),
}


def _set_config_value(config: SimulationConfig, key: str, value: Any) -> None:
    """Set a top-level or nested SimulationConfig field when it exists."""
    nested = _NESTED_CONFIG_ATTRS.get(key)
    if nested is not None:
        section_name, attr_name = nested
        setattr(getattr(config, section_name), attr_name, value)
        return
    if hasattr(config, key):
        setattr(config, key, value)


def configure_for_performance_with_persistence(
    config: Optional[SimulationConfig] = None,
) -> SimulationConfig:
    """
    Configure a simulation for optimal performance while maintaining data persistence.

    This configuration uses an in-memory database with persistence enabled,
    which provides a good balance between performance and data durability
    for post-simulation analysis.

    Parameters
    ----------
    config : SimulationConfig, optional
        Existing configuration to modify. If None, a new configuration is created.

    Returns
    -------
    SimulationConfig
        Configuration with in-memory database and persistence enabled
    """
    if config is None:
        config = SimulationConfig()

    # Enable in-memory database with persistence
    config.database.use_in_memory_db = True
    config.database.persist_db_on_completion = True

    return config


def get_recommended_config(
    num_agents: int = 30,
    num_steps: int = 100,
    additional_params: Optional[Dict[str, Any]] = None,
) -> SimulationConfig:
    """
    Get a recommended configuration for simulations that need post-simulation analysis.

    Parameters
    ----------
    num_agents : int
        Total number of agents (divided equally among agent types)
    num_steps : int
        Number of simulation steps to run
    additional_params : Dict[str, Any], optional
        Additional parameters to set on the configuration

    Returns
    -------
    SimulationConfig
        Recommended configuration for simulations
    """
    config = SimulationConfig()

    # Set basic simulation parameters on nested config objects
    config.environment.width = 100
    config.environment.height = 100

    config.population.system_agents = num_agents // 3
    config.population.independent_agents = num_agents // 3
    config.population.control_agents = num_agents - (
        2 * (num_agents // 3)
    )  # Ensure total is num_agents

    config.resources.initial_resources = 20
    config.simulation_steps = num_steps

    # Set additional parameters
    if additional_params:
        for key, value in additional_params.items():
            _set_config_value(config, key, value)

    # Configure for performance with persistence
    return configure_for_performance_with_persistence(config)


def print_config_recommendations() -> None:
    """
    Print recommendations for configuring simulations for post-simulation analysis.
    """
    print("=" * 80)
    print("RECOMMENDED CONFIGURATION FOR POST-SIMULATION ANALYSIS")
    print("=" * 80)
    print(
        "For simulations that need data for post-simulation analysis,"
    )
    print("use an in-memory database with persistence enabled:")
    print()
    print("    config.database.use_in_memory_db = True")
    print("    config.database.persist_db_on_completion = True")
    print()
    print("This configuration provides:")
    print("  - Full data persistence for post-simulation analysis")
    print("  - A balance between in-memory writes and durable on-disk results")
    print("  - Disk vs in-memory timings are hardware-specific; re-measure with:")
    print("      python -m benchmarks.run_benchmarks --spec benchmarks/specs/memory_db_baseline.yaml")
    print()
    print("You can use the helper function to apply these settings:")
    print()
    print(
        "    from benchmarks.utils.config_helper import configure_for_performance_with_persistence"
    )
    print("    config = configure_for_performance_with_persistence(config)")
    print("=" * 80)
