"""
Memory database benchmark implementation.
"""

import os
import shutil
import tempfile
import time
from typing import Any, Dict, Optional, Tuple

from benchmarks.core.experiments import Experiment, ExperimentContext
from benchmarks.core.registry import register_experiment
from farm.config import SimulationConfig
from farm.core.simulation import run_simulation

# Arm name -> (use_in_memory_db, persist_db_on_completion)
DATABASE_ARMS: Dict[str, Tuple[bool, bool]] = {
    "disk": (False, True),
    "in_memory": (True, False),
    "in_memory_persist": (True, True),
}

# Flat names that used to be written on SimulationConfig and were ignored.
STRAY_FLAT_CONFIG_ATTRS = (
    "width",
    "height",
    "system_agents",
    "independent_agents",
    "control_agents",
    "initial_resources",
    "use_in_memory_db",
    "persist_db_on_completion",
)


@register_experiment("memory_db")
class MemoryDBBenchmark(Experiment):
    """
    Benchmark for comparing disk-based and in-memory databases.

    This benchmark runs simulations with both disk-based and in-memory databases
    and compares their performance across different simulation sizes.

    The recommended configuration for production use is in-memory database with
    persistence enabled, which provides a good balance between performance and
    data durability for post-simulation analysis.
    """

    def __init__(
        self,
        num_steps: int = 100,
        num_agents: int = 30,
        parameters: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the memory database benchmark.

        Parameters
        ----------
        num_steps : int
            Number of simulation steps to run
        num_agents : int
            Total number of agents (divided equally among agent types)
        parameters : Dict[str, Any], optional
            Additional parameters for the benchmark
        """
        super().__init__(parameters or {})

        # Set benchmark-specific parameters
        self.params.update(
            {
                "num_steps": num_steps,
                "num_agents": num_agents,
            }
        )

        # Initialize benchmark-specific attributes
        self.temp_dir: Optional[str] = None
        self.config: Optional[SimulationConfig] = None

    def setup(self, context: ExperimentContext) -> None:
        """
        Set up the benchmark environment.
        """
        # Create temporary directory for benchmark results
        self.temp_dir = tempfile.mkdtemp()

        # Create base configuration using nested SimulationConfig fields
        self.config = SimulationConfig()

        self.config.environment.width = 100
        self.config.environment.height = 100

        num_agents = self.params["num_agents"]
        self.config.population.system_agents = num_agents // 3
        self.config.population.independent_agents = num_agents // 3
        self.config.population.control_agents = num_agents - (
            2 * (num_agents // 3)
        )  # Ensure total is num_agents

        self.config.resources.initial_resources = 20
        self.config.simulation_steps = self.params["num_steps"]

    def apply_database_arm(self, arm: str) -> None:
        """
        Apply one database arm to the nested SimulationConfig.

        Parameters
        ----------
        arm : str
            One of ``disk``, ``in_memory``, or ``in_memory_persist``.
        """
        if self.config is None:
            raise RuntimeError("config not initialized")
        if arm not in DATABASE_ARMS:
            raise ValueError(f"Unknown memory_db arm: {arm}")

        use_in_memory_db, persist_db_on_completion = DATABASE_ARMS[arm]
        self.config.database.use_in_memory_db = use_in_memory_db
        self.config.database.persist_db_on_completion = persist_db_on_completion

    def execute_once(self, context: ExperimentContext) -> Dict[str, Any]:
        """
        Run the benchmark.

        Returns
        -------
        Dict[str, Any]
            Raw results from the benchmark run
        """
        num_steps = self.params["num_steps"]

        # Create iteration directory
        if self.temp_dir is None:
            raise RuntimeError("temp_dir not initialized")
        iter_dir = os.path.join(self.temp_dir, "iteration")
        os.makedirs(iter_dir, exist_ok=True)

        if self.config is None:
            raise RuntimeError("config not initialized")

        # Run with disk database
        print("Running with disk database...")
        disk_dir = os.path.join(iter_dir, "disk")
        os.makedirs(disk_dir, exist_ok=True)
        self.apply_database_arm("disk")

        disk_start = time.time()
        run_simulation(
            num_steps=num_steps,
            config=self.config,
            path=disk_dir,
            save_config=True,
        )
        disk_end = time.time()
        disk_time = disk_end - disk_start

        print(f"Disk database time: {disk_time:.2f} seconds")

        # Run with in-memory database
        print("Running with in-memory database (no persistence)...")
        memory_dir = os.path.join(iter_dir, "memory")
        os.makedirs(memory_dir, exist_ok=True)
        self.apply_database_arm("in_memory")

        memory_start = time.time()
        run_simulation(
            num_steps=num_steps,
            config=self.config,
            path=memory_dir,
            save_config=True,
        )
        memory_end = time.time()
        memory_time = memory_end - memory_start

        print(f"In-memory database time: {memory_time:.2f} seconds")

        # Run with in-memory database with persistence (RECOMMENDED FOR PRODUCTION)
        print(
            "Running with in-memory database (with persistence) - RECOMMENDED FOR PRODUCTION..."
        )
        memory_persist_dir = os.path.join(iter_dir, "memory_persist")
        os.makedirs(memory_persist_dir, exist_ok=True)
        self.apply_database_arm("in_memory_persist")

        memory_persist_start = time.time()
        run_simulation(
            num_steps=num_steps,
            config=self.config,
            path=memory_persist_dir,
            save_config=True,
        )
        memory_persist_end = time.time()
        memory_persist_time = memory_persist_end - memory_persist_start

        print(
            f"In-memory database with persistence time: {memory_persist_time:.2f} seconds"
        )
        print(
            "NOTE: This configuration is recommended for production use when post-simulation analysis is required."
        )

        # Calculate speedups
        disk_to_memory_speedup = (
            disk_time / memory_time if memory_time > 0 else float("inf")
        )
        disk_to_memory_persist_speedup = (
            disk_time / memory_persist_time if memory_persist_time > 0 else float("inf")
        )

        print(f"Speedup (disk to memory): {disk_to_memory_speedup:.2f}x")
        print(
            f"Speedup (disk to memory with persistence): {disk_to_memory_persist_speedup:.2f}x"
        )

        # Return results
        return {
            "disk_time": disk_time,
            "memory_time": memory_time,
            "memory_persist_time": memory_persist_time,
            "disk_to_memory_speedup": disk_to_memory_speedup,
            "disk_to_memory_persist_speedup": disk_to_memory_persist_speedup,
        }

    def teardown(self, context: ExperimentContext) -> None:
        """
        Clean up after the benchmark.
        """
        # Remove temporary directory
        if self.temp_dir and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
