"""
MetricsTracker: Centralized tracking system for simulation metrics.

This module provides a dedicated class for tracking various simulation metrics
including births, deaths, combat encounters, resource sharing, and other
key performance indicators. It separates tracking concerns from the main
Environment class and provides a clean interface for metric collection.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from farm.core.interfaces import AgentProtocol
from farm.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SpatialPerformanceMetrics:
    """Metrics for spatial indexing and batch update performance."""

    total_batch_updates: int = 0
    total_individual_updates: int = 0
    total_regions_processed: int = 0
    average_batch_size: float = 0.0
    last_batch_time: float = 0.0
    total_dirty_regions: int = 0
    regions_by_type: Dict[str, int] = field(default_factory=dict)
    total_regions_marked: int = 0
    total_regions_updated: int = 0
    batch_count: int = 0
    spatial_query_time: float = 0.0
    bilinear_time: float = 0.0
    nearest_time: float = 0.0
    bilinear_points: int = 0
    nearest_points: int = 0

    def reset(self) -> None:
        """Reset all spatial performance metrics to zero."""
        self.total_batch_updates = 0
        self.total_individual_updates = 0
        self.total_regions_processed = 0
        self.average_batch_size = 0.0
        self.last_batch_time = 0.0
        self.total_dirty_regions = 0
        self.regions_by_type.clear()
        self.total_regions_marked = 0
        self.total_regions_updated = 0
        self.batch_count = 0
        self.spatial_query_time = 0.0
        self.bilinear_time = 0.0
        self.nearest_time = 0.0
        self.bilinear_points = 0
        self.nearest_points = 0


@dataclass
class StepMetrics:
    """Metrics for a single simulation step."""

    births: int = 0
    deaths: int = 0
    combat_encounters: int = 0
    successful_attacks: int = 0
    combat_encounters_this_step: int = 0
    successful_attacks_this_step: int = 0
    resources_shared: float = 0.0
    resources_shared_this_step: float = 0.0
    reproduction_attempts: int = 0
    reproduction_successes: int = 0
    resource_consumption: float = 0.0
    spatial_performance: SpatialPerformanceMetrics = field(default_factory=SpatialPerformanceMetrics)

    def reset(self) -> None:
        """Reset all step-specific metrics to zero."""
        self.births = 0
        self.deaths = 0
        self.combat_encounters = 0
        self.successful_attacks = 0
        self.combat_encounters_this_step = 0
        self.successful_attacks_this_step = 0
        self.resources_shared = 0.0
        self.resources_shared_this_step = 0.0
        self.reproduction_attempts = 0
        self.reproduction_successes = 0
        self.resource_consumption = 0.0
        self.spatial_performance.reset()


@dataclass
class CumulativeMetrics:
    """Cumulative metrics across the entire simulation."""

    total_births: int = 0
    total_deaths: int = 0
    total_combat_encounters: int = 0
    total_successful_attacks: int = 0
    total_resources_shared: float = 0.0
    total_reproduction_attempts: int = 0
    total_reproduction_successes: int = 0
    total_resource_consumption: float = 0.0

    def update_from_step(self, step_metrics: StepMetrics) -> None:
        """Update cumulative metrics from step metrics."""
        self.total_births += step_metrics.births
        self.total_deaths += step_metrics.deaths
        self.total_combat_encounters += step_metrics.combat_encounters
        self.total_successful_attacks += step_metrics.successful_attacks
        self.total_resources_shared += step_metrics.resources_shared
        self.total_reproduction_attempts += step_metrics.reproduction_attempts
        self.total_reproduction_successes += step_metrics.reproduction_successes
        self.total_resource_consumption += step_metrics.resource_consumption


class MetricsTracker:
    """
    Centralized tracking system for simulation metrics.

    This class provides a clean interface for tracking various simulation
    metrics including births, deaths, combat encounters, resource sharing,
    and other key performance indicators. It maintains both step-specific
    and cumulative metrics.

    Attributes:
        step_metrics (StepMetrics): Current step metrics
        cumulative_metrics (CumulativeMetrics): Cumulative metrics across simulation
        custom_metrics (Dict[str, Any]): Additional custom metrics
    """

    def __init__(self):
        """Initialize the metrics tracker."""
        self.step_metrics = StepMetrics()
        self.cumulative_metrics = CumulativeMetrics()
        self.custom_metrics: Dict[str, Any] = {}
        self.previous_total_resources = 0
        self.lineage_diversity = 0.0

    def record_birth(self) -> None:
        """Record a birth event."""
        self.step_metrics.births += 1

    def record_death(self) -> None:
        """Record a death event."""
        self.step_metrics.deaths += 1

    def record_combat_encounter(self) -> None:
        """Record a combat encounter."""
        self.step_metrics.combat_encounters += 1
        self.step_metrics.combat_encounters_this_step += 1

    def record_successful_attack(self) -> None:
        """Record a successful attack."""
        self.step_metrics.successful_attacks += 1
        self.step_metrics.successful_attacks_this_step += 1

    def record_resources_shared(self, amount: float) -> None:
        """Record resources shared between agents."""
        self.step_metrics.resources_shared += amount
        self.step_metrics.resources_shared_this_step += amount

    def update_spatial_performance_metrics(self, spatial_stats: Dict[str, Any]) -> None:
        """Update spatial performance metrics from spatial index statistics."""
        if not spatial_stats:
            return

        # Update batch update metrics
        if "batch_updates" in spatial_stats:
            batch_stats = spatial_stats["batch_updates"]
            self.step_metrics.spatial_performance.total_batch_updates = batch_stats.get("total_batch_updates", 0)
            self.step_metrics.spatial_performance.total_individual_updates = batch_stats.get(
                "total_individual_updates", 0
            )
            self.step_metrics.spatial_performance.total_regions_processed = batch_stats.get(
                "total_regions_processed", 0
            )
            self.step_metrics.spatial_performance.average_batch_size = batch_stats.get("average_batch_size", 0.0)
            self.step_metrics.spatial_performance.last_batch_time = batch_stats.get("last_batch_time", 0.0)
            self.step_metrics.spatial_performance.total_dirty_regions = batch_stats.get("total_dirty_regions", 0)
            self.step_metrics.spatial_performance.regions_by_type = batch_stats.get("regions_by_type", {})
            self.step_metrics.spatial_performance.total_regions_marked = batch_stats.get("total_regions_marked", 0)
            self.step_metrics.spatial_performance.total_regions_updated = batch_stats.get("total_regions_updated", 0)
            self.step_metrics.spatial_performance.batch_count = batch_stats.get("batch_count", 0)

        # Update perception performance metrics
        if "perception" in spatial_stats:
            perception_stats = spatial_stats["perception"]
            self.step_metrics.spatial_performance.spatial_query_time = perception_stats.get("spatial_query_time_s", 0.0)
            self.step_metrics.spatial_performance.bilinear_time = perception_stats.get("bilinear_time_s", 0.0)
            self.step_metrics.spatial_performance.nearest_time = perception_stats.get("nearest_time_s", 0.0)
            self.step_metrics.spatial_performance.bilinear_points = perception_stats.get("bilinear_points", 0)
            self.step_metrics.spatial_performance.nearest_points = perception_stats.get("nearest_points", 0)

    def record_reproduction_attempt(self) -> None:
        """Record a reproduction attempt."""
        self.step_metrics.reproduction_attempts += 1

    def record_reproduction_success(self) -> None:
        """Record a successful reproduction."""
        self.step_metrics.reproduction_successes += 1

    def record_resource_consumption(self, amount: float) -> None:
        """Record resource consumption."""
        self.step_metrics.resource_consumption += amount

    def add_custom_metric(self, name: str, value: Any) -> None:
        """Add a custom metric."""
        self.custom_metrics[name] = value

    def get_step_metrics(self) -> Dict[str, Any]:
        """Get current step metrics as a dictionary."""
        return {
            "births": self.step_metrics.births,
            "deaths": self.step_metrics.deaths,
            "combat_encounters": self.step_metrics.combat_encounters,
            "successful_attacks": self.step_metrics.successful_attacks,
            "combat_encounters_this_step": self.step_metrics.combat_encounters_this_step,
            "successful_attacks_this_step": self.step_metrics.successful_attacks_this_step,
            "resources_shared": self.step_metrics.resources_shared,
            "resources_shared_this_step": self.step_metrics.resources_shared_this_step,
            "reproduction_attempts": self.step_metrics.reproduction_attempts,
            "reproduction_successes": self.step_metrics.reproduction_successes,
            "resource_consumption": self.step_metrics.resource_consumption,
            **self.custom_metrics,
        }

    def get_cumulative_metrics(self) -> Dict[str, Any]:
        """Get cumulative metrics as a dictionary."""
        return {
            "total_births": self.cumulative_metrics.total_births,
            "total_deaths": self.cumulative_metrics.total_deaths,
            "total_combat_encounters": self.cumulative_metrics.total_combat_encounters,
            "total_successful_attacks": self.cumulative_metrics.total_successful_attacks,
            "total_resources_shared": self.cumulative_metrics.total_resources_shared,
            "total_reproduction_attempts": self.cumulative_metrics.total_reproduction_attempts,
            "total_reproduction_successes": self.cumulative_metrics.total_reproduction_successes,
            "total_resource_consumption": self.cumulative_metrics.total_resource_consumption,
        }

    def get_all_metrics(self) -> Dict[str, Any]:
        """Get both step and cumulative metrics combined."""
        return {**self.get_step_metrics(), **self.get_cumulative_metrics()}

    def end_step(self) -> Dict[str, Any]:
        """
        End the current step and return metrics.

        Returns:
            Dict containing both step and cumulative metrics
        """
        # Update cumulative metrics
        self.cumulative_metrics.update_from_step(self.step_metrics)

        # Get combined metrics
        metrics = self.get_all_metrics()

        # Reset step metrics for next step
        self.step_metrics.reset()
        self.custom_metrics.clear()

        return metrics

    def reset(self) -> None:
        """Reset all metrics to zero."""
        self.step_metrics.reset()
        self.cumulative_metrics = CumulativeMetrics()
        self.custom_metrics.clear()
        self.previous_total_resources = 0
        self.lineage_diversity = 0.0

    @property
    def genetic_diversity(self) -> float:
        """Deprecated alias for :attr:`lineage_diversity`."""
        return self.lineage_diversity

    @staticmethod
    def calculate_lineage_diversity(unique_lineages: int, total_agents: int) -> float:
        """Return unique lineages divided by population size.

        This is a lineage-count ratio, not a genotype-distance diversity
        measure. ``genetic_diversity`` is a deprecated alias for the same value.
        """
        if total_agents <= 0:
            return 0.0
        return unique_lineages / total_agents

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get a summary of key metrics."""
        return {
            "population_growth": self.cumulative_metrics.total_births - self.cumulative_metrics.total_deaths,
            "combat_success_rate": (
                self.cumulative_metrics.total_successful_attacks
                / max(self.cumulative_metrics.total_combat_encounters, 1)
            ),
            "reproduction_success_rate": (
                self.cumulative_metrics.total_reproduction_successes
                / max(self.cumulative_metrics.total_reproduction_attempts, 1)
            ),
            "total_resources_shared": self.cumulative_metrics.total_resources_shared,
            "total_resource_consumption": self.cumulative_metrics.total_resource_consumption,
        }

    def update_metrics(self, metrics: Dict, db=None, time=None, agent_objects=None, resources=None):
        """Update environment metrics and log to database.

        Parameters
        ----------
        metrics : Dict
            Dictionary containing metrics to update and log
        db : Optional database object for logging
        time : Optional current simulation time/step
        agent_objects : Optional dict of agent objects for state preparation
        resources : Optional list of resources for state preparation
        """
        try:
            # Log metrics to database
            if db and time is not None:
                # Prepare agent states if agent_objects provided
                agent_states = []
                if agent_objects:
                    agent_states = [
                        self._prepare_agent_state(agent, time) for agent in agent_objects.values() if agent.alive
                    ]

                # Prepare resource states if resources provided
                resource_states = []
                if resources:
                    resource_states = [self._prepare_resource_state(resource) for resource in resources]

                db.logger.log_step(
                    step_number=time,
                    agent_states=agent_states,
                    resource_states=resource_states,
                    metrics=metrics,
                )
        except (ValueError, TypeError, AttributeError, IndexError) as e:
            logger.error("error_updating_metrics", error=str(e), exc_info=True)

    def _prepare_agent_state(self, agent: AgentProtocol, time: int):
        """Prepare agent state for database logging."""
        # Get starvation_counter from component-based agent
        starvation_counter = 0
        try:
            resource_component = agent.get_component("resource")
            if resource_component and hasattr(resource_component, 'starvation_counter'):
                starvation_counter = resource_component.starvation_counter
        except (AttributeError, TypeError, ValueError) as e:
            # Fallback to 0 if component access fails, but log the error for debugging
            logger.warning(
                "Falling back to starvation_counter=0 in _prepare_agent_state due to error accessing component.",
                extra={"agent_id": getattr(agent, "agent_id", None), "error": str(e)},
                exc_info=True
            )
        
        # Get health from combat component to ensure proper capping
        combat_comp = agent.get_component("combat")
        current_health = combat_comp.health if combat_comp else 0.0
        starting_health = combat_comp.config.starting_health if combat_comp else 100.0
        
        return (
            agent.agent_id,
            agent.position[0],  # x coordinate
            agent.position[1],  # y coordinate
            agent.resource_level,
            current_health,
            starting_health,
            starvation_counter,
            int(agent.is_defending),
            agent.total_reward,
            time - agent.birth_time,  # age
        )

    def _prepare_resource_state(self, resource):
        """Prepare resource state for database logging."""
        return (
            resource.resource_id,
            resource.amount,
            resource.position[0],  # x coordinate
            resource.position[1],  # y coordinate
        )

    def calculate_metrics(self, agent_objects: Dict[str, AgentProtocol], resources, time: int, config=None):
        """
        Calculate metrics for the current simulation state.

        Aggregates population, resources, diversity, and event counters from the
        tracker into a single dict. Also computes per-step resource consumption
        based on the change in total resource amount since the last call.

        Returns a dict with keys like:
        - total_agents, agent_type_counts
        - total_resources, resources_consumed
        - average_agent_resources, average_agent_health, average_agent_age, average_reward
        - resource_efficiency, resource_distribution_entropy
        - births, deaths
        - lineage_diversity (unique lineages / population)
        - genetic_diversity (deprecated alias for lineage_diversity)
        - dominant_genome_ratio
        
        Note: Combat encounters, successful attacks, and resources shared metrics
        are no longer included as they can be derived from the actions table.
        """
        # Step-level aggregates are sourced from the internal tracker
        try:
            # Get alive agents
            alive_agents = [agent for agent in agent_objects.values() if agent.alive]
            total_agents = len(alive_agents)

            # Get metrics from tracker
            tracker_metrics = self.get_step_metrics()
            births = tracker_metrics["births"]
            deaths = tracker_metrics["deaths"]

            # Helper to normalise genome_id for lineage grouping.
            # Format: parent1:parent2[:counter] -> group by parent1:parent2
            def get_base_genome_id(genome_id: str) -> str:
                """Extract base genome_id without counter."""
                if not genome_id or genome_id == "":
                    return "::"
                parts = str(genome_id).split(":")
                # If has counter (3 parts), return first 2 parts joined
                if len(parts) == 3 and parts[2].isdigit():
                    return f"{parts[0]}:{parts[1]}"
                # Otherwise return as-is (already base or malformed)
                return ":".join(parts[:2]) if len(parts) >= 2 else str(genome_id)

            # Single-pass aggregation over alive agents
            agent_type_counts: Dict[str, int] = {}
            health_sum = 0.0
            age_sum = 0.0
            reward_sum = 0.0
            resource_level_sum = 0.0
            current_max_generation = 0
            genome_counts: Dict[str, int] = {}
            for agent in alive_agents:
                # Agent type counts
                if hasattr(agent, "agent_type"):
                    agent_type = str(agent.agent_type)
                    agent_type_counts[agent_type] = agent_type_counts.get(agent_type, 0) + 1
                # Health (via combat component to ensure proper capping)
                combat_comp = agent.get_component("combat")
                health_sum += combat_comp.health if combat_comp else 0.0
                # Age, reward, resource level
                age_sum += time - agent.birth_time
                reward_sum += agent.total_reward
                resource_level_sum += agent.resource_level
                # Generation
                if agent.generation > current_max_generation:
                    current_max_generation = agent.generation
                # Lineage diversity (group by base genome_id / lineage)
                base_genome_id = get_base_genome_id(agent.genome_id)
                genome_counts[base_genome_id] = genome_counts.get(base_genome_id, 0) + 1

            average_health = health_sum / total_agents if total_agents > 0 else 0.0
            average_age = age_sum / total_agents if total_agents > 0 else 0.0
            average_reward = reward_sum / total_agents if total_agents > 0 else 0.0
            average_agent_resources = resource_level_sum / total_agents if total_agents > 0 else 0.0
            lineage_diversity = self.calculate_lineage_diversity(len(genome_counts), total_agents)
            self.lineage_diversity = lineage_diversity
            # Deprecated alias: persist and expose the same value under the historical name.
            genetic_diversity = lineage_diversity
            dominant_genome_ratio = max(genome_counts.values()) / total_agents if genome_counts else 0.0

            # Calculate resource metrics
            total_resources = sum(r.amount for r in resources)
            resource_efficiency = (
                total_resources / (len(resources) * (config.resources.max_resource_amount if config else 30))
                if resources
                else 0
            )

            # Calculate resource distribution entropy
            # Note: Combat encounters, successful attacks, and resources shared are now derived
            # from the actions table rather than stored in simulation_steps
            resource_amounts = [r.amount for r in resources]
            if resource_amounts:
                total = sum(resource_amounts)
                if total > 0:
                    probabilities = [amt / total for amt in resource_amounts]
                    resource_distribution_entropy = -sum(p * np.log(p) if p > 0 else 0 for p in probabilities)
                else:
                    resource_distribution_entropy = 0.0
            else:
                resource_distribution_entropy = 0.0

            # Calculate resource consumption for this step
            previous_resources = getattr(self, "previous_total_resources", 0)
            current_resources = sum(r.amount for r in resources)
            resources_consumed = max(0, previous_resources - current_resources)
            self.previous_total_resources = current_resources

            # Add births and deaths to metrics
            metrics = {
                "total_agents": total_agents,
                "agent_type_counts": agent_type_counts,
                "total_resources": total_resources,
                "average_agent_resources": average_agent_resources,
                "resources_consumed": resources_consumed,
                "births": births,
                "deaths": deaths,
                "current_max_generation": current_max_generation,
                "resource_efficiency": resource_efficiency,
                "resource_distribution_entropy": resource_distribution_entropy,
                "average_agent_health": average_health,
                "average_agent_age": average_age,
                "average_reward": average_reward,
                "lineage_diversity": lineage_diversity,
                "genetic_diversity": genetic_diversity,
                "dominant_genome_ratio": dominant_genome_ratio,
            }

            # End step in tracker (resets step metrics and updates cumulative)
            self.end_step()

            return metrics
        except (ValueError, TypeError, AttributeError, IndexError) as e:
            logger.error("error_calculating_metrics", error=str(e), exc_info=True)
            return {}  # Return empty metrics on error
