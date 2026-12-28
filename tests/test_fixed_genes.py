"""Genes held at one value for a whole intrinsic-evolution run (``fixed_genes``)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from farm.config.config import SimulationConfig
from farm.core.agent.core import AgentCore
from farm.core.decision.config import DecisionConfig
from farm.core.hyperparameter_chromosome import (
    apply_chromosome_to_learning_config,
    chromosome_from_learning_config,
)
from farm.core.initial_diversity import InitialDiversityConfig, SeedingMode, apply_initial_diversity
from farm.runners.intrinsic_evolution_experiment import (
    IntrinsicEvolutionExperiment,
    IntrinsicEvolutionExperimentConfig,
    IntrinsicEvolutionPolicy,
    _serialize_policy,
)
from scripts import (
    run_crossover_rerun,
    run_inheritance_mode_ab,
    run_intrinsic_evolution_experiment,
    run_stable_profile_seed_sweep,
)

SEEDING_MODES = [mode for mode in SeedingMode if mode is not SeedingMode.NONE]


def _founders(count: int = 12):
    founders = []
    for index in range(count):
        decision = DecisionConfig()
        founder = object.__new__(AgentCore)
        founder.agent_id = f"founder_{index}"
        founder.agent_type = "system"
        founder.alive = True
        founder.state = SimpleNamespace(position=(float(index), 0.0))
        founder.config = SimpleNamespace(decision=decision)
        founder.hyperparameter_chromosome = chromosome_from_learning_config(decision)
        founders.append(founder)
    return founders


def _seed(founders, *, mode=SeedingMode.INDEPENDENT_MUTATION, fixed_genes=()):
    config = InitialDiversityConfig(mode=mode, mutation_rate=1.0, mutation_scale=0.25, fixed_genes=fixed_genes)
    environment = SimpleNamespace(agent_objects=founders, alive_agent_objects=founders)
    apply_initial_diversity(environment, config, random.Random(0))


def _children(founders, **policy_kwargs):
    environment = SimpleNamespace(
        alive_agent_objects=founders,
        intrinsic_evolution_policy=IntrinsicEvolutionPolicy(mutation_rate=1.0, mutation_scale=0.2, **policy_kwargs),
        intrinsic_evolution_rng=random.Random(1),
    )
    children = []
    for founder in founders:
        founder.environment = environment
        children.append(founder._derive_child_chromosome(founder.hyperparameter_chromosome))
    return children


def _values(chromosomes, gene):
    return {chromosome.get_value(gene) for chromosome in chromosomes}


@pytest.mark.parametrize("mode", SEEDING_MODES)
def test_founders_keep_the_configured_value_of_a_fixed_gene(mode):
    founders = _founders()
    _seed(founders, mode=mode, fixed_genes=("batch_size",))
    chromosomes = [founder.hyperparameter_chromosome for founder in founders]

    assert _values(chromosomes, "batch_size") == {DecisionConfig().batch_size}
    assert len(_values(chromosomes, "learning_rate")) > 1


@pytest.mark.parametrize("crossover_enabled", [False, True])
@pytest.mark.parametrize("inheritance_mode", ["baldwinian", "lamarckian", "p2", "p3", "p4"])
def test_children_keep_the_configured_value_of_a_fixed_gene(inheritance_mode, crossover_enabled):
    founders = _founders()
    _seed(founders, fixed_genes=("batch_size",))
    children = _children(
        founders,
        fixed_genes=("batch_size",),
        inheritance_mode=inheritance_mode,
        crossover_enabled=crossover_enabled,
    )

    assert _values(children, "batch_size") == {DecisionConfig().batch_size}
    assert len(_values(children, "learning_rate")) > 1


def test_genes_vary_when_none_are_fixed():
    founders = _founders()
    _seed(founders)

    assert len(_values([founder.hyperparameter_chromosome for founder in founders], "batch_size")) > 1
    assert len(_values(_children(founders), "batch_size")) > 1


def test_fixed_genes_reach_the_live_learner_settings():
    fixed_genes = ("batch_size", "learning_rate", "memory_size")
    founders = _founders()
    _seed(founders, fixed_genes=fixed_genes)
    children = _children(founders, fixed_genes=fixed_genes)

    default = DecisionConfig()
    settings = [apply_chromosome_to_learning_config(default, child) for child in children]
    assert {config.rl_batch_size for config in settings} == {default.batch_size}
    assert {config.learning_rate for config in settings} == {default.learning_rate}


@pytest.mark.parametrize("config_class", [InitialDiversityConfig, IntrinsicEvolutionPolicy])
@pytest.mark.parametrize("fixed_genes", [("batch_size", "not_a_gene"), "batch_size"])
def test_unknown_gene_names_are_rejected(config_class, fixed_genes):
    with pytest.raises(ValueError, match="fixed_genes contains unknown genes"):
        config_class(fixed_genes=fixed_genes)


def test_seeding_config_round_trips_through_yaml_types():
    config = InitialDiversityConfig(mode=SeedingMode.UNIQUE, fixed_genes=("batch_size", "gamma"))
    raw = json.loads(json.dumps(config.to_dict()))

    assert raw["fixed_genes"] == ["batch_size", "gamma"]
    assert InitialDiversityConfig(**raw) == config


def test_unused_option_leaves_the_config_hash_alone():
    default = SimulationConfig()
    fixed = SimulationConfig()
    fixed.initial_diversity = InitialDiversityConfig(fixed_genes=("batch_size",))

    assert "fixed_genes" not in default.initial_diversity.to_dict()
    assert fixed.generate_version_hash() != default.generate_version_hash()


def test_run_metadata_records_the_fixed_genes():
    policy = _serialize_policy(IntrinsicEvolutionPolicy(fixed_genes=("batch_size",)))

    assert json.loads(json.dumps(policy))["fixed_genes"] == ["batch_size"]


def test_runner_default_seeding_uses_the_policys_fixed_genes():
    with patch("farm.runners.intrinsic_evolution_experiment.run_simulation") as run_mock:
        config = IntrinsicEvolutionExperimentConfig(
            num_steps=1, snapshot_interval=1, seed=3, policy=IntrinsicEvolutionPolicy(fixed_genes=("batch_size",))
        )
        IntrinsicEvolutionExperiment(SimulationConfig(), config).run()

    assert run_mock.call_args.kwargs["config"].initial_diversity.fixed_genes == ("batch_size",)


def _assert_experiment_fixes(experiment, genes):
    assert experiment.config.policy.fixed_genes == genes
    assert experiment.base_config.initial_diversity.fixed_genes == genes


@pytest.mark.parametrize(
    ("flags", "genes"),
    [([], ()), (["--fixed-genes", "batch_size", "gamma"], ("batch_size", "gamma"))],
)
def test_every_ladder_arm_fixes_the_same_genes_in_founders_and_children(flags, genes, tmp_path):
    args = run_inheritance_mode_ab._build_parser().parse_args(flags)
    for arm in run_inheritance_mode_ab.ARM_PRESETS:
        arm_args = run_inheritance_mode_ab._build_runner_args(args, arm, Path(tmp_path))
        _assert_experiment_fixes(run_stable_profile_seed_sweep._build_run("balanced", 42, arm_args, tmp_path), genes)
        assert run_stable_profile_seed_sweep._inheritance_settings_dict(arm_args)["fixed_genes"] == genes


def test_single_run_script_fixes_genes_in_founders_and_children(tmp_path):
    parser = run_intrinsic_evolution_experiment._build_parser()
    args = parser.parse_args(["--output-dir", str(tmp_path), "--fixed-genes", "batch_size"])
    _assert_experiment_fixes(run_intrinsic_evolution_experiment._build_run(args), ("batch_size",))


def test_crossover_rerun_arms_can_build_a_run(tmp_path):
    args = run_crossover_rerun._build_parser().parse_args([])
    for arm in run_crossover_rerun.ARM_PRESETS:
        arm_args = run_crossover_rerun._build_runner_args(args, arm, tmp_path)
        _assert_experiment_fixes(run_stable_profile_seed_sweep._build_run("balanced", 42, arm_args, tmp_path), ())


def test_scripts_reject_unknown_genes():
    with pytest.raises(SystemExit):
        run_inheritance_mode_ab._build_parser().parse_args(["--fixed-genes", "not_a_gene"])
