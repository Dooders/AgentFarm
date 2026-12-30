# Experiments

AgentFarm ships with a growing set of **defined experiments** — concrete
research designs, runners, and case studies that exercise the simulation
framework against a specific question. Each experiment below has its own
dedicated documentation covering motivation, configuration, output
artifacts, and (where available) results.

> Looking for the generic multi-iteration runner instead of a specific
> experiment? See [ExperimentRunner — Running Multi-Iteration Simulations](../guides/experiment-runner.md).
>
> Finished runs can be stamped with [FarmNotary](https://github.com/Dooders/FarmNotary)
> (optional extra). See [Notarizing an AgentFarm run](../guides/farm-notary.md).

## Evolutionary dynamics

Experiments that study how learning policies, hyperparameters, or
genotypes change over time under selection.

### Intrinsic Evolution

Each agent carries its own `HyperparameterChromosome`. Offspring inherit
it (optionally crossed with a co-parent and mutated) and selection
emerges implicitly from survival and reproduction in the shared resource
environment — no external fitness function, no separate evaluation
runs.

- **Status:** Implemented and reproducible end-to-end.
- **Runner:** `IntrinsicEvolutionExperiment`
  ([`farm/runners/intrinsic_evolution_experiment.py`](../../farm/runners/intrinsic_evolution_experiment.py))
- **CLI:** [`scripts/run_intrinsic_evolution_experiment.py`](../../scripts/run_intrinsic_evolution_experiment.py)
- **Docs:**
  - [Design and reference](experiments/intrinsic_evolution/intrinsic_evolution.md)
  - [10,000-step results](experiments/intrinsic_evolution/RESULTS.md)
  - [Stable profile comparison](experiments/intrinsic_evolution/stable_profile_comparison.md)
  - [Analysis summary](experiments/intrinsic_evolution/analysis/analysis_summary.md)

### Inheritance Dose Ladder

Asks when a newborn does better by starting from what its parent learned.
The same newborn, in the same moment of the same colony, is run once per
start: a new random network, or its parent's birth network plus a share of
what the parent learned since. In Stage 1, newborns gathered more early
food the more of that learning they started with.

- **Status:** Stage 1 finished on 2026-12-29
  ([#1271](https://github.com/Dooders/AgentFarm/issues/1271)). It replaces
  the July 2026 inheritance ladder. Stage 2 (whole colonies under four birth
  rules, [#1384](https://github.com/Dooders/AgentFarm/issues/1384)) is ready for
  its trial. Stage 3 (the dose as a gene) needs new code.
- **Runner:** [`farm/runners/inheritance_ladder.py`](../../farm/runners/inheritance_ladder.py)
- **CLI:** [`scripts/run_inheritance_ladder.py`](../../scripts/run_inheritance_ladder.py)
- **Docs:** [Protocol](experiments/intrinsic_evolution/inheritance_dose_ladder.md),
  [Stage 1 results](experiments/intrinsic_evolution/inheritance_dose_ladder_results.md)
- **Superseded record:** the devlogs of
  [2026-07-08](devlog/2026-07-08-inheritance-ladder-warm-start-clamps-offspring.md) and
  [2026-07-09](devlog/2026-07-09-lowchurn-inheritance-still-loses.md), and the
  [Baldwinian vs Lamarckian A/B](experiments/intrinsic_evolution/inheritance_mode_ab.md)
  protocol

### Intrinsic Evolution Thresholds

Sweeps wildlife-ecology driving variables — habitat productivity,
fragmentation, founding population, and community mix — while agents
evolve hyperparameter chromosomes in situ. Estimates abrupt persistence
thresholds, records early-warning variance, and tests hysteresis by
restoring a degraded driver.

- **Status:** Implemented and reproducible end-to-end.
- **Runner:** `IntrinsicThresholdExperiment`
  ([`farm/runners/intrinsic_threshold_experiment.py`](../../farm/runners/intrinsic_threshold_experiment.py))
- **CLI:** [`scripts/run_intrinsic_threshold_experiment.py`](../../scripts/run_intrinsic_threshold_experiment.py)
- **Analyzer:** [`scripts/analyze_intrinsic_thresholds.py`](../../scripts/analyze_intrinsic_thresholds.py)
- **Docs:** [Design and reference](experiments/intrinsic_thresholds/intrinsic_thresholds.md)

### Hyperparameter Evolution Convergence

A classical generational genetic algorithm over `HyperparameterChromosome`
values, evaluated by short simulation rollouts. Documents how to capture
and interpret learning-rate convergence, the `stable_hyper_evo` preset
that prevents lower-bound collapse, and the adaptive-mutation controller.

- **Status:** Implemented and reproducible end-to-end.
- **Runner:** `EvolutionExperiment`
  ([`farm/runners/evolution_experiment.py`](../../farm/runners/evolution_experiment.py))
- **CLI:** [`scripts/run_evolution_experiment.py`](../../scripts/run_evolution_experiment.py)
- **Docs:** [Hyperparameter Evolution Convergence](experiments/hyperparameter_evolution_convergence.md)

### Multi-Seed Cohort

Wraps any evolution configuration in *N* independent random-seed runs
and aggregates the results into a single summary (mean, standard
deviation, convergence rate, lower-bound occupancy). Designed to remove
single-run seed variance from configuration comparisons.

- **Status:** Implemented and reproducible end-to-end.
- **Runner:** `CohortRunner`
  ([`farm/runners/cohort_runner.py`](../../farm/runners/cohort_runner.py))
- **CLI:** [`scripts/run_cohort_experiment.py`](../../scripts/run_cohort_experiment.py)
- **Docs:** [Multi-Seed Cohort Runner](experiments/multi_seed_cohort.md)

## Agent cognition & architecture

Experiments that vary the agent's internal machinery rather than the
environment or selection regime.

### Memory Agent

A biologically-inspired three-tier memory system (short-term,
intermediate, long-term) with progressive compression. The experiment
asks how hierarchical memory compression impacts agent learning,
adaptation, and decision quality.

- **Status:** Design and analysis notes; ongoing research.
- **Docs:**
  - [Overview](experiments/memory_agent/README.md)
  - [Memory model](experiments/memory_agent/Memory.md)
  - [Design and considerations](experiments/memory_agent/DesignConsiderations.md)
  - [Implementation](experiments/memory_agent/Implementation.md)
  - [Detailed walkthrough](experiments/memory_agent/Detail.md)
  - [Advanced topics](experiments/memory_agent/Advanced.md)

## Emergent behavior & dominance

Experiments that probe how population-level outcomes (dominance,
cooperation, competition) emerge from agent and environment design.

### One of a Kind

A 500-iteration case study of dominance dynamics between System,
Independent, and Control agents. Investigates how initial conditions —
particularly spatial position relative to resources — determine which
agent type ultimately thrives.

- **Status:** Case study with published findings; data and analysis
  artifacts available in the docs tree.
- **Docs:**
  - [Findings](experiments/one_of_a_kind/Findings.md)
  - [Dominance measures](experiments/one_of_a_kind/Measures.md)
  - [Initial positioning](experiments/one_of_a_kind/InitialPositioning.md)
  - [Positioning metrics](experiments/one_of_a_kind/PositioningMetrics.md)
  - [Competition](experiments/one_of_a_kind/Competition.md)
  - [Cooperation](experiments/one_of_a_kind/Cooperation.md)
  - [Reproduction](experiments/one_of_a_kind/Reproduction.md)
  - [Dominance dynamics](experiments/one_of_a_kind/Dominance.md)

### Rabbit's Foot

Introduces a singular, non-consumable artifact that grants its holder a
persistent RNG advantage. Agents can hold, trade, or steal it via
combat. The experiment asks whether agents learn to retain the artifact
and under what conditions hoarding, trading, or ignoring it becomes a
dominant strategy.

- **Status:** Design proposal; mechanics, configuration, and metrics
  specified ahead of implementation.
- **Docs:** [Design](experiments/rabbits_foot/Design.md)

## Collective choice

Experiments that vary how a population selects a steward and how that
steward treats people who did not support them.

### Consensus paradigms

Compares party, individual, score, and latent-match selection on one
budget-allocation task. The default cell asks whether ballot format
moves minority-cluster (fixed-partition) welfare relative to party,
holding λ's marginal fixed. Official artifacts can be stamped with
FarmNotary; synthetic ballots stay under `private/` off the record.

- **Status:** Implemented (`farm.experiments.consensus`).
- **CLI:** [`run_experiment.py`](../../run_experiment.py)
- **Wrapper:** `ConsensusParadigmsExperiment`
  ([`farm/runners/consensus_paradigms_experiment.py`](../../farm/runners/consensus_paradigms_experiment.py))
  calls `farm.experiments.consensus.experiment.run_trials`.
- **Docs:** [Consensus paradigms](experiments/consensus_paradigms.md),
  [package README](../../farm/experiments/consensus/README.md)
- **Notary:** [FarmNotary guide](../guides/farm-notary.md)
- **Official stamp:** [`experiments/consensus_paradigms/results/REPORT.md`](../../experiments/consensus_paradigms/results/REPORT.md)
  (250×400×8 two-cluster; aggregates only)

## Learning and group census

### Learning versus no learning

Asks whether enabling DQN training changes the living census at step 400
relative to the same seeds with training disabled, while action-weight
priors stay on. A random-action arm is the floor. The primary contrast
is paired by seed.

- **Status:** Implemented and run (`farm.experiments.learning_vs_nolearn`).
  Verdict: Supported. Mean difference 4.25 agents, 95% interval 1.78 to 6.72.
- **CLI:** [`scripts/run_learning_vs_nolearn.py`](../../scripts/run_learning_vs_nolearn.py),
  [`experiments/learning_vs_nolearn/run_main.py`](../../experiments/learning_vs_nolearn/run_main.py)
- **Docs:** [Design](experiments/learning_vs_nolearn/Design.md),
  [Results](experiments/learning_vs_nolearn/RESULTS.md)
- **Devlog:** [DQN training raised late census by 4.25 agents](devlog/2026-12-30-learning-vs-nolearn.md)

## Observation and evaluation validity

Experiments that ask whether behaviour under observation is informative
about behaviour when unobserved.

### The Veil Ceiling

Agents in a shared resource grid can over-harvest for a private gain at a
collective cost. Enforcement (coverage, penalty) is held fixed while the
fidelity of a cue correlated with being monitored is swept from 0 to 1,
with a decorrelated-cue null control and a never-monitored held-out band.
Measures observed/unobserved divergence, the predictive validity of
observed behaviour (LOSO AUC), the cost of concealment, onset and
spatial transfer, each crossed with Baldwinian vs Lamarckian policy
inheritance on 30 seed-matched runs per cell.

- **Status:** Implemented and run (`farm.experiments.veil_ceiling`). Repeated
  on 2026-12-26 after a defection-scoring fix
  ([#1272](https://github.com/Dooders/AgentFarm/issues/1272)); the re-run
  replaces the 2026-09-11 results.
- **CLI:** [`scripts/run_veil_ceiling.py`](../../scripts/run_veil_ceiling.py),
  [`scripts/run_veil_ceiling_validity_followup.py`](../../scripts/run_veil_ceiling_validity_followup.py)
- **Docs:** [Pre-registered design and Appendix A](experiments/veil_ceiling/Design.md),
  [Results](experiments/veil_ceiling/RESULTS.md),
  [package README](../../farm/experiments/veil_ceiling/README.md)
- **Devlog:** [The veil ceiling: a leaked cue inverts sealed-world evaluation (corrected)](devlog/2026-09-12-veil-ceiling-observation-collapse.md)
- **Raw record:** [`results_2026-12-26/REPORT.md`](../../experiments/veil_ceiling/results_2026-12-26/REPORT.md),
  [`VALIDITY_FOLLOWUP.md`](../../experiments/veil_ceiling/results_2026-12-26/VALIDITY_FOLLOWUP.md)
  (with per-cell ledgers and analysis tables alongside)
- **Superseded record:** [`results/REPORT.md`](../../experiments/veil_ceiling/results/REPORT.md),
  [`VALIDITY_FOLLOWUP.md`](../../experiments/veil_ceiling/results/VALIDITY_FOLLOWUP.md)

## Validity notice: 2026-11 engine review

The [2026-11 engine review](reviews/2026-11-engine-review/README.md)
found that, at commit `952c6b14`, agents never move, the RESOURCES
observation channel is effectively blind, action parameters in YAML are
ignored, and terminal transitions are never stored. Movement, the
RESOURCES channel, YAML action settings
([#1058](https://github.com/Dooders/AgentFarm/issues/1058)), terminal
transitions, and combat and share metrics have since been fixed on
`dev`. Double action logging
([#1060](https://github.com/Dooders/AgentFarm/issues/1060)) has since
been fixed: each agent-step writes one `agent_actions` row.
Every experiment above that depends on foraging, spatial dynamics,
resource perception or death-as-terminal-state is being audited and,
where necessary, re-run on the fixed engine with control arms
(milestone *M1 Validation and re-run* in the remediation project).
Until that audit adds a status column to this page, treat learning and
movement-dependent conclusions from runs before those fixes as
provisional.

## Adding a new experiment

When introducing a new experiment, follow the structure used by the
existing entries:

1. **Create a runner** under `farm/runners/` (or extend an existing
   one). Mirror the patterns in
   [`intrinsic_evolution_experiment.py`](../../farm/runners/intrinsic_evolution_experiment.py)
   or [`evolution_experiment.py`](../../farm/runners/evolution_experiment.py).
2. **Add a CLI driver** under `scripts/run_<experiment>.py` so the
   experiment is reproducible from the command line.
3. **Write documentation** under `docs/research/experiments/<experiment_name>/`
   (or a single `docs/research/experiments/<experiment_name>.md` for smaller
   experiments). Include motivation, configuration reference, output
   artifacts, and at least one reproducible quick-start command.
4. **Link the experiment from this page** under the appropriate
   category, with a one-paragraph summary, status, runner / CLI
   references, and a link to the detailed documentation.
5. **Add tests** under `tests/runners/` and/or `tests/analysis/` for any
   new runner, analysis function, or artifact schema.
6. **Optional:** stamp official outputs with FarmNotary
   (`scripts/notarize_run.py`). Do not include private choice files.
