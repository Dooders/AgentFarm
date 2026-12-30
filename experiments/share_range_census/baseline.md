# Baseline: the instrument on 2026-12-30

Engine commit: `b176317fbd56b9804e07056bc9dce2181bd576fe` (`dev`, "Merge pull request #1393").
This is the commit every later run in this iteration must stay on until the experiment is finished.

Numbers below come from `experiments/_draft/raw/phase0/phase0_report.json` and `experiments/_draft/raw/phase0/phase0_summary.json`, written by `phase0_instrument.py` and `summarize_phase0.py`.

## Environment

| Item | Value |
|---|---|
| Python | 3.12.3 |
| torch | 2.16.0+cu132 (CUDA not available; CPU only) |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scipy | 1.18.1 |
| tianshou | 0.5.1 |
| Host | 4 CPU threads visible, 15 GiB RAM, about 4.9 GiB available at Phase 0 |
| `PYTHONHASHSEED` | 0 |
| CPU math threads | pinned to 1, matching `run_simulation.py` |

## Determinism

Two development-environment runs, seed `424242`, 80 steps, disk SQLite.

- Digests of `agent_states`, `agent_actions`, `agents` and `resource_states` matched: `2ad6a95f0d7bb5f178e9e87306f649078c6c05f5f4aa1f5bba1484889254c7d9`.
- Wall times differed (23.77 s and 18.92 s). The trajectories did not.

The digest matches the previous iteration's 80-step development run on `959013a8`. The two later `dev` commits only add a dose-mode test.

## Basic behaviors

On the 80-step determinism run (seed 424242):

- Move: 47 of 49 agents that appear in the `agents` table changed position between their first and last recorded state.
- Eat: 378 step-to-step increases in `resource_level`; 1,023 of 1,088 `gather` rows had positive recorded reward.
- Reproduce: 19 births after step 0; 85 `reproduce` action rows.
- Die: 0 deaths in 80 steps.

On the 200-step speed run, same seed:

- 50 of 51 agents moved.
- 21 births after step 0.
- 19 deaths, first at step 147 and last at step 186.
- Final census at step 200: 32.
- Share, attack and communicate rows were present (268, 372, 387).

Death is present. It is late on this seed and this ecology, so a persistence study needs a horizon well past step 150.

## Speed

200-step development run, learning on, 8,530 agent-states:

- Wall time 64.36 s.
- **7.54 ms per agent-step.**

The brief's planning figure of 12 to 15 ms per agent-step is from other machines. The previous iteration measured 19.21 ms on a slower host. Planning uses 7.54 ms, with a 1.5× margin because later training and a busy host can slow a run.

At 7.54 ms, 30 agents for 1,000 steps is about 3.8 minutes if the census stayed at 30. Development `max_population` is 50, so a capped run is slower.

The 4 visible CPUs and ~4.9 GiB free RAM mean at most two learning runs at once without swapping. Core-hour accounting uses wall time of each simulation process, because each process is pinned to one math thread.

Phase 0 simulation wall time: 23.77 + 18.92 + 64.36 = 107.05 s, or 0.030 core-hours.

## What the engine can vary without editing `farm/core/`, `farm/config/` or checkpoints

Study code may construct `SimulationConfig` and change nested fields, attach `IntrinsicEvolutionPolicy`, pass `on_environment_ready` / `on_step_end`, and install the cohort runner's `no_learning` or `random` control by the same hook pattern.

Useful causes:

- Learning on, `no_learning` (DQN still chooses with `prior_strength` 0.1 and action-weight exploration), or `random`.
- Founding mix and counts of System / Independent / Control agents.
- Resource regeneration, node counts, world size, `gathering_range`, `share_range`, `attack_range`, `max_movement`.
- Observation radius `R`. Development leaves `observation` unset, so the engine default `ObservationConfig.R = 6` applies.
- `curriculum_phases`, which can withhold share, attack or reproduce.
- `prior_strength` and `explore_by_action_weight`.
- Intrinsic-evolution mutation, crossover and reward-gene diversity. Inheritance-dose and spatial-cooperation studies are off limits.

Development defaults that matter for local interaction: 50×50 world, `gathering_range` 6, `share_range` 30, `attack_range` 20, `max_population` 50.

Useful measures, from the run database:

- Census, births, deaths, positions, resource levels, health.
- Action rows: move, gather, share, attack, defend, reproduce, communicate, pass.

## Documentation and code

- `development.yaml` sets `use_in_memory_db: true`. Nested field is `config.database.use_in_memory_db`. A flat setattr on `SimulationConfig` is ignored.
- `SimulationConfig.max_population` does not exist; the live field is `config.population.max_population`.
- `SimulationConfig.observation` is `None` on the development load. Code default `R = 6` is what runs.
- Engine review (2026-11) describes commit `952c6b14`. Movement, perception, YAML action settings and terminal transitions have since been fixed. Trust the current code and `engine-changes.md`.

## Which past findings stand

Use a result as evidence only if it was produced after every relevant row in `engine-changes.md`.

Still usable as evidence, with their stated limits:

- Consensus paradigms: a separate ballot world, not this ecology.
- Rabbit's Foot: design only, no engine result.
- Intrinsic thresholds (2026-12-24): marked unaffected by the M0 audit. Later rows still change learning trajectories (`#1258` onward), so treat gene-evolution claims from that post as needing a current-engine check. Persistence floors under scarce food are the part least tied to later DQN-choice changes, and even those runs predate `#1300` / `#1356` / `#1361`.
- Veil ceiling re-run of 2026-12-26: a separate world. Its own defection-rule correction is already in that re-run.
- Inheritance dose ladder Stage 1 (2026-12-29): current-engine result, and off limits for this iteration.

Not evidence on this engine (ideas only):

- Almost every foraging, learning, inheritance and intrinsic-goal devlog before the 2026-11 fixes, including "when every agent has a different goal" (2026-06-09) and "is the DQN actually learning?" (2026-05-16).
- The previous iteration (`research/learning-vs-nolearn`, PR 1394): unmerged, and a different study. Its numbers are not evidence for a new question. Its suggested next question is one Phase 1 candidate.

Continue: repeated seeds match, and move, eat, reproduce and die are present.
