# Baseline: the instrument on 2026-12-29

Engine commit: `959013a8ff87cbf69033cd7f07cad1c805560a17` (`dev`, "Merge pull request #1390").
This is the commit every later run in this iteration must stay on until the experiment is finished.

Numbers below come from `experiments/_draft/raw/phase0_report.json` and `experiments/_draft/raw/phase0_summary.json`, written by `phase0_instrument.py` and `summarize_phase0.py`.

## Environment

| Item | Value |
|---|---|
| Python | 3.12.3 |
| torch | 2.16.0+cu132 (CUDA not available; CPU only) |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scipy | 1.18.1 |
| tianshou | 0.5.1 |
| Host | 4 CPU threads visible, 15 GiB RAM, about 5 GiB available at Phase 0 |
| `PYTHONHASHSEED` | 0 |
| CPU math threads | pinned to 1, matching `run_simulation.py` |

## Determinism

Two development-environment runs, seed `424242`, 80 steps, disk SQLite.

- Digests of `agent_states`, `agent_actions`, `agents` and `resource_states` matched: `2ad6a95f0d7bb5f178e9e87306f649078c6c05f5f4aa1f5bba1484889254c7d9`.
- Wall times differed (53.35 s and 64.70 s). The trajectories did not.

A first attempt wrote no database because `use_in_memory_db` and `persist_db_on_completion` were set as flat attributes on `SimulationConfig`. Those settings live on `config.database`. The saved `config.json` from the failed attempt still showed `database.use_in_memory_db: true`. Later scripts must set the nested fields and then read the saved config.

## Basic behaviors

On the 80-step determinism run (seed 424242):

- Move: 47 of 49 agents that appear in the `agents` table changed position between their first and last recorded state.
- Eat: 378 step-to-step increases in `resource_level`; 1,023 of 1,088 `gather` rows had positive recorded reward.
- Reproduce: 19 births after step 0; 85 `reproduce` action rows.
- Die: 0 deaths in 80 steps.

On the 200-step speed run, same seed:

- 19 deaths, first at step 147 and last at step 186.
- Final census at step 200: 32.
- Share, attack and communicate rows were present (268, 372, 387).

Death is present. It is late on this seed and this ecology, so a persistence study needs a horizon well past step 150.

## Speed

200-step development run, learning on, 8,530 agent-states:

- Wall time 163.87 s.
- **19.21 ms per agent-step.**

The brief's planning figure of 12 to 15 ms per agent-step is from other machines. This host is slower. Planning uses 19.21 ms.

At that rate, 30 agents for 1,000 steps is about 9.6 minutes if the census stayed at 30. Development `max_population` is 50, so a capped run is slower.

The 4 visible CPUs and ~5 GiB free RAM mean at most two learning runs at once without swapping. Core-hour accounting uses wall time of each simulation process, because each process is pinned to one math thread.

Phase 0 simulation wall time: failed 80-step attempt ~76 s, plus 53.35 + 64.70 + 163.87 s. About 0.10 core-hours.

## What the engine can vary without editing `farm/core/`, `farm/config/` or checkpoints

Study code may construct `SimulationConfig` and change nested fields, attach `IntrinsicEvolutionPolicy`, pass `on_environment_ready` / `on_step_end`, and install the cohort runner's `no_learning` or `random` control by the same hook pattern.

Useful causes:

- Learning on, `no_learning` (DQN still chooses with `prior_strength` 0.1 and action-weight exploration), or `random`.
- Founding mix and counts of System / Independent / Control agents.
- `agent_parameters` share and attack weights, which still bias those two actions unless a chromosome overrides them.
- Resource regeneration, node counts, world size, `gathering_range`, `share_range`, `attack_range`, `max_movement`.
- Observation radius `R` and the enabled channel list.
- `curriculum_phases`, which can withhold share, attack or reproduce.
- `prior_strength` and `explore_by_action_weight`.
- Intrinsic-evolution mutation, crossover and reward-gene diversity. Inheritance-dose and spatial-cooperation studies are off limits.

Useful measures, from the run database:

- Census, births, deaths, positions, resource levels, health.
- Action type counts and recorded action rewards.
- Resources shared and combat, after the metrics-service fix.

## What the code already decides

These are implementation facts, not findings:

- `move` picks a random cardinal direction. The policy chooses whether to move, not where. `max_movement` is 8, so a 50×50 development map is crossed in a few successful moves.
- `gather`, `share` and `attack` auto-target: nearest resource, poorest neighbour in `share_range`, nearest agent in `attack_range`.
- Development `gathering_range` is 6. Default YAML `gathering_range` is 30. Development does not override `share_range`, which stays 30. On a 50×50 map, sharing is nearly global.
- Default observations have six channels: `SELF_HP`, `ALLIES_HP`, `ENEMIES_HP`, `RESOURCES`, `VISIBILITY`, `KNOWN_EMPTY`. `R` defaults to 6.
- `communicate` writes `resource_level` and position into neighbours' inboxes. `CommunicationComponent.get_messages` is unused outside tests. Inbox contents do not enter the observation or the decision. A claim that communication coordinates foraging would be testing a missing wire.
- DQN greedy choices mix Q-values with chromosome action weights at `prior_strength` 0.1, and exploration draws from those weights. A learning claim needs a `no_learning` arm.
- Default reproduction copies the parent chromosome. Mutation and crossover run only when an evolution policy is attached.
- Since #1356 and #1361, default learning trajectories differ from every earlier `dev` commit.

Documentation mismatches noted:

- `farm/core/action.py` module docstring still says sharing range 30 and gathering range from config; development gathering range is 6, which matches `development.yaml` and the saved run config.
- `communicate_action` docstring says neighbours can use the message for sharing decisions. No decision or observation path reads the inbox.
- The 2026-11 review speeds (about 3.8 ms per agent-step) describe the pre-fix engine and a different observation stack.

## Which past findings still stand

Rule: a result from before a relevant row in `docs/research/engine-changes.md` is a different engine. It can suggest a question. It is not evidence.

Still usable as evidence, with their own limits:

- Consensus paradigms: a separate ballot world, not the foraging engine.
- Veil ceiling, 2026-12-26 re-run: a separate grid world. The corrected report replaces the 2026-09-11 run.
- Inheritance dose ladder Stage 1, finished 2026-12-29: current engine, and off limits for this iteration.
- Intrinsic thresholds, 2026-12-24: post-M0, so movement and perception were already fixed. Later rows (#1258, #1261, #1264, #1300, #1303, #1356, #1361) changed default learning trajectories. Treat the published numbers as a previous engine.

Ideas only, not evidence:

- Every foraging, learning, inheritance, intrinsic-goal, gene-flow and seed-sweep devlog from 2026-04 through 2026-07.
- The 2026-05-16 claim that late-versus-early decision quality barely improved.
- The 2026-06-09 claim that heterogeneous intrinsic goals cut population by about 40%.
- One of a Kind and other catalog case studies that predate the M0 fixes.

Open gaps that the catalog does not close on the current engine:

- Whether DQN learning changes group persistence once action-weight priors already steer untrained agents.
- Whether the invalidated intrinsic-goal collapse returns when agents can move and see food.
- Whether observation radius changes group outcomes when gather targeting does not use that radius.
- Whether withholding attack, or changing the founding type mix, changes persistence.

## Continue

Repeated seeds matched. Move, eat, reproduce and die are present. Phase 0 is complete.
