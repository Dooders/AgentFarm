# Engine changes that affect run comparability

This log records merges on `dev` that change simulation semantics, recorded
metrics, learning, or the software stack those runs depend on. Use it to decide
whether two runs can be compared.

The 2026-11 engine review measured commit `952c6b14`. Runs from before a row
below are not comparable with runs from after that row for the experiments
named in the row. Test-only and documentation-only merges are omitted unless
they are listed because a follow-up changed behaviour.

Dates are merge dates on `dev`.

Pull requests into `dev` that carry `allow-fingerprint-change`, or that change
guarded simulation, learning, checkpoint, or config files, must add a row to
the table below. Pure refactors can opt out with the `no-engine-change-note`
label. See [Continuous integration](../guides/continuous-integration.md).

## How to use this log

1. Note the `dev` commit (or merge) each run used.
2. Find every row whose merge landed after the earlier run and on or before the later run.
3. If any of those rows lists an experiment class you care about, treat the runs as different engines.

A matching fingerprint (`scripts/fingerprint_simulation.py`) means the default
development trajectory is unchanged. It does not prove that recorded metrics,
evolution search, or GPU placement stayed the same.

## Changes since the 2026-11 review

| Merged | PR | What changed | Results | Experiments affected |
|---|---|---|---|---|
| 2026-11-03 | [#1096](https://github.com/Dooders/AgentFarm/pull/1096) | Movement now goes through `MovementComponent`. Agents can change position. `max_movement` from the simulation config is applied. | Changes positions, encounters, and every downstream learning signal. | Any run that assumed agents forage, fight, or share in space. Stationary-agent write-ups from before this merge are a different engine. |
| 2026-11-03 | [#1098](https://github.com/Dooders/AgentFarm/pull/1098) | Movement-limit checks tolerate coordinate rounding at large positions. | Changes only worlds whose coordinates are large enough for subtraction error to exceed `max_movement`. Default maps are unaffected. | Runs on very large coordinate ranges. |
| 2026-12-22 | [#1115](https://github.com/Dooders/AgentFarm/pull/1115) | RESOURCES observation layers are built at the observation-window radius, so the channel is no longer cropped as if an 11×11 layer were the whole world. | Changes observations, and therefore learning and any policy that used the RESOURCES channel. | Learning runs and any analysis of resource perception. Corner cells of the square window were still missed until the later square-window fix. |
| 2026-12-22 | [#1135](https://github.com/Dooders/AgentFarm/pull/1135) | `AgentCore.metrics_service` is exposed, so attack and share actions record combat and share counters. | Fingerprint unchanged. Recorded combat and share metrics change from always zero to live counts. | Analyses that read combat encounters, resources shared, or `attack` / `share` metrics. |
| 2026-12-22 | [#1153](https://github.com/Dooders/AgentFarm/pull/1153) | Every death stores one `done=True` transition and trains on it. Off-turn deaths use the last observation as both state and next state with action `pass`. | Changes replay contents and learned values after the first death. | Learning runs in which agents die. |
| 2026-12-23 | [#1155](https://github.com/Dooders/AgentFarm/pull/1155) | Metabolic cost in the training reward is an explicit flag, default `True`, matching the previous default reward. | Default runs unchanged. A run that sets `include_metabolic_cost` to `False` is a different reward. | Only runs that turn the flag off. |
| 2026-12-23 | [#1157](https://github.com/Dooders/AgentFarm/pull/1157) | The evolvable `memory_size` gene is capped from the observation footprint (20,000 at default `R=6`) and encoded on a log scale. YAML default `learning.memory_size: 2000` is unchanged. `research.yaml` `memory_size` moved from 50,000 to 20,000. | Default non-evolution runs unchanged. Evolution search and the research profile change. | Intrinsic evolution, chromosome mutation, and research-profile runs that previously allowed `memory_size` up to 1e6 or 50,000. |
| 2026-12-23 | [#1159](https://github.com/Dooders/AgentFarm/pull/1159) | Injected decision modules must match the capped replay capacity. Stored Tianshou observations are coerced to float32. | Can change restored or injected learners, and float64 observation paths. Default float32 runs stay on the same storage width. | Checkpoint restore, supplied decision modules, and any path that stored float64 observations. |
| 2026-12-23 | [#1160](https://github.com/Dooders/AgentFarm/pull/1160) | Evolved `memory_size` and `batch_size` are copied onto `rl_buffer_size` and `rl_batch_size`, which the live Tianshou path reads. | Changes offspring and initial-diversity learners whose chromosomes changed those genes. | Intrinsic evolution, reproduction, and initial diversity. |
| 2026-12-23 | [#1162](https://github.com/Dooders/AgentFarm/pull/1162) | Initial-diversity rebuilds keep reward genes. A radius cap that shrinks the buffer below the batch now lowers the batch instead of raising. | Changes diversity seeding and agents whose observation radius shrinks the replay cap. | Initial diversity and large-`R` evolution runs. |
| 2026-12-23 | [#1163](https://github.com/Dooders/AgentFarm/pull/1163) | Dependency upgrade: Python floor 3.11, Tianshou 0.5.1, torch 2.16.0, NumPy 2.4/2.5, and related pins. | The fingerprint matched against the previous `dev` when both sides used the new lock. Absolute timings and any library-sensitive numeric path can still differ from runs on the old stack. | Every run compared across the upgrade. Record the lockfile or package versions with the run. |
| 2026-12-23 | [#1169](https://github.com/Dooders/AgentFarm/pull/1169) | Replay storage copies observations instead of keeping views of a reused buffer. | Changes learning: historical transitions keep the observation from the time they were stored. | Learning runs. |
| 2026-12-23 | [#1170](https://github.com/Dooders/AgentFarm/pull/1170) | Replay copies on store into a float32 ring and deduplicates a consecutive `next_state` with the following `state`. | Changes learning runs. Training-off fingerprints stayed the same in the PR comparison; training-on fingerprints changed. | Learning runs. |
| 2026-12-23 | [#1173](https://github.com/Dooders/AgentFarm/pull/1173) | Replay restore validates observation shapes before clearing the live buffer, and writes stored PER priorities directly. | Changes checkpoint and transfer restore. Fresh runs that never restore replay are unaffected. | Lamarckian restore, checkpoint reload, and replay transfer. |
| 2026-12-23 | [#1174](https://github.com/Dooders/AgentFarm/pull/1174) | Learning stores the cloned pre-action observation, even if perception refreshes the live tensor during the action. | Changes learning runs whose observation changed mid-step. | Learning runs. |
| 2026-12-23 | [#1179](https://github.com/Dooders/AgentFarm/pull/1179) | Follow-up tests that stored replay rows own their memory and are not views of `dense_cache`. | No production-code change. | None. Listed so the #1167 series is complete. |
| 2026-12-23 | [#1182](https://github.com/Dooders/AgentFarm/pull/1182) | Tianshou policies are built on the device resolved from `SimulationConfig.device`. `cpu_threads` stays 1 and is not reapplied per agent. | CPU fingerprints matched. GPU hosts now place the learner on the configured device, so GPU learning runs are a different engine from earlier CPU-only wrapper runs. | GPU learning runs, and any comparison of a GPU run with a run from before this merge. |
| 2026-12-24 | [#1183](https://github.com/Dooders/AgentFarm/pull/1183) | YAML action parameters reach gather, attack, share, and defend through `ActionConfig`. Default `max_gather_amount` is 3. `curriculum_phases` restrict enabled actions. | Changes default trajectories. Fingerprint diverges from the previous `dev`. | Any run that trusted YAML ranges, `max_gather_amount: 3`, or early-phase action restrictions. |
| 2026-12-24 | [#1189](https://github.com/Dooders/AgentFarm/pull/1189) | Default `curriculum_phases` is empty, so every action stays enabled unless a config turns a curriculum on. | Changes default trajectories. Fingerprint diverges from the previous `dev`. | Default and development runs. Explicit curricula, including the research profile, still restrict actions. |
| 2026-12-24 | [#1191](https://github.com/Dooders/AgentFarm/pull/1191) | `ExperimentRunner` seeds iteration `i` with `base_seed + i`, applies nested config variations, and analyses the `simulation_{id}.db` file it wrote. | Default `run_simulation` fingerprints stay the same. Multi-iteration ExperimentRunner and `Research.run_experiment` studies change: iterations diverge and analysis output is produced. | ExperimentRunner studies, research-project experiments, and any write-up that treated N iterations as N copies of one seed. |
| 2026-12-24 | [#1193](https://github.com/Dooders/AgentFarm/pull/1193) | Replay, learning logs, collector rollouts, and `Environment.step` use the live policy's registry action index instead of `ActionType` values. | Training-off fingerprints matched. Training-on fingerprints diverged at step 40 after the first updates. | Default DQN learning runs, and any analysis that interpreted stored or logged action indices as `ActionType` values. |
| 2026-12-24 | [#1195](https://github.com/Dooders/AgentFarm/pull/1195) | Each agent-step writes one `agent_actions` row. The executed action, core details, and learning metadata share that row. | Fingerprint matched. Recorded `agent_actions` counts and any analysis that counted those rows change: totals are about half the previous doubled values. | Analyses of saved DBs that count, group, or threshold `agent_actions`, including combat, share, and learning-experience queries. |
| 2026-12-24 | [#1197](https://github.com/Dooders/AgentFarm/pull/1197) | Recorded `total_reward` is the cumulative training reward from `AgentCore._calculate_reward`. `RewardComponent` and action helpers no longer write a second total. | Fingerprint matched. Recorded `agent.total_reward` and `agent_states.total_reward` change to the training sum. | Analyses of reward over time, early-life fitness, and any write-up that treated `agent_states.total_reward` as the RL signal. |
| 2026-12-24 | [#1199](https://github.com/Dooders/AgentFarm/pull/1199) | `DecisionConfig`, chromosome defaults, factory fallbacks, and Tianshou DQN fallbacks now use the `LearningConfig` / `default.yaml` values `gamma=0.95`, `memory_size=2000`, `dqn_hidden_size=24`. | Default `SimulationConfig` fingerprints matched. Direct `DecisionConfig()` and factory paths that previously used 0.99 / 10000 / 64 now train with the YAML learner. | Direct `DecisionConfig()` construction, `AgentComponentConfig.default()`, factory agents created without a simulation config, and any write-up that assumed the old 0.99 / 10000 / 64 defaults. |
| 2026-12-24 | [#1201](https://github.com/Dooders/AgentFarm/pull/1201) | `ddqn`, PPO, A2C, SAC, and DDPG raise `ValueError` naming the missing trainer. Live RL stays on `dqn`. | Default `dqn` fingerprints matched. Runs that selected a refused algorithm now fail at config construction instead of running a random or untrained policy. | Only runs that set `algorithm_type` to `ddqn`, `ppo`, `a2c`, `sac`, or `ddpg`. |
| 2026-12-24 | [#1203](https://github.com/Dooders/AgentFarm/pull/1203) | Default non-memmap RESOURCES observations fill the square Chebyshev window, including corners, and no longer clamp a resource at `R+1` onto the edge. Default HYBRID storage persists and decays `KNOWN_EMPTY`. | Changes observations, and therefore learning and any policy that used RESOURCES or `KNOWN_EMPTY`. Training fingerprints diverge from the previous `dev`. | Learning runs, default development runs, and any analysis of resource perception or known-empty memory. Memmap resource runs already filled the square window. |
| 2026-12-24 | [#1205](https://github.com/Dooders/AgentFarm/pull/1205) | A starvation death or an off-turn death before the agent acts writes one `pass` row to `agent_actions`, if that agent was alive at the start of the step. A death after the agent already acted, including through `Environment.step`, keeps the executed-action row. A child born during the step and killed before its first turn writes no row. | Fingerprint matched against the previous `dev`. Recorded `agent_actions` counts rise by one row per death that previously wrote none. | Analyses that count, group, or threshold `agent_actions`, including runs with starvation or combat deaths. |
| 2026-12-27 | [#1300](https://github.com/Dooders/AgentFarm/pull/1300) | Default observation channels dropped from 13 to 6 (`SELF_HP`, `ALLIES_HP`, `ENEMIES_HP`, `RESOURCES`, `VISIBILITY`, `KNOWN_EMPTY`). The global registry stays at 13. Enabling `GOAL` or `LANDMARKS` without a world source raises at environment creation. | Changes observation shape, conv input, replay payload, and default trajectories. Smaller default observations also raise the default per-agent replay `memory_size` cap by about 2×. Existing 13-channel replay buffers will not load with the 6-channel default. Pre-#1300 checkpoints that stored all 13 registry names restore with `GOAL`/`LANDMARKS` left as zero planes and a warning when no world source is configured. Runs with different channel sets are not directly comparable and cannot share weights or replay. | Default development and learning runs, checkpoint restore, replay analysis, and any comparison across the 13-channel and 6-channel defaults. |
| 2026-12-27 | [#1303](https://github.com/Dooders/AgentFarm/pull/1303) | `KNOWN_EMPTY` now shifts egocentrically when an agent moves. Previously observed empty cells translate by `(-dx, -dy)` in the local window, decay by `gamma_known`, and can appear as decayed memory in the corners of the `(S, S)` window. | Changes default observation tensors and trajectories. Fingerprint diverges from the previous `dev`. The PR requires `allow-fingerprint-change`. Pre-merge `KNOWN_EMPTY` experiment results are not directly comparable with post-merge results. | Default development and learning runs, and any analysis of known-empty memory. |
| 2026-12-27 | review follow-up | `KNOWN_EMPTY` is reprojected from world cells after movement or turning, including non-right-angle orientations. Legacy unsourced `GOAL`/`LANDMARKS` restore is limited to the pre-#1300 13-channel layout. | Default 0° movement still matches the previous integer shift. Diagonal facings no longer accumulate rounding drift. | Known-empty memory, checkpoint restore, and custom `GOAL`/`LANDMARKS` runs. |
| 2026-12-27 | [#1334](https://github.com/Dooders/AgentFarm/pull/1334) | Intrinsic-evolution checkpoints save each agent's epsilon and learning rate. Before, a resumed run put every agent back at its `epsilon_start` gene, and `p2` children lost their damped learning rate. | Uninterrupted runs are unchanged. | Intrinsic-evolution runs that were resumed from a mid-run checkpoint, including inheritance sweeps run with `--resume`. |

## M0 gate on `dev`

A 200-step development run on `dev` at `66906938`, after #1205, meets the M0
exit criterion: 53 agents moved, the RESOURCES channel maximum was
`0.9422590732574463`, all 15 deaths stored one `done=True` transition, and
9424 agent-steps wrote 9424 distinct `(step, agent)` `agent_actions` rows.
Attack and share rows were present. `tests/integration/test_engine_semantics.py`
has no remaining xfail markers, and that suite passed.

`KNOWN_EMPTY` now reprojects into the current egocentric window when an agent
moves or turns. Other DYNAMIC maps that are supplied as world layers stay
aligned by cropping the world grid at the agent's new position.

When a later merge closes an open item, add a row to the table above.

## Related pages

- [Engine review (2026-11)](reviews/2026-11-engine-review/README.md)
- [Deterministic simulations](../guides/deterministic-simulations.md)
- [Experiments catalog](experiments-catalog.md)
