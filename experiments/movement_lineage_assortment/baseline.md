# Baseline

**Engine commit:** `b176317fbd56b9804e07056bc9dce2181bd576fe` (`dev`, fetched 2027-01-01)
**Date:** 2027-01-01
**Host:** 4 CPU cores, 15 GiB RAM, Linux 6.12, no GPU used

## Package versions

| Package | Version |
|---|---|
| Python | 3.12.3 |
| torch | 2.16.0+cu132 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| sqlalchemy | 2.1.10 |
| tianshou | 0.5.1 |
| matplotlib | 3.11.2 |

Numbers in this file come from `experiments/_draft/phase0/phase0_report.json`, written by `experiments/_draft/phase0_instrument.py`.

## Determinism

Two development runs, seed 424242, 80 steps, `PYTHONHASHSEED=0`, disk SQLite.

- Digest A: `1d71b42d6287c95c83bad3ac095f9f1d297ff3ef71f743336ba6fd8a1d6894a6`
- Digest B: `1d71b42d6287c95c83bad3ac095f9f1d297ff3ef71f743336ba6fd8a1d6894a6`
- Match: yes

The digest is a SHA-256 of ordered `agent_states` positions, resources, health and age, plus ordered `agent_actions`.

## Basic behaviors

The 80-step determinism run is too short for deaths: the first death in the 200-step speed run is at step 165. Behaviors below are from that 200-step run, seed 424243, except movement, which also holds on the 80-step pair.

| Behavior | Evidence |
|---|---|
| Move | 51 agents changed position. A logged `move` records `position_changed: true` and a step of 8. |
| Eat | 3552 `gather` rows. Sample details show `amount_gathered: 3` and agent resources rising from 4.85 to 7.85. |
| Reproduce | 21 births after step 0. Offspring `genome_id` values look like `agent_<parent>:1`. Code places the child at the parent's position (`farm/core/agent/core.py`). |
| Die | 16 agents have a non-null `death_time`. Census at step 199 is 35. |

All eight actions appear in the 200-step log: attack, communicate, defend, gather, move, pass, reproduce, share.

## Speed

200-step development run, learning on, one process, `cpu_threads` 1:

- Wall time: 38.075 s
- Agent-steps: 8417
- **4.524 ms per agent-step**

The two 80-step runs measured 5.401 and 3.854 ms per agent-step. Planning uses **6 ms per agent-step**, with a further 1.5× margin when converting to wall time. That is faster than the 12 to 15 ms quoted in the brief; this host is the figure that matters.

A 400-step development run that spends most of its time near the cap of 50 agents is about 50 × 400 × 0.006 × 1.5 ≈ 180 s, or 0.05 core-hours.

Phase 0 used 17.120 + 12.218 + 38.075 = 67.413 s, which is 0.019 core-hours.

## What the engine can vary and measure

Development ecology, unless a study says otherwise: 50×50 world, 30 founders (10 System, 10 Independent, 10 Control), `max_population` 50, `gathering_range` 6, `share_range` 30, `attack_range` 20, `max_movement` 8, observation `R` 6, 20 resource nodes placed uniformly at random, DQN learning on with default `prior_strength` 0.1.

Config fields a study can change without touching `farm/core/`, `farm/config/` or checkpoints include `max_movement`, `attack_range`, `share_range`, `gathering_range`, observation radius, founding mix, `max_population`, resource counts and regeneration, `reproduction_chance`, and `curriculum_phases`.

The run database stores:

- `agents`: id, type, birth, death, `genome_id`, generation, birth position
- `agent_states`: per-step position, resources, health, age
- `agent_actions`: action type, target, JSON details
- `resource_states`, `simulation_steps`, `health_incidents`

`genome_id` encodes parentage: founders are `::N`, a child of founder `agent_X` is `agent_X:1`, and later generations nest. Parent IDs are not a separate column.

`run_simulation` accepts `on_environment_ready` and `on_step_end`. Studies should persist disk SQLite (`use_in_memory_db=False`).

Documentation mismatches, resolved in favour of the code:

- `development.yaml` sets `max_steps: 200` and an in-memory database. `run_simulation(..., num_steps=)` uses the caller's horizon. Research runners in prior studies override the database to disk.
- Default YAML `gathering_range` is 30; development overrides it to 6.
- `communicate` delivers inbox messages. The decision module does not read that inbox, so communication is not a policy input on the current path.

## Which past findings stand

The 2026-11 engine review describes commit `952c6b14`. Movement, resource perception, YAML action ranges, terminal transitions, combat and share metrics, and action-row counts have since been fixed. Almost every pre-M0 learning, foraging, cooperation or inheritance claim is a different engine and is a source of ideas, not evidence.

Findings that still stand as current-engine results, with the caveats in their own write-ups:

- Intrinsic thresholds (2026-12-24): scarce ecology crosses a persistence floor. Catalog marks this post-M0.
- Veil ceiling re-run (2026-12-26): leaked cue still shifts observed behaviour, at reduced strength.
- Inheritance dose ladder Stage 1 (2026-12-29): a newborn that starts with more of its parent's learning gathers more early food. Off limits for this iteration.
- Consensus paradigms: a separate ballot world, not this ecology.

Open, unmerged research PRs, also not evidence for a new study:

- [#1394](https://github.com/Dooders/AgentFarm/pull/1394) `research/learning-vs-nolearn`: DQN training raised living census at step 400 by 4.25 agents versus `no_learning`. Follow-up named in that study: raise `max_population` so the cap does not bind.
- [#1395](https://github.com/Dooders/AgentFarm/pull/1395) `research/share-range-census`: cutting `share_range` from 30 to 6 left late census unchanged (0.10 agents). Follow-up named there: whether share range changes turnover, births and deaths.

Off limits: inheritance dose ladder, spatial cooperation experiment (`feature/cooperation-model`, PR #1020), and the two census studies above plus close variants.

Continue: repeated seeds match, and move, eat, reproduce and die are present.
