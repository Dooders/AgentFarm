# Learning versus no learning: design

This page is the frozen design for the study `learning_vs_nolearn`. It is written before the main runs. Pilot seeds are not evidence.

## Question

In the AgentFarm development ecology, with action-weight priors left on, does enabling DQN training change the living census at step 400 relative to the same seeds with training disabled?

## Arms

| Arm | What changes | What stays fixed |
|---|---|---|
| `learning` | DQN training updates stay enabled | Development config, seed, horizon, priors |
| `no_learning` | Training updates disabled; action choice still uses the DQN, `prior_strength` 0.1, and action-weight exploration | Same as `learning` |
| `random` | Uniform random choice among enabled actions; training disabled | Same ecology and seed |

The same seeds are used in every arm. The only intended difference between `learning` and `no_learning` is whether gradient updates run.

## Controls

`no_learning` is required because action weights steer untrained agents. `random` is a floor: if `no_learning` does not finish above `random`, the no-learning policy is a weak control.

## Manipulation check

At the last step, every living agent in `learning` must have `algorithm.training_enabled` true. Every living agent in `no_learning` and `random` must have it false. If a run is extinct, the check uses the last snapshot that still had living agents. If the check fails, the verdict is “No verdict: the test did not happen”.

## Primary measure

- Formula: number of rows in `agent_states` with `step_number == 400`.
- Source: the run SQLite database written by `run_simulation`.
- Window: step 400.
- Extinct population: census 0.
- Cap: development `max_population` is 50. Runs at the cap are kept.

## Analysis

Paired t-test from `farm.stats.paired_ttest` on seed-level census, learning minus no-learning. Report the mean difference, 95% interval, and paired Cohen’s `dz`. One primary comparison, so no Holm correction.

Secondary, labeled as secondary:

1. Deaths by step 400, learning minus no-learning.
2. Gather share of all `agent_actions` rows, learning minus no-learning.
3. No-learning census minus random census.

## Exclusion

A run is excluded only if it crashes twice on the same arm and seed, or if its saved config does not match the design (seed, disk database, gathering range 6). Exclusion does not depend on the census.

## Seeds and sample size

- Pilot seeds, never reused: 9101, 9102, 9103, 9104, 9105.
- Main seeds: 1001 through 1020 (20 paired seeds). The pilot paired-difference SD was 2.68 agents. A normal approximation for 80% power to detect 3 agents gave 7 seeds; 20 is the rounded-up plan because five pilot seeds estimate variance poorly.
- Engine commit: `959013a8ff87cbf69033cd7f07cad1c805560a17`.

## Smallest effect that matters

3 agents on the paired mean difference. Three is 10% of the founding census of 30.

## Verdict table

The first matching row is the verdict.

| Primary result | Verdict |
|---|---|
| The manipulation check fails | No verdict: the test did not happen |
| The whole interval lies closer to zero than 3 agents | No effect that matters |
| The interval excludes zero in the predicted direction (learning higher) | Supported |
| The interval excludes zero in the other direction | Contradicted |
| Anything else | Unclear |

## Reviewer objections

1. **The untrained DQN is not a blank policy.** Accepted: that is why `no_learning` keeps the priors. The claim is about training updates, not about the presence of a network.
2. **Move is random-direction, gather auto-targets.** Accepted as a limit. Learning can still change which action is chosen.
3. **Share range 30 on a 50×50 map is nearly global.** Accepted as a limit of the development ecology.
4. **400 steps may be short for DQN.** Accepted as a limit. Phase 0 saw deaths from step 147, so 400 steps covers the first crash window.
5. **The cap at 50 can hide a gap.** Accepted. The analysis will report how many runs finish at 50.

## Commands

```bash
PYTHONHASHSEED=0 python experiments/learning_vs_nolearn/run_pilot.py
PYTHONHASHSEED=0 python scripts/run_learning_vs_nolearn.py --arm learning --seed 1001 --output-dir experiments/learning_vs_nolearn/raw/main/learning__1001
```
