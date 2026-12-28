# Deep Q-Learning in AgentFarm

## Overview

AgentFarm currently supports DQN through two paths:

1. **Active decision path (recommended):** `DecisionModule` + Tianshou `DQNWrapper`.
2. **Standalone legacy module:** `BaseDQNModule` in `farm/core/decision/base_dqn.py`.

The active path is what gets used when `DecisionConfig.algorithm_type="dqn"` and Tianshou is available.

## Current DQN Stack (Active Path)

### `DecisionConfig` controls algorithm and replay settings

`DecisionConfig` includes DQN parameters (`learning_rate`, `gamma`, `target_update_freq`, epsilon fields), plus replay controls:

- `replay_strategy`: `"uniform"` or `"prioritized"`
- `per_alpha`, `per_beta_start`, `per_beta_end`, `per_beta_steps`, `per_epsilon`

The authoritative defaults are the `LearningConfig` / `default.yaml` values: `gamma=0.95`, `memory_size=2000`, `dqn_hidden_size=24`. `DecisionConfig()` uses the same numbers.

Example:

```python
from farm.core.decision.config import DecisionConfig

config = DecisionConfig(
    algorithm_type="dqn",
    replay_strategy="prioritized",
    learning_rate=1e-3,
    gamma=0.95,
    memory_size=2000,
    dqn_hidden_size=24,
    target_update_freq=500,
    epsilon_start=1.0,
    epsilon_min=0.01,
)
```

### `DecisionModule` initializes `DQNWrapper`

`DecisionModule` builds a per-agent algorithm instance and forwards replay/PER settings into the Tianshou wrapper.

For DQN, the wrapper creates an adaptive Q-network:

- **3D observations** (for example `(C, H, W)`): CNN backbone + MLP head.
- **1D/2D observations**: fully connected MLP.

The default development observation is six channels at `R=6` (`(6, 13, 13)`).
`AdaptiveQNet` keeps the spatial map through three stride-1 convolutions, so
the flatten width is `64 x 13 x 13 = 10,816` before the `h1 = 96` projection
(`dqn_hidden_size=24`). Issue #1236 measured spatial pooling alternatives on
the six-channel default; the unpooled flatten remained the best learning
endpoint on that comparison, so this width is the current measured choice.

`learning.dqn_spatial_avg_pool` (default `false`) can insert
`AdaptiveAvgPool2d((4, 4))` after the convolutions. That shrinks the first
linear layer from `Linear(10816, 96)` to `Linear(1024, 96)`. Leave the flag
off to keep the default fingerprint. Checkpoints are not interchangeable
across the two flatten widths.

### Target network update behavior

In the active Tianshou DQN path:

- `target_update_freq` is used for **hard target sync cadence**.
- `tau` is ignored (and initialization warns); it applies to the standalone legacy module's soft updates.
- The wrapper currently enforces **1-step replay targets** (`n_step` overridden to `1` in the custom replay integration path).

## Replay Buffer and PER

The active wrappers use `PrioritizedReplayBuffer` (`farm/core/decision/algorithms/rl_base.py`), which supports:

- **Copy-on-store** of `state` and `next_state` so live `dense_cache` updates cannot rewrite historical observations.
- **Packed lossless observation storage** with consecutive `next_state` deduplication: each observation is stored as a `+1.0` bitmask plus sparse `(index, float32)` pairs, with a dense float32 fallback when packing would not shrink the payload. Every read unpacks to a newly owned contiguous float32 array, so mutating a returned `state` does not rewrite the stored transition. A non-terminal `next_state` that matches the following stored `state` is kept by reference.
- **Uniform replay** and **prioritized replay** behind one API.
- New transitions inserted with current max priority (or `1.0` initially).
- Sample output that always includes:
  - `indices` (for priority updates)
  - `is_weights` (importance-sampling weights; all ones under uniform replay)
- Beta annealing via `update_beta()` during prioritized training.

Training metrics expose replay diagnostics, including:

- `replay_beta`
- `replay_priority_min`, `replay_priority_max`, `replay_priority_mean`
- `replay_is_weight_mean`

## Training Flow (Active Path)

1. Agent interaction stores transitions through `DecisionModule.update(...)`.
2. Wrapper appends to replay and increments step count.
3. `should_train()` gates updates using:
   - replay length >= `batch_size`
   - first eligible pass as soon as the buffer reaches `batch_size`, even when that store is not a multiple of `train_freq`
   - then every `train_freq` stored transitions after the last training update (`rl_train_freq` is the post-warmup interval)
   - no second update for the same store if deferred training is invoked more than once at the same `step_count`
4. `train_on_batch()` samples replay, trains policy, then updates PER priorities (if enabled).

Deferred simulation training visits only alive agents. Agents that die before the buffer reaches `batch_size`, or on the step their buffer fills, are excluded from learning claims.

## Action Selection

For DQN, `DecisionModule.decide_action(...)` is epsilon-greedy over the enabled
actions, guided lightly by the chromosome action weights:

- **Greedy steps**, with probability `1 - epsilon`, maximize
  `Q + prior_strength * log(max(action_weight, 1e-12))`. `prior_strength`
  defaults to 0.1. At 0, or with an all-zero weight vector, they use Q alone.
- **Exploration steps** are drawn in proportion to the action weights. Set
  `explore_by_action_weight` to `false` to draw them uniformly. If no enabled
  action has a positive weight, the draw is uniform.

Training epsilon starts at `epsilon_start` and is multiplied by `epsilon_decay`
after each decision, down to `epsilon_min`. Evaluation uses `eps_test`
(defaulting to `epsilon_min`) without decaying the training schedule.

Both settings are in the `learning` config. To get the earlier behavior, greedy
on Q alone with uniform exploration:

```yaml
prior_strength: 0
explore_by_action_weight: false
```

Because the weights steer agents even before any training, a claim that learning
helped needs the same run with training off beside it. The `no_learning` control
arm in the cohort runner and the learning evaluation does this.

Other algorithms retain probability-times-weight sampling, and weights-only
agents retain their separate weighted behavior.

## Standalone Legacy DQN Module (`BaseDQNModule`)

`BaseDQNModule` remains available and implements a conventional DQN loop:

- `BaseQNetwork` with LayerNorm + Dropout.
- `deque` replay memory.
- Double-DQN target construction in `train(...)`.
- Soft target updates with `tau`.
- Optional gradient clipping.
- Epsilon-greedy action selection with a small state-action cache.

This module is still useful for direct module-level experiments, but the main agent decision pipeline uses `DecisionModule` + wrappers.

## Notes on Accuracy

- The codebase does **not** currently define `SharedEncoder`, `MoveQNetwork`, or `AttackQNetwork` in the DQN path.
- Agent orchestration has shifted from a monolithic `train_all_modules()` pattern to per-algorithm readiness checks (`train_if_ready` / `should_train`) in the decision layer.
