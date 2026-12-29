# Step profile on the dose ladder's settings (December 2026)

This profile replaces the review's section 3.1 as the current picture of where a step's time goes. It answers [#1367](https://github.com/Dooders/AgentFarm/issues/1367): what costs time in the runs the inheritance dose ladder makes, and is any of it worth moving to native code?

**Verdict: no native rewrite.** Training takes about 75% of a step and already runs in PyTorch's compiled kernels. If every part except training and action choice cost nothing, a step would be about 1.2 times faster.

## What was run

- **Engine:** `dev` at `4bde870`. The profiler is `scripts/profile_ladder.py` (#1370), which runs the ladder's own code.
- **Colonies:** seed 1 in both worlds, 24 founders, a cap of 48, 3,000 steps, training on.
- **Newborn runs:** the finished colony restored, a full-dose newborn of the most trained parent born at home, 50 steps.
- **Settings:** CPU only, one thread, `PYTHONHASHSEED=0`, Python 3.12.16, torch 2.16.0.
- **Machines:** GitHub runners. Headline times and timer shares for each world come from one machine: an AMD EPYC 7763 for `patchy` and an Intel Xeon Platinum 8370C for `spread`. Do not compare speeds between the worlds.
- **Raw results:** attached to [this run](https://github.com/Dooders/AgentFarm/actions/runs/52437232365) until late March 2027.

## Headline times

No profiler attached. Median of 5 runs, with the range.

| Run | Steps | Living agents | ms per step | ms per agent-step |
|---|---|---:|---:|---:|
| `patchy` colony | 100 to 299 | 25.7 | 315.0 (313.5 to 318.0) | 12.25 |
| `patchy` colony | 2799 to 2998 | 18.0 | 241.8 (239.3 to 248.2) | 13.43 |
| `spread` colony | 100 to 299 | 46.3 | 623.9 (607.8 to 647.5) | 13.49 |
| `spread` colony | 2799 to 2998 | 26.4 | 406.5 (392.8 to 418.6) | 15.39 |
| `patchy` newborn run | 50 steps | 19.0 | 240.0 (239.6 to 241.1) | 12.63 |
| `spread` newborn run | 50 steps | 27.0 | 407.1 (403.8 to 414.0) | 15.08 |

The population peaks at step 88 in `patchy` (34 agents) and step 87 in `spread` (48), just before the early steps measured here.

## Share of step time

The first figure is from timers around each part, which slowed colony steps by 2% to 3%. The second is from `py-spy`, sampling a separate run. Time belongs to the innermost part running, so a spatial query made while building an observation counts as spatial index.

| Part | `patchy`, early | `patchy`, late | `spread`, early | `spread`, late |
|---|---:|---:|---:|---:|
| Training, with storing experience | 75.8% / 71.0% | 75.0% / 68.7% | 74.7% / 74.8% | 74.6% / 74.9% |
| Perception and observations | 11.4% / 12.2% | 10.8% / 11.9% | 11.6% / 12.6% | 10.4% / 11.2% |
| Action choice | 5.9% / 7.7% | 7.1% / 10.3% | 7.3% / 6.6% | 8.2% / 7.6% |
| Rest of the agent step | 2.0% / 3.1% | 2.0% / 3.2% | 2.4% / 1.8% | 2.4% / 1.8% |
| Spatial index | 1.5% / 1.8% | 1.5% / 1.4% | 1.5% / 1.4% | 1.5% / 1.4% |
| Database writes | 1.4% / 1.8% | 1.4% / 2.2% | 1.2% / 1.2% | 1.4% / 1.4% |
| Run telemetry | 1.5% / 1.7% | 1.8% / 1.6% | 0.9% / 1.1% | 1.1% / 1.4% |
| Births | 0.3% / 0.6% | 0.0% / 0.4% | 0.2% / 0.2% | 0.0% / 0.0% |
| Deaths, environment update, garbage collection and the rest | 0.2% / 0.2% | 0.2% / 0.2% | 0.2% / 0.2% | 0.3% / 0.2% |

The two methods ran on different CPUs for the colonies, and `patchy` differs most: its samples come from a newer Intel Xeon 6975P-C. In the newborn runs both used one machine and agreed to within about one point on every part.

## Newborn runs

Median of 5 runs, in seconds.

| Stage | `patchy` | Share | `spread` | Share |
|---|---:|---:|---:|---:|
| Read the checkpoint file | 1.39 | 9.9% | 1.54 | 6.6% |
| Rebuild the world and its agents | 0.52 | 3.7% | 1.16 | 5.0% |
| Rest of the setup | 0.07 | 0.5% | 0.08 | 0.3% |
| 50 steps | 12.01 | 85.4% | 20.36 | 87.1% |
| Whole run | 14.06 | 100% | 23.38 | 100% |

Reloading is 12% to 14% of a 50-step run, and less of a longer one. A newborn placed in another colony reads two checkpoints, which was not measured. Restored colonies run without a database, so these runs write nothing.

## Parts above 10%, and the cheapest fix

| Part | Cheapest fix | Issue | Most it could give |
|---|---|---|---|
| Training | Train all the private networks in one batched call | #1328 | 4 times faster if training were free. 1.3 times if training gets 1.5 times faster, the bar #1328 sets for going on |
| Perception | Try the existing `storage_mode: dense`, which skips converting each observation between a sparse and a dense copy. Its saving is not measured, and equal observations are not confirmed | None open | 1.13 times |
| Action choice, above 10% only in the `patchy` late samples | One batched forward pass | #1082 | 1.1 times |
| Reloading, in 50-step newborn runs | Save each agent's replay as one array. Loading now rebuilds about 200,000 small arrays | None open | 1.13 to 1.16 times |

Database writes (#1085) and the spatial index (#1087) are each about 1% to 2% of a step. Neither is worth doing for speed on these runs. Garbage collection is 0.1% or less, so the case for #1366 is memory, not time.

## Native code

- **Training and action choice** are 82% to 83% of a step. Most of that is convolutions, matrix products and gradients that PyTorch already runs in compiled code.
- **Perception** is the only part that is Python-bound, isolated and above 10%. A perfect rewrite of it would make a step 1.13 times faster.
- **Everything else together** is 6% to 7% of a step, spread over many small parts.

Look at this again if #1328 makes training much cheaper, because perception's share would then grow.

## Two other findings

- **The same seed grows a different colony on a different CPU.** Runs on one CPU type matched at every step. Across CPU types, the number of living agents first differed at step 204 in `patchy` and step 140 in `spread`. Re-run a crashed seed on the same type of machine.
- **Adam slowed down late in one run.** Each update's Adam kernel went from 0.9 ms early to 4.2 ms late in `patchy` on the Intel Xeon 6975P-C, and from 0.6 to 1.0 ms in `spread` on the AMD EPYC 7763. Very small numbers building up in Adam's state could cause this, but that has not been tested. A run with `torch.set_flush_denormal(True)` would show it.

## Limits

One seed per world, two windows of 200 steps, and shared cloud machines. cProfile was used only to see inside a part. It put training at 59% to 68%, below both other methods, because it slows Python code more than compiled code.
