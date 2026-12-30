# Analysis

**Verdict: Supported**, under the frozen table: the 95% interval excludes zero in the predicted direction.

Enabling DQN training raised the living census at step 400 by 4.25 agents relative to `no_learning` (95% interval 1.78 to 6.72; n = 20 paired seeds). The lower end of that interval, 1.78, is smaller than the pre-registered smallest effect that matters, 3 agents. The `no_learning` arm did not clearly finish above the `random` floor.

Numbers come from `results/results.json`, `results/recompute_primary.json`, `results/robustness.json`, `results/audit.json`, and `results/report_numbers.txt`.

## Primary result

| Quantity | Value |
|---|---|
| Mean census, learning | 22.20 |
| Mean census, no_learning | 17.95 |
| Mean paired difference | 4.25 |
| 95% interval | 1.78 to 6.72 |
| p | 0.0019 |
| Cohen's dz | 0.81 |

The independently written recompute script returned the same mean difference and interval. The manipulation check passed on every main run (`audit.json`).

Three seeds went the other way: 1002 (−9), 1008 (−3), 1013 (−3). Seed 1020 tied at 0.

## Secondary results

These cannot support the primary conclusion.

- Deaths by step 400: learning minus no_learning = −3.50 [−6.02, −0.98].
- Gather share: learning minus no_learning = 0.097 [0.077, 0.117].
- Floor: no_learning minus random = −2.20 [−4.93, 0.53]. The interval includes zero.

## Rival explanations

The design named predictions. It did not pre-register a separate rival verdict rule.

1. Priors already do the work. Predicted: census gap below 3 and similar gather share. Observed: point estimate 4.25, but the interval includes values below 3; gather share differed. The rival is not cleanly ruled out.
2. Behaviour changes without a census change. Predicted: gather or move share differs while the census interval includes zero. Observed: the census interval excludes zero, so this rival's prediction failed.
3. The cap hid a gap. Predicted: many runs finish at 50. Observed: no run had late census 50. Some runs reached a peak census of 50 earlier (`audit.json`).

## Fragility

These checks were required by the research brief after the freeze. They are not extra confirmatory tests.

Leave-one-seed-out kept a positive interval on every omission. Mean differences ranged from 3.89 to 4.95.

Census at step 300: difference 2.55 [0.61, 4.49]. The direction holds. The point estimate is below 3 agents.

## Limits

The lower interval bound is below 3 agents. `no_learning` did not clearly beat `random`. The horizon is 400 steps in the development ecology only.
