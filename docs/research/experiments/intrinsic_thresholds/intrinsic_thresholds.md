# Intrinsic Evolution Thresholds

This experiment asks where an intrinsically evolving population crosses
**wildlife-ecology thresholds**: critical points at which a small change in a
driving variable produces a large, abrupt, and often irreversible change in
persistence, community composition, or evolved strategy.

The design follows the threshold types in
[Thresholds in Wildlife Ecology](https://www.numberanalytics.com/blog/ultimate-guide-thresholds-wildlife-ecology):

| Article concept | AgentFarm driver | What is swept |
| --- | --- | --- |
| Ecological / climate / habitat-quality threshold | `ecological_productivity` | Resource regeneration rate |
| Habitat fragmentation threshold | `habitat_fragmentation` | Isolation of resource patches and loss of usable nodes |
| Population / minimum viable population | `population_mvp` | Founding population size |
| Community / competitive-interaction threshold | `community_mix` | Control-agent fraction in a three-type community |

Selection is intrinsic: each agent carries a `HyperparameterChromosome`,
offspring inherit and mutate it, and the resource world decides which
lineages persist. There is no outer-loop fitness function.

## Question

> As habitat productivity, fragmentation, founding population, or community
> mix is moved along a ladder, where does persistence drop abruptly, do
> evolved gene distributions shift with that drop, and does restoring the
> driver reverse the collapse?

## Protocols

### Sweep

Each driver is held constant for a full intrinsic-evolution run. Across
seeds, the analyzer estimates:

- persistence probability (final population at or above `--mvp-floor`)
- extinction probability
- mean final population
- community type diversity
- mean evolved `learning_rate`
- early-warning variance of the population series

A threshold is reported when persistence falls by at least 0.2 between
adjacent stress-ordered levels, or when persistence first drops below 0.5.
Persistence means the final census is at least `--mvp-floor` (default 5).
A smaller remainder is treated as a collapsed population, matching the
minimum-viable-population idea in the source article.

### Hysteresis

For productivity and fragmentation, three matched arms share a seed:

1. **Healthy control** — driver stays at the healthy value.
2. **Degraded control** — driver stays at the degraded value.
3. **Restore** — healthy → degraded → healthy, in equal thirds of the run.

If the restored population stays near the degraded regime, the crossing is
treated as irreversible (hysteresis). Founding-population and community-mix
sweeps do not use this restore schedule, because dead agents and lost types
cannot be put back by changing a scalar driver.

## Early warning

Each run records trailing-window population variance and lag-1
autocorrelation. In the threshold literature these indicators often rise
before a critical transition, even while mean population still looks stable.

## Quick start

```bash
python scripts/run_intrinsic_threshold_experiment.py \
  --num-steps 200 --seeds 42 7 19 101 137 \
  --output-dir experiments/intrinsic_thresholds

python scripts/analyze_intrinsic_thresholds.py \
  --sweep-dir experiments/intrinsic_thresholds
```

The CLI defaults to five seeds (`42 7 19 101 137`). Fewer than five seeds
emit a warning and record `low_replication_warning` in
`intrinsic_threshold_summary.json`. Pass `--require-min-replicates` to
fail instead of warning. `--smoke` still forces a single-seed matrix.

Inspect the matrix first:

```bash
python scripts/run_intrinsic_threshold_experiment.py --dry-run
```

A short end-to-end check:

```bash
python scripts/run_intrinsic_threshold_experiment.py \
  --smoke --environment testing \
  --output-dir experiments/intrinsic_thresholds_smoke
```

## Artifacts

| File | Contents |
| --- | --- |
| `intrinsic_threshold_summary.json` | Config, per-run metrics, family summaries, hysteresis block |
| `run_manifest.json` | Experiment name, article URL, cell count |
| `<family>/<protocol>/<phase>/driver_*/seed_*/threshold_trajectory.jsonl` | Per-step alive count |
| `<family>/.../threshold_run_metrics.json` | Full metrics for that cell |
| `threshold_persistence.png` | Persistence vs driver (from the analyzer) |
| `threshold_population.png` | Mean final population vs driver |
| `threshold_trajectories.png` | Mean population through time for each sweep level |
| `threshold_hysteresis.png` | Healthy, degraded, and restore trajectories |
| `threshold_early_warning.png` | Rolling variance and lag-1 autocorrelation |
| `threshold_analysis.md` | Human-readable threshold and hysteresis report |

## Default ecology

The default world is intentionally scarce so the ladder can cross a
threshold inside a few hundred steps:

| Setting | Default |
| --- | --- |
| Starting resources per agent | 3 |
| Resource nodes | 8 |
| Regeneration amount | 1 |
| Habitat regeneration rate (non-productivity families) | 0.16 |
| Minimum viable census (`--mvp-floor`) | 5 |
| Allee census (`--allee-census`) | 5 |
| Steps | 200 |

Productivity 0.0 under this ecology collapses a 30-agent founding
population toward a handful of survivors, while 0.16 keeps a larger
census. Below `--allee-census`, reproduction is blocked, so a founding
population under that census cannot replace itself. Raise resources,
lower `--mvp-floor`, or set `--allee-census 0` if you want a gentler
regime.

## Mapping notes

- **Productivity** stands in for climate or habitat quality: lower
  regeneration is a poorer habitat.
- **Fragmentation** removes usable resource nodes and relocates the
  survivors into tighter, more numerous patches. Fragmentation 0 keeps
  all eight nodes. Fragmentation 1 keeps two.
- **MVP** changes only the founding census, split across System,
  Independent, and Control agents. An Allee gate blocks reproduction
  while fewer than `--allee-census` agents are alive.
- **Community mix** holds total founding size fixed and varies the Control
  fraction, with the remainder split between System and Independent agents.

## Observed dynamics run

A development-environment matrix of 400 steps and seeds 42, 7, 19, 3, and
11 is the longer look at the same ecology. The shorter 200-step, two-seed
matrix stopped while several populations were still falling. Productivity,
founding population, and community mix come from that 140-cell matrix.
Fragmentation was remeasured in a 40-cell matrix after the driver began
removing usable resource nodes; relocating the original eight nodes had
left persistence at 1.0.

| Family | What the 400-step matrices showed |
| --- | --- |
| `ecological_productivity` | Persistence rose gradually: 0/5 at 0.08, 1/5 at 0.10, 2/5 at 0.12, 3/5 at 0.14, 5/5 at 0.16. Regeneration 0.0 went extinct in every seed. |
| `population_mvp` | Founding size 3 stayed near 3 and failed in every seed. Founding size 6 persisted in 4/5 seeds and ended near the floor. |
| `community_mix` | A System/Independent founding mix with no Control agents persisted in only 2/5 seeds. A Control-only community persisted, with type diversity 0. |
| Productivity hysteresis | Healthy mean census 7.6, degraded mean 0.0, restored mean 0.2. Restore failed in every seed. |
| `habitat_fragmentation` | Persistence was 5/5 at 0.0, 2/5 at 0.25, and 0/5 from 0.5 through 1.0. Mean final census fell from 7.6 to 0.6. |
| Fragmentation hysteresis | Healthy mean 7.6, degraded mean 0.6, restored mean 1.8. After habitat returned, the restore arm stayed near 2. |

Across families, populations peaked near step 50 and fell hard between
steps 60 and 120. Rolling variance peaked during that drop. On the
fragmentation ladder, higher loss pulled that crash earlier: at
fragmentation 1.0 the mean census was already about 9 by step 50.

## Caveats

- A `--smoke` run only checks that the matrix and analyzer complete. It is
  too short to cross a threshold. Use the default stress ecology and
  several seeds before treating a driver value as a threshold.
- Development runs cap population (`max_population`), which can hide a
  high-productivity boom. Raise the cap when studying the upper end of the
  productivity ladder.
- Fragmentation combines habitat loss with patch isolation. It does not add
  movement barriers. The isolation index is computed on the nodes that
  remain, so it is a layout score rather than a persistence score. In the
  400-step fragmentation matrix the persistence drop tracked habitat loss;
  the isolation index did not rise with the driver.
- Collapse is flagged when the final census is below half the founding
  census. A healthy run that starts at 30 and settles near 8 is therefore
  marked collapsed even when it stays above the persistence floor. Use
  persistence, not the collapse flag, to read the threshold.
- Intrinsic evolution confounds genotype with location and timing. Compare
  distributions across seeds, not one dramatic lineage.

## Devlog

The 400-step dynamics, including the fragmentation remeasure, are written
up in
[Scarce ecology crosses a persistence floor](../../devlog/2026-12-24-intrinsic-thresholds-under-scarce-ecology.md).

## Related runners

- [Intrinsic evolution](../intrinsic_evolution/intrinsic_evolution.md) —
  the underlying in-situ chromosome experiment.
- [Transition-regime workflow](../intrinsic_evolution/transition_regime.md) —
  a resource-buffer sweep around the stable profile, focused on speciation
  modes rather than wildlife-ecology threshold types.
