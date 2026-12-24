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
| Habitat fragmentation threshold | `habitat_fragmentation` | Isolation of resource patches |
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
  --num-steps 200 --seeds 42 7 19 \
  --output-dir experiments/intrinsic_thresholds

python scripts/analyze_intrinsic_thresholds.py \
  --sweep-dir experiments/intrinsic_thresholds
```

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
- **Fragmentation** relocates resource nodes into tighter, more numerous
  patches, leaving unused gaps between islands.
- **MVP** changes only the founding census, split across System,
  Independent, and Control agents. An Allee gate blocks reproduction
  while fewer than `--allee-census` agents are alive.
- **Community mix** holds total founding size fixed and varies the Control
  fraction, with the remainder split between System and Independent agents.

## Observed default run

A development-environment matrix of 200 steps and seeds 42 and 7
(52 cells) crossed two persistence thresholds:

| Family | Crossing | Evidence |
| --- | --- | --- |
| `ecological_productivity` | Persistence fell from 1.0 at regeneration 0.16 to 0.0 at 0.08 and below | Mean final census 8.5 at 0.16; extinction at 0.0 and 0.02 |
| `population_mvp` | Persistence fell from 1.0 at founding size 6 to 0.0 at founding size 3 | Founding 3 stayed at 3 under the Allee gate; founding 6 ended near 14 |
| Productivity hysteresis | Restoring regeneration after a zero-regeneration interval did not recover the healthy census | Healthy 8.5, degraded 0.0, restored 1.5; irreversible under the 50% rule |

Fragmentation and community mix kept persistence at 1.0 in that matrix.
Full fragmentation lowered mean final census from 8.5 to 6.5, and a
Control-only community dropped type diversity to 0. Those are weaker
responses than the productivity and MVP crossings.

## Caveats

- A `--smoke` run only checks that the matrix and analyzer complete. It is
  too short to cross a threshold. Use the default stress ecology and
  several seeds before treating a driver value as a threshold.
- Development runs cap population (`max_population`), which can hide a
  high-productivity boom. Raise the cap when studying the upper end of the
  productivity ladder.
- Fragmentation is a spatial isolation treatment on resource nodes. It does
  not add movement barriers; isolation acts through travel distance to food.
  With the default eight resource nodes, the isolation index can stay nearly
  flat even when the layout changes.
- Intrinsic evolution confounds genotype with location and timing. Compare
  distributions across seeds, not one dramatic lineage.

## Related runners

- [Intrinsic evolution](../intrinsic_evolution/intrinsic_evolution.md) —
  the underlying in-situ chromosome experiment.
- [Transition-regime workflow](../intrinsic_evolution/transition_regime.md) —
  a resource-buffer sweep around the stable profile, focused on speciation
  modes rather than wildlife-ecology threshold types.
