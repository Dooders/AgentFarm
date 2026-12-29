# Baldwinian vs Lamarckian A/B (Issue #849)

> **Superseded.** The planned re-run of this protocol is replaced by the
> [Inheritance dose ladder](inheritance_dose_ladder.md), which turns the arms into one
> dose and scores food instead of training reward. Its first results are in
> [Stage 1 results](inheritance_dose_ladder_results.md). The scripts below still work.

This protocol runs matched intrinsic-evolution sweeps under two inheritance
modes to quantify when Lamarckian warm-starting is worth potential stability
costs.

Issue: [#849](https://github.com/Dooders/AgentFarm/issues/849)

## Arms

- `baldwinian`: offspring inherit only the hyperparameter chromosome and start
  with a fresh policy.
- `lamarckian`: offspring still inherit chromosome dynamics, and additionally
  attempt compatible policy warm-start from the parent.

## Matrix

- Profiles: `conservative`, `balanced`, `buffered`
- Seeds: `42 7 19 101 137 256`
- Total: `2 × 3 × 6 = 36` runs

## Held fixed

- `num_steps=1000`, `warmup_steps=200`, `snapshot_interval=50`
- Mutation: gaussian, `mutation_rate=0.15`, `mutation_scale=0.10`,
  boundary mode reflect
- Crossover disabled (to isolate inheritance mode)
- `selection_pressure=low`
- Initial diversity: independent mutation (`rate=1.0`, `scale=0.25`)
- Speciation: GMM, `max_k=4`
- `newborn_epsilon=0.2` for the re-run in
  [#1271](https://github.com/Dooders/AgentFarm/issues/1271)
- `batch_size` (32) and `learning_rate` (0.001) genes at their configured values
  for the same re-run (`--fixed-genes batch_size learning_rate`)

## Newborn exploration

Live DQN actions are epsilon-greedy, so inherited weights only affect the
decisions a newborn makes greedily. By default the arms do not start newborns at
the same exploration rate:

| Arm | Exploration rate at birth |
| --- | --- |
| `baldwinian`, `lamarckian`, `p3`, `p4` | the child's `epsilon_start` gene |
| `p2` | the parent's current rate × `--warmstart-plasticity-damping` |

Pass `--newborn-epsilon VALUE` to start every newborn in every arm at `VALUE`.
It replaces the gene and P2's damped rate. The child's `epsilon_decay` and
`epsilon_min` genes still apply from there. The value is saved in each run's
metadata under `policy.newborn_epsilon`.

The re-run uses `0.2`. These figures come from the mutation code with this
protocol's settings. They are not measured from runs, and they ignore selection:

| `newborn_epsilon` | Network's share of the first 10 decisions | First 50 | Random actions in the first 32 |
| --- | ---: | ---: | ---: |
| unset (all arms except `p2`) | 56% | 78% | 8.5 |
| 1.0 | 46% | 74% | 10.2 |
| 0.5 | 72% | 84% | 6.0 |
| **0.2** | **86%** | **88%** | **3.9** |
| 0.1 | 89% | 90% | 3.4 |
| 0.0 | 91% | 90% | 3.1 |

- Going lower gains little, because each child's `epsilon_min` gene (about 0.10 on
  average) takes over after the first decision.
- `p2` keeps close to its usual behavior. Its newborns already start near 0.06.
- It does cost some learning. With `batch_size` held at 32, children train from
  about age 32, and their first batch holds about 4 random actions instead of 8 or 9.
  The cost is the same in every arm.

`analyze_early_life_fitness.py` reports the share of newborn decisions the
network made in each arm over the first 10, 25, 50 and 100 steps of life. Check
that table before reading a fitness gap as an effect of inheritance.

## Fixed genes

`--fixed-genes GENE [GENE ...]` holds genes at their configured value for the whole
run. Founders are not varied in them and children inherit them unmutated. The list
is saved in each run's metadata under `policy.fixed_genes`.

The re-run holds two genes.

**`batch_size` at 32.** A DQN cannot train until its replay holds one
batch, so a mutated `batch_size` also sets the age at which a child starts learning.
Share of children that can have trained by each age, calculated from the mutation
code with this protocol's settings and ignoring selection:

| `batch_size` | Age 10 | Age 25 | Age 50 | Age 100 |
| --- | ---: | ---: | ---: | ---: |
| mutated | 1% | 6% | 14% | 29% |
| held at 32 | 0% | 0% | 100% | 100% |

So ages 10 and 25 now show what a child was born with, and age 50 also includes its
first training.

**`learning_rate` at 0.001.** Mutation noise scales with a gene's full range, so a
mutated learning rate has a median of about 0.17 in children, and 91% are above 0.03.
Adam's first update moves each weight by about the learning rate, so training at those
rates is likely to overwrite inherited behavior at about age 32. This is a calculation,
not a measurement.

The cost is that these runs cannot show how `learning_rate` or `batch_size` evolves.
The per-arm report lists `learning_rate` as "no change". Other learning genes, such as
`gamma` and `target_update_freq`, still mutate.

## Ecology regime and divergence from the gate

The inheritance A/B runs with **reproduction enabled** and a starting
population of 8 independent agents. The two ecology variants differ in how
much the colony can grow:

### Saturated ecology (default, `--population 8 --max-population 32`)

`max_population=32` gives 4× growth headroom. In pilot runs, every seed
fills to the cap early (32/32) and runs as a **crowded, high-churn ecology**
for most of the horizon (see [Issue #963]).

This diverges from the precondition gate
([transferable-signal-budget devlog]), which ran with **reproduction
disabled** in a fixed-8 uncrowded setting. The gate measured a modest
within-life decision-quality signal (~+15–30 net reward at age 10) in an
*uncrowded, no-repro* environment; the A/B measures offspring early-life
fitness in a *saturated colony* where resources and spatial competition
differ.

Practical implication: interpret early-life scores alongside the
**ecology context** table in the analysis output (`ecology_by_arm` in the
JSON, "Ecology context" section in the Markdown). A `saturation_ratio` of
1.0 means every arm ran fully saturated; any comparison is then ecology-matched
by construction, but the regime differs from the gate.

### Low-churn ecology (`--population 8 --max-population 8 --low-churn`)

Setting `max_population = population` (via `--low-churn`) prevents the colony
from growing beyond its starting size. Reproduction can only replace dead
agents, keeping ecology density comparable to the gate regime.

Use this variant when the research question is: *"does the inherited payload
help offspring survive in an uncrowded environment similar to the one where
the parent learned?"*

Use the saturated variant when the research question is: *"does inheritance
help under realistic evolutionary pressure in a full colony?"*

[Issue #963]: https://github.com/Dooders/AgentFarm/issues/963
[transferable-signal-budget devlog]: ../../devlog/2026-06-20-transferable-signal-budget/

## Run commands

**Note:** Results under `experiments/inheritance_ab_pre_fix/` were collected
before a decision-path fix (2026-05-22) that prevented policy weights from
influencing actions. That aggregate is invalid; use a fresh output directory
after the fix lands.

### 1a) Run both arms — saturated ecology (default)

```bash
PYTHONHASHSEED=0 python scripts/run_inheritance_mode_ab.py \
  --output-dir experiments/inheritance_ab \
  --newborn-epsilon 0.2 \
  --fixed-genes batch_size learning_rate \
  --disk-database \
  --resume
```

### 1b) Run both arms — low-churn ecology variant

```bash
PYTHONHASHSEED=0 python scripts/run_inheritance_mode_ab.py \
  --output-dir experiments/inheritance_ab_low_churn \
  --population 8 \
  --low-churn \
  --newborn-epsilon 0.2 \
  --fixed-genes batch_size learning_rate \
  --disk-database \
  --resume
```

### 2) Compare paired deltas (treatment vs Baldwinian baseline)

```bash
python scripts/compare_inheritance_arms.py \
  --baseline-dir experiments/inheritance_ab/baldwinian \
  --baseline-label baldwinian \
  --treatment-dir experiments/inheritance_ab/lamarckian \
  --arm-labels lamarckian \
  --output-dir experiments/inheritance_ab/aggregate
```

## Outputs

- `experiments/inheritance_ab/inheritance_ab_manifest.json`
- Per-arm `sweep_manifest.json` and stable-profile analysis artifacts
- `experiments/inheritance_ab/aggregate/inheritance_ab_summary.json`
- `experiments/inheritance_ab/aggregate/inheritance_ab_summary.md`
- `experiments/inheritance_ab/aggregate/paired_delta_heatmap.png`
- `experiments/inheritance_ab/aggregate/speciation_trajectories_with_arms.png`
- `experiments/inheritance_ab/aggregate/startup_transient_comparison.png`

## Acceptance criteria

Use paired-seed deltas (`treatment - baseline`) with:

- 95% CI excluding zero, and
- sign agreement >= 75%

Primary readouts:

- Performance: `population_mean`, `population_final`
- Stability: `startup_transient.peak_death_rate`,
  `startup_transient.oscillation_amplitude`, `lineage.churn_rate`
- Diversity impact: `speciation_final`, `speciation_slope`
- Mechanism coverage: `warmstart_rate`, `gate_hit_rate` (P4), `blend_alpha` (P4),
  `newborn_greedy_share`

Per-profile recommendation categories (label-aware):

- `net recommend <treatment-label>` (e.g. `net recommend lamarckian`)
- `net recommend <baseline-label>` (e.g. `net recommend baldwinian`)
- `performance win + stability loss`
- `speciation collapse risk`
- `no robust effect`

The classifier consults the metric groups documented above:

- Performance: `population_mean`, `population_final`
- Stability loss: `startup_transient.peak_death_rate`,
  `startup_transient.oscillation_amplitude`, `lineage.churn_rate`
- Speciation collapse: robust negative delta on `speciation_slope`
