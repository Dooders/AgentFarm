# M1-A audit matrix: findings since the Aug 2025 component refactor

Issue: [#1069](https://github.com/Dooders/AgentFarm/issues/1069) (M1-A).
Epic: [#1052](https://github.com/Dooders/AgentFarm/issues/1052).
This page is the audit table required **before** any re-run
([#1071](https://github.com/Dooders/AgentFarm/issues/1071)).
Publishing a catalog status column and a public devlog summary is
[#1072](https://github.com/Dooders/AgentFarm/issues/1072); this file does
not edit published devlogs, `experiments/`, `results/`, `reports/`, or
`CHANGELOG.md`.

Sources read for every row: each technical post under
[`docs/research/devlog/`](../../devlog/index.md),
[`docs/research/experiments-catalog.md`](../../experiments-catalog.md),
the linked experiment docs, [the 2026-11 engine review](README.md)
sections 4.2, 4.4 and Open Question 1, and
[engine changes](../../engine-changes.md).
No experiment was re-run for this audit. Confirmatory seeds 101–120 on
`feature/cooperation-model` were not run or inspected.

## Scope

The review dates the broken default path to the Aug–Oct 2025 component
refactors (`farm/core/agent/core.py` lands 2025-10-17). Every current
research devlog post is dated 2026-04-17 or later, so every technical
devlog finding is in scope. Catalog items dated before that window are
listed as pre-refactor so coverage is complete.

Plain-language companions (`*.plain.md`) restate the matching technical
post. They inherit that post's classification and are not counted twice.

## Classification rubric

Aligned with review sections 4.2 and 4.4, Open Question 1, and the M1
epic three-way status.

| Status | Rule |
| --- | --- |
| `unaffected` | The published claim does not depend on AgentFarm movement, resource perception, terminal reward, combat/share metrics, action-row counts, or ExperimentRunner seeding. Includes findings produced on a separate world (consensus ballots), design-only catalog pages with no engine results, and findings whose recorded runs landed **after** the M0 gate on `dev` (2026-12-24, after [#1205](https://github.com/Dooders/AgentFarm/pull/1205)). |
| `re-run` | The claim depends on one or more of those axes, and the recorded runs used the pre-M0 engine (stationary agents, blind or incomplete RESOURCES channel, ignored YAML action ranges, missing `done=True`, unreachable `reward_death_penalty`, aliased live replay, doubled `agent_actions` rows, missing combat/share metrics, or a disagreeing `total_reward` path). Re-run the original seeds and arms on the M0 engine and add the control arms from [#1070](https://github.com/Dooders/AgentFarm/issues/1070). |
| `retracted` | Reserved for a published claim that is false by construction even as a hypothesis to re-test, or that the source record already withdrew and that cannot be restated as a re-run target. No in-scope finding met that bar: the sensitive posts are unvalidated, not withdrawn. Internal corrections already printed in a post (for example the 2026-05-12 walk-back of 2026-05-04 flip claims, or the 2026-06-20 greedy-baseline correction) stay attached to a `re-run` row. |

Dependency marks:

- **M** movement ([#1056](https://github.com/Dooders/AgentFarm/issues/1056), YAML `max_movement` [#1058](https://github.com/Dooders/AgentFarm/issues/1058))
- **P** resource perception ([#1057](https://github.com/Dooders/AgentFarm/issues/1057), square-window [#1150](https://github.com/Dooders/AgentFarm/issues/1150), `KNOWN_EMPTY` [#1134](https://github.com/Dooders/AgentFarm/issues/1134))
- **T** terminal reward / replay / reward path ([#1059](https://github.com/Dooders/AgentFarm/issues/1059), [#1062](https://github.com/Dooders/AgentFarm/issues/1062), [#1167](https://github.com/Dooders/AgentFarm/issues/1167), [#1065](https://github.com/Dooders/AgentFarm/issues/1065), [#1063](https://github.com/Dooders/AgentFarm/issues/1063), [#1064](https://github.com/Dooders/AgentFarm/issues/1064))
- **C** combat/share metrics and action counts ([#1060](https://github.com/Dooders/AgentFarm/issues/1060), [#1061](https://github.com/Dooders/AgentFarm/issues/1061), [#1058](https://github.com/Dooders/AgentFarm/issues/1058))
- **R** experiment runner / config / seeds ([#1067](https://github.com/Dooders/AgentFarm/issues/1067), [#1058](https://github.com/Dooders/AgentFarm/issues/1058))

`Y` means the published claim uses that axis. `N` means it does not.
YAML gather/attack/share fallbacks ([#1058](https://github.com/Dooders/AgentFarm/issues/1058)) sit on **M**, **C**, and **R** because they change foraging range, combat/share range, and recorded provenance.

Review 4.2: duplicate `agent_actions` rows leave action-share *ratios* usable and absolute counts wrong. Review 4.4: 2026-05-16, 2026-06-04, and the 2026-07 ladder are named as re-run candidates. Open Question 1 asks for this three-way label on every post-refactor result.

## Summary tally

### Technical devlog posts (in scope)

| Status | Count |
| --- | ---: |
| `unaffected` | 1 |
| `re-run` | 14 |
| `retracted` | 0 |
| **Total technical posts** | **15** |

### Catalog items

| Status | Count |
| --- | ---: |
| `unaffected` | 3 |
| `re-run` | 4 |
| `retracted` | 0 |
| Pre-refactor / out of scope | 2 |
| **Total catalog items** | **9** |

### Combined unique findings (devlog + catalog, no double count)

Veil ceiling and intrinsic thresholds each appear once in the catalog and
once in the devlog. The two matrices therefore contain 22 in-scope rows
and **20** unique findings.

| Status | Count |
| --- | ---: |
| `unaffected` | 3 |
| `re-run` | 17 |
| `retracted` | 0 |

Unaffected unique findings: consensus paradigms, Rabbit's Foot (design
only), intrinsic thresholds (post-M0).

The veil ceiling is `re-run` for a reason outside the rubric. It does not use
the main engine, so the M0 defects never applied. Its recorded runs predate a
correction to its own defection rule. It was repeated on 2026-12-26
([#1272](https://github.com/Dooders/AgentFarm/issues/1272)).

The two July inheritance-ladder posts are marked done under
[#1271](https://github.com/Dooders/AgentFarm/issues/1271). They were replaced by a new
design, not repeated with the original seeds and arms. The
[Stage 1 results](../../experiments/intrinsic_evolution/inheritance_dose_ladder_results.md)
finished on 2026-12-29 and reverse their main finding.

## Called-out entries from #1069

| Date | Entry | Status | Why |
| --- | --- | --- | --- |
| 2026-05-16 | [Is the DQN actually learning?](../../devlog/2026-05-16-is-the-dqn-actually-learning.md) | `re-run` | Review 4.4: late-vs-early decision quality barely above zero is the expected outcome of findings 1–4 (no movement, blind RESOURCES, ignored YAML ranges, malformed terminal/reward signal). The four DQN wiring bugs and their unit tests are code facts; the learning-gain and lifespan claims are engine claims. |
| 2026-06-04 | [Are we measuring at the wrong level?](../../devlog/2026-06-04-are-we-measuring-at-the-wrong-level.md) | `re-run` | Warm-start losses were scored on net early `agent_states.total_reward` and `agent_actions.reward` from the same 36-run A/B. Review 4.4: inherited Q-functions trained on the malformed signal would transfer noise. [#1062](https://github.com/Dooders/AgentFarm/issues/1062) also means the logged `total_reward` was not the training reward. |
| 2026-07-08 | [The inheritance ladder doesn't climb](../../devlog/2026-07-08-inheritance-ladder-warm-start-clamps-offspring.md) | `re-run` (done, #1271) | Same malformed-signal argument as 2026-06-04, on the 90-run P0–P4 ladder graded on early-life RL reward. Superseded: the direction reversed in the [dose ladder](../../experiments/intrinsic_evolution/inheritance_dose_ladder_results.md). |
| 2026-07-09 | [Sparse ecology doesn't save the ladder](../../devlog/2026-07-09-lowchurn-inheritance-still-loses.md) | `re-run` (done, #1271) | Identical ladder under `--low-churn`. Superseded with 2026-07-08. The crowded and sparse settings were not compared again. |
| 2026-06-09 | [When every agent has a different goal](../../devlog/2026-06-09-every-agent-a-different-goal.md) | `re-run` | Population and gather-share deltas are foraging outcomes. `reward_death_penalty` was sampled on [0, 50] while terminal transitions were never stored ([#1059](https://github.com/Dooders/AgentFarm/issues/1059)), so that gene had no Q-target gradient. |

## Devlog matrix

All paths are relative to this file.

| ID | Date | Title | Source | M | P | T | C | R | Seeds | Arms | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DL-2026-04-17 | 2026-04-17 | DNA-style hyperparameter evolution results | [devlog](../../devlog/2026-04-17-dna-hyperparameter-evolution.md) | Y | Y | Y | N | Y | Post: not recorded. Companion [convergence notes](../../experiments/hyperparameter_evolution_convergence.md): tournament seed `42`, roulette seed `99` | Tournament + lower mutation; roulette + higher mutation | `re-run` |
| DL-2026-04-23 | 2026-04-23 | Evolving hyperparameter genomes in foraging and learning agents | [devlog](../../devlog/2026-04-23-evolving-hyperparameter-genomes-foraging-learning-agents.md) | Y | Y | Y | N | N | not recorded | Design / capability post; foraging GIF from a sample run | `re-run` |
| DL-2026-05-04 | 2026-05-04 | Does the resource buffer pick the genes? | [devlog](../../devlog/2026-05-04-resource-buffer-shapes-intrinsic-evolution.md) | Y | Y | Y | Y | N | `42` (single seed; also in [stable profile comparison](../../experiments/intrinsic_evolution/stable_profile_comparison.md)) | `conservative`, `balanced`, `buffered` | `re-run` |
| DL-2026-05-12 | 2026-05-12 | When one seed disagrees with six | [devlog](../../devlog/2026-05-12-seed-sweep-reality-check.md) | Y | Y | Y | Y | N | `[42, 7, 19, 101, 137, 256]` | Same three stable profiles, crossover off | `re-run` |
| DL-2026-05-16 | 2026-05-16 | Is the DQN actually learning? | [devlog](../../devlog/2026-05-16-is-the-dqn-actually-learning.md) | Y | Y | Y | Y | N | not recorded (post says default config, same seed before/after) | Legacy throttle+eps; post-fix default; `--train-freq 1` | `re-run` |
| DL-2026-05-18 | 2026-05-18 | Gene flow and the buffer | [devlog](../../devlog/2026-05-18-gene-flow-and-the-buffer.md) | Y | Y | Y | N | N | `[42, 7, 19, 101, 137, 256]` | No-crossover baseline; `uniform`; `blend` | `re-run` |
| DL-2026-05-21 | 2026-05-21 | Baldwinian vs Lamarckian A/B | [devlog](../../devlog/2026-05-21-baldwinian-vs-lamarckian-ab-harness.md) | Y | Y | Y | N | N | `42`, `7`, `19`, `101`, `137`, `256` | `baldwinian`, `lamarckian` × 3 profiles | `re-run` |
| DL-2026-06-04 | 2026-06-04 | Are we measuring at the wrong level? | [devlog](../../devlog/2026-06-04-are-we-measuring-at-the-wrong-level.md) | Y | Y | Y | Y | N | Same 36-run seeds as 2026-05-21 | Same two inheritance arms; scored at ages 10/25/50 | `re-run` |
| DL-2026-06-09 | 2026-06-09 | When every agent has a different goal | [devlog](../../devlog/2026-06-09-every-agent-a-different-goal.md) | Y | Y | Y | Y | N | Base seed `42`, 20 paired replicates (`seed + r` in the runner) | `uniform`, `unique` | `re-run` |
| DL-2026-06-20 | 2026-06-20 | The transferable-signal gate | [devlog](../../devlog/2026-06-20-transferable-signal-budget.md) | Y | Y | Y | N | N | `{42, 7, 19, 101, 137, 256}` | 3 stable profiles; eval policy `weighted` (gate) vs `greedy` (rejected baseline) | `re-run` |
| DL-2026-07-08 | 2026-07-08 | Inheritance ladder, saturated | [devlog](../../devlog/2026-07-08-inheritance-ladder-warm-start-clamps-offspring.md) | Y | Y | Y | Y | N | `42 7 19 101 137 256` | `baldwinian`, `lamarckian`, `p2`, `p3`, `p4` | `re-run` (done, #1271) |
| DL-2026-07-09 | 2026-07-09 | Inheritance ladder, low-churn | [devlog](../../devlog/2026-07-09-lowchurn-inheritance-still-loses.md) | Y | Y | Y | Y | N | `42 7 19 101 137 256` | Same five arms, `max_population=8` | `re-run` (done, #1271) |
| DL-2026-07-29 | 2026-07-29 | Does selection pressure purge maladaptive goals? | [devlog](../../devlog/2026-07-29-selection-pressure-and-intrinsic-goals.md) | Y | Y | Y | Y | N | Base seed `42`, 20 paired replicates per pressure | `uniform`, `shared`, `unique` × `low`/`medium`/`high` | `re-run` |
| DL-2026-09-12 | 2026-09-12 | The veil ceiling | [devlog](../../devlog/2026-09-12-veil-ceiling-observation-collapse.md) | N | N | N | N | N | `1`–`30` (manifest); bootstrap seed `20260911` | 13 conditions × Baldwinian/Lamarckian | `re-run` (done, #1272) |
| DL-2026-12-24 | 2026-12-24 | Scarce ecology crosses a persistence floor | [devlog](../../devlog/2026-12-24-intrinsic-thresholds-under-scarce-ecology.md) | Y | Y | Y | N | N | `42, 7, 19, 3, 11` | Productivity, fragmentation, founding size, community mix; hysteresis restore arms | `unaffected` |

### Devlog rationales

**DL-2026-04-17.** Generational evolution scores candidates with short
simulation rollouts (`final_population` and related fitness). Those
rollouts used the post-refactor engine, so movement, perception, YAML
ranges, and the learning signal all enter the fitness. The post itself
does not print seeds; the companion convergence page records `42` and
`99`. Re-run those two arms plus the 2026-04-18 boundary-mode trio
(shared seed `42`) on the M0 engine.

**DL-2026-04-23.** The post's selection story is foraging, metabolic
cost, starvation, and costly reproduction, plus a foraging GIF. Agents
on that engine did not move, gathered at the hard-coded range, and did
not see resources. Seeds are not recorded.

**DL-2026-05-04.** Single-seed gene and speciation claims are ecological
selection outcomes. Attack/share gene drift also sits on top of missing
combat/share metrics. The 2026-05-12 post already withdrew the
direction-flip claims; the surviving qualitative pattern still needs an
M0 re-run.

**DL-2026-05-12.** Six-seed replication of the same ecology. Population
scaling, speciation slope, and gene-direction claims all depend on
foraging under the broken engine.

**DL-2026-05-16.** Named in #1069 and review 4.4. After four real DQN
wiring fixes, late-vs-early residualised reward stayed near zero and
lifespan rose with training budget. Those behavioural numbers were
measured while agents could not move, could not see resources, ignored
YAML ranges, never stored terminal transitions, trained on aliased
replay ([#1167](https://github.com/Dooders/AgentFarm/issues/1167)), and
wrote doubled action rows. Seed integer: not recorded.

**DL-2026-05-18.** Crossover vs no-crossover speciation deltas are
ecological. Same seed list as 2026-05-12.

**DL-2026-05-21.** Population and speciation A/B of policy warm-start.
Warm-start copies a policy trained without movement, resource sight, or
terminal transitions (review 4.4 and Open Question 6).

**DL-2026-06-04.** Named in #1069. Early-life RL reward used
`agent_states.total_reward`, which review 2.6 and [#1062](https://github.com/Dooders/AgentFarm/issues/1062)
show was a different formula from the learner. Positive-action fraction
used `agent_actions.reward` on doubled rows.

**DL-2026-06-09.** Named in #1069. Mean population −34.5 and gather
share +16.9 pp are foraging and demography. Action-share ratios can
survive doubled logging; the move-share delta cannot, because `move`
never succeeded. `reward_death_penalty` dominated sampled diversity
while remaining unreachable.

**DL-2026-06-20.** The gate's surviving metric is early-age net reward
from foraging rollouts of trained vs init policies. That is a learning
and foraging claim on the pre-M0 engine. The post already discarded the
greedy +566 budget; the modest +15–30 budget is the re-run target.

**DL-2026-07-08 / DL-2026-07-09.** Named in #1069 as the 2026-07
inheritance ladder. Early-life reward ranking, ecology-blind clamp, and
dose-response were all measured on the malformed signal. The
[dose ladder](../../experiments/intrinsic_evolution/inheritance_dose_ladder_results.md)
replaced both on the M0 engine, with 30 new seeds and food by age 50 as the
measure. A newborn with a full copy of its parent's network gathered more
food than one from a cold start, and food rose with the share of learning
passed on. The July order was also wrong: `p4` was written up as the
richest payload but passes on the least. `p2`, `p4` and the two July
population caps were not re-run. The queue below asks for DL-2026-06-20
before a new ladder is interpreted. That has not been re-run either. The
dose ladder does not use its budget: it compares newborns with and without
the parent's learning directly.

**DL-2026-07-29.** Follow-up to 2026-06-09. Suppression, gather-share,
and the `shared`/`unique` decomposition are the same foraging engine.

**DL-2026-09-12.** [Design §12](../../experiments/veil_ceiling/Design.md)
records that the experiment re-implements the grid, movement, energy,
reproduction, and death in `farm.experiments.veil_ceiling`, not
`Environment` / `AgentCore`. `MOVE` steps toward the nearest healthy
node. The shared piece is `apply_lamarckian_policy_warmstart`. M0
movement, RESOURCES, YAML ranges, and `done=True` defects do not apply.
Confirmatory seeds are `1`–`30`. The recorded runs predate commit
`32c962a5`, which corrected the defection rule, so the study was repeated on
the same seeds. H1 (Baldwinian) and H4 (Lamarckian) flipped to falsified, and
the honest-calibrated evaluator is no longer at chance.

**DL-2026-12-24.** The runner calls `run_simulation` and
`IntrinsicEvolutionPolicy`, so the claim *depends* on movement,
perception, and terminal state. The experiment docs landed
2026-12-24 19:31 UTC and the devlog 2026-12-25 01:03 UTC, after the M0
gate record on `dev` (2026-12-24 18:15 UTC, after #1205). The published
runs are therefore on the fixed engine. Status is `unaffected` because
the finding is not a pre-M0 artifact. Control-arm policy from #1070
still applies to any later comparison, but this row is not an #1071
re-run of a broken-engine result.

## Catalog matrix

Catalog order follows [`experiments-catalog.md`](../../experiments-catalog.md).

| ID | Date | Title | Source | M | P | T | C | R | Seeds | Arms | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CAT-intrinsic-evolution | 2026-04-27 | Intrinsic Evolution | [catalog](../../experiments-catalog.md), [RESULTS](../../experiments/intrinsic_evolution/RESULTS.md) | Y | Y | Y | N | N | `42` | Single 10,000-step run, crossover on, `selection_pressure=low` | `re-run` |
| CAT-intrinsic-thresholds | 2026-12-24 | Intrinsic Evolution Thresholds | [catalog](../../experiments-catalog.md), [design](../../experiments/intrinsic_thresholds/intrinsic_thresholds.md) | Y | Y | Y | N | N | `42, 7, 19, 3, 11` | Four driver families; hysteresis restore | `unaffected` |
| CAT-hyperparameter-evo | 2026-04-15 | Hyperparameter Evolution Convergence | [catalog](../../experiments-catalog.md), [notes](../../experiments/hyperparameter_evolution_convergence.md) | Y | Y | Y | N | Y | Tournament `42`; roulette `99`; boundary trio shared seed `42` | Tournament vs roulette; clamp / reflect / penalty | `re-run` |
| CAT-cohort | 2026-04-20 | Multi-Seed Cohort | [catalog](../../experiments-catalog.md), [runner docs](../../experiments/multi_seed_cohort.md) | Y | Y | Y | N | Y | Docs example: `--num-seeds 5 --base-seed 0` (seeds 0–4). No published scientific cohort finding. | Wraps an evolution configuration | `re-run` |
| CAT-memory-agent | 2025-03-18 | Memory Agent | [catalog](../../experiments-catalog.md), [README](../../experiments/memory_agent/README.md) | — | — | — | — | — | not recorded | Design and analysis notes | pre-refactor / out of scope |
| CAT-one-of-a-kind | 2025-03-10 | One of a Kind | [catalog](../../experiments-catalog.md), [Findings](../../experiments/one_of_a_kind/Findings.md) | — | — | — | — | — | 500 iterations; per-iteration seeds not recorded | System / Independent / Control | pre-refactor / out of scope |
| CAT-rabbits-foot | 2026-04-12 | Rabbit's Foot | [catalog](../../experiments-catalog.md), [Design](../../experiments/rabbits_foot/Design.md) | N | N | N | N | N | not recorded (no runs) | Design proposal only | `unaffected` |
| CAT-consensus | 2026-08-27 | Consensus paradigms | [catalog](../../experiments-catalog.md), [docs](../../experiments/consensus_paradigms.md) | N | N | N | N | N | Official record seed `0`; 250 trials × 400 voters × 8 candidates | `party`, `individual`, `score`, `latent_match` | `unaffected` |
| CAT-veil-ceiling | 2026-09-11 | The Veil Ceiling | [catalog](../../experiments-catalog.md), [RESULTS](../../experiments/veil_ceiling/RESULTS.md) | N | N | N | N | N | `1`–`30` | 13 conditions × 2 inheritance modes | `re-run` (done, #1272) |

### Catalog rationales

**CAT-intrinsic-evolution.** The 10,000-step RESULTS page reports
population boom-and-crash, founder extinction, gene means, and
speciation on the development environment. Those are foraging and
survival outcomes on the pre-M0 engine.

**CAT-intrinsic-thresholds.** Same finding as DL-2026-12-24. Post-M0
engine. `unaffected`.

**CAT-hyperparameter-evo.** Same fitness rollouts as DL-2026-04-17, with
seeds recorded on the notes page. The generational runner calls the
simulation stack, so ExperimentRunner defects ([#1067](https://github.com/Dooders/AgentFarm/issues/1067))
are marked only where a write-up used that generic runner; this runner
is `EvolutionExperiment`. YAML action ranges still change candidate
fitness, so **R** is marked for config provenance.

**CAT-cohort.** No published scientific finding, but the catalog item
is an engine-backed runner. Any cohort comparison of evolution fitness
inherits the same M0 axes. Example seeds 0–4 are a smoke default, not a
published result.

**CAT-memory-agent / CAT-one-of-a-kind.** First committed 2025-03, before
the Aug–Oct 2025 component refactor. Out of scope for M1-A. One of a
Kind's spatial-position findings would be movement-sensitive if they
were in scope; they are listed only so coverage is complete.

**CAT-rabbits-foot.** Design proposal; mechanics specified ahead of
implementation. No engine results to re-run.

**CAT-consensus.** Ballot-format welfare experiment in
`farm.experiments.consensus`. Does not run `Environment` or AgentCore
actions. Official stamp: seed `0`, 250×400×8.

**CAT-veil-ceiling.** Same finding as DL-2026-09-12.

## Coverage checklist

### Devlog files

| File | Role | Classification |
| --- | --- | --- |
| [index.md](../../devlog/index.md) | Index, not a finding | n/a |
| [2026-04-17 technical](../../devlog/2026-04-17-dna-hyperparameter-evolution.md) | Finding | `re-run` |
| [2026-04-17 plain](../../devlog/2026-04-17-dna-hyperparameter-evolution.plain.md) | Companion | inherits `re-run` |
| [2026-04-23 technical](../../devlog/2026-04-23-evolving-hyperparameter-genomes-foraging-learning-agents.md) | Finding | `re-run` |
| [2026-04-23 plain](../../devlog/2026-04-23-evolving-hyperparameter-genomes-foraging-learning-agents.plain.md) | Companion | inherits `re-run` |
| [2026-05-04 technical](../../devlog/2026-05-04-resource-buffer-shapes-intrinsic-evolution.md) | Finding | `re-run` |
| [2026-05-04 plain](../../devlog/2026-05-04-resource-buffer-shapes-intrinsic-evolution.plain.md) | Companion | inherits `re-run` |
| [2026-05-12 technical](../../devlog/2026-05-12-seed-sweep-reality-check.md) | Finding | `re-run` |
| [2026-05-12 plain](../../devlog/2026-05-12-seed-sweep-reality-check.plain.md) | Companion | inherits `re-run` |
| [2026-05-16 technical](../../devlog/2026-05-16-is-the-dqn-actually-learning.md) | Finding | `re-run` |
| [2026-05-16 plain](../../devlog/2026-05-16-is-the-dqn-actually-learning.plain.md) | Companion | inherits `re-run` |
| [2026-05-18 technical](../../devlog/2026-05-18-gene-flow-and-the-buffer.md) | Finding | `re-run` |
| [2026-05-18 plain](../../devlog/2026-05-18-gene-flow-and-the-buffer.plain.md) | Companion | inherits `re-run` |
| [2026-05-21 technical](../../devlog/2026-05-21-baldwinian-vs-lamarckian-ab-harness.md) | Finding | `re-run` |
| [2026-05-21 plain](../../devlog/2026-05-21-baldwinian-vs-lamarckian-ab-harness.plain.md) | Companion | inherits `re-run` |
| [2026-06-04 technical](../../devlog/2026-06-04-are-we-measuring-at-the-wrong-level.md) | Finding | `re-run` |
| [2026-06-04 plain](../../devlog/2026-06-04-are-we-measuring-at-the-wrong-level.plain.md) | Companion | inherits `re-run` |
| [2026-06-09 technical](../../devlog/2026-06-09-every-agent-a-different-goal.md) | Finding | `re-run` |
| [2026-06-09 plain](../../devlog/2026-06-09-every-agent-a-different-goal.plain.md) | Companion | inherits `re-run` |
| [2026-06-20 technical](../../devlog/2026-06-20-transferable-signal-budget.md) | Finding | `re-run` |
| [2026-06-20 plain](../../devlog/2026-06-20-transferable-signal-budget.plain.md) | Companion | inherits `re-run` |
| [2026-07-08 technical](../../devlog/2026-07-08-inheritance-ladder-warm-start-clamps-offspring.md) | Finding | `re-run` (done, #1271) |
| [2026-07-08 plain](../../devlog/2026-07-08-inheritance-ladder-warm-start-clamps-offspring.plain.md) | Companion | inherits `re-run` (done, #1271) |
| [2026-07-09 technical](../../devlog/2026-07-09-lowchurn-inheritance-still-loses.md) | Finding | `re-run` (done, #1271) |
| [2026-07-09 plain](../../devlog/2026-07-09-lowchurn-inheritance-still-loses.plain.md) | Companion | inherits `re-run` (done, #1271) |
| [2026-07-29 technical](../../devlog/2026-07-29-selection-pressure-and-intrinsic-goals.md) | Finding | `re-run` |
| [2026-07-29 plain](../../devlog/2026-07-29-selection-pressure-and-intrinsic-goals.plain.md) | Companion | inherits `re-run` |
| [2026-09-12 technical](../../devlog/2026-09-12-veil-ceiling-observation-collapse.md) | Finding | `re-run` (done, #1272) |
| [2026-09-12 plain](../../devlog/2026-09-12-veil-ceiling-observation-collapse.plain.md) | Companion | inherits `re-run` (done, #1272) |
| [2026-12-24 technical](../../devlog/2026-12-24-intrinsic-thresholds-under-scarce-ecology.md) | Finding | `unaffected` |
| [2026-12-24 plain](../../devlog/2026-12-24-intrinsic-thresholds-under-scarce-ecology.plain.md) | Companion | inherits `unaffected` |

15 technical posts, 15 plain companions, 1 index: 31 markdown files.
Figures under `devlog/figures/` are assets, not findings.

### Catalog items

All nine headings in the catalog at the time of the audit are classified in
the catalog matrix above. The inheritance dose ladder was added later, as the
re-run of DL-2026-07-08 and DL-2026-07-09.

## Prioritized re-run queue

[#1070](https://github.com/Dooders/AgentFarm/issues/1070) lands first:
random-policy and no-learning control arms on `cohort_runner` and
`intrinsic_goals_experiment`. [#1071](https://github.com/Dooders/AgentFarm/issues/1071)
then re-runs every `re-run` row with the original seeds and arms plus
those controls. [#1072](https://github.com/Dooders/AgentFarm/issues/1072)
publishes the catalog status column and a public audit devlog after
those re-runs.

Do not start #1071 from this page alone if a seed is marked
**not recorded**: recover the seed from the run manifest or treat the
re-run as a new recorded protocol.

| Priority | Rows | Seeds / arms to keep | Why this order |
| --- | --- | --- | --- |
| P0 | DL-2026-05-16 | Default-config diagnostic; recover seed from the run record | Named in #1069; learning-gain claim is the review's corroborating exhibit |
| P0 | DL-2026-06-04, DL-2026-05-21 | Seeds `42, 7, 19, 101, 137, 256`; Baldwinian vs Lamarckian; 3 profiles | Named warm-start losses on the malformed signal |
| Done | DL-2026-07-08, DL-2026-07-09 | Replaced by the dose ladder, seeds 11–40 (#1271) | Named 2026-07 ladder |
| P0 | DL-2026-06-09, DL-2026-07-29 | Base seed `42`, 20 paired replicates; `uniform`/`unique`, then + `shared` × 3 pressures | Named foraging / gather-share finding |
| P1 | DL-2026-06-20 | Seeds `{42, 7, 19, 101, 137, 256}`; 3 profiles; weighted eval | Precondition for the ladder; re-run before interpreting a new ladder |
| P1 | DL-2026-05-12, DL-2026-05-18, DL-2026-05-04 | Six-seed list; 3 profiles; crossover off, then `uniform`/`blend` | Multi-seed ecology claims the project already treats as the baseline |
| P1 | CAT-intrinsic-evolution | Seed `42`, 10,000 steps, crossover on | Long-horizon intrinsic-evolution RESULTS |
| P2 | DL-2026-04-17, CAT-hyperparameter-evo | Seeds `42` and `99`; tournament/roulette; boundary trio seed `42` | Outer-loop fitness on short rollouts |
| P2 | DL-2026-04-23 | Recover seed from the sample-run record | Capability / foraging narrative |
| P2 | CAT-cohort | Only if a scientific cohort comparison is published; otherwise no #1071 task | Methods page |

Not in the #1071 queue: veil ceiling (repeated under #1272), consensus,
Rabbit's Foot, intrinsic thresholds, and the two pre-refactor catalog items.

If a re-run flips the direction of a published finding, #1071 asks for
a follow-up issue. Until those re-runs exist, treat every `re-run` row
as provisional.

## Related

- [Engine review](README.md)
- [Engine changes](../../engine-changes.md)
- [Experiments catalog](../../experiments-catalog.md)
- [Devlog](../../devlog/index.md)
