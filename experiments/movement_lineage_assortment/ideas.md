# Ideas

Research program: multi-scale agency and emergent behavior. How individual learning, inheritance and local interaction produce group-level outcomes, and when a group acts as a unit.

Off limits: the inheritance dose ladder; the spatial cooperation experiment; PR #1394 (learning vs `no_learning` late census, and the `max_population` follow-up); PR #1395 (share range 30 vs 6 late census, and the turnover/births/deaths follow-up); anything already in the experiments catalog, the devlog, or another open or merged `research/*` branch.

Scores are 1 to 5. Drop a candidate that scores 1 or 2 on Testable now, Affordable, or Not built in.

Planning speed: 6 ms per agent-step from Phase 0, with a 1.5× wall-time margin.

The two prior autonomous studies both used living census at step 400. Candidates below prefer a different outcome: spatial structure, lineage organization, coordination, or who receives a transfer.

## Candidates

### 1. Does cutting `max_movement` from 8 to 2 raise founding-lineage spatial assortment?

Possible surprising answer: assortment barely moves, because a step of 2 still mixes a 50×50 map over a few hundred steps, or because slow agents stay on depleted patches and die, breaking up the clumps that local birth would otherwise keep.

| Criterion | Score | Note |
|---|---|---|
| Matters | 5 | Limited dispersal and spatial kin structure are the usual route from local birth to group-level organization. |
| Informative both ways | 5 | Higher assortment, unchanged assortment, or lower assortment each change how this world's groups should be read. |
| Testable now | 5 | `max_movement` is a live config field. Positions and `genome_id` parentage are in the run database. Offspring already spawn on the parent. |
| Affordable | 5 | Two arms, paired seeds, a few hundred steps. At 6 ms per agent-step this fits easily. |
| Not built in | 4 | Birth on the parent makes some clumping likely. Whether cutting the move step changes late assortment, and in which direction, is not readable from that rule alone. Random direction means a shorter step is not the same as less mixing toward food. |

Last three: 5, 5, 4. Keep.

Distinct from prior work: the cause is movement step, not DQN training or `share_range`. The outcome is lineage spatial assortment, not living census. It is not the dose ladder (no inheritance-dose arms) and not the spatial cooperation experiment (no cooperation model or cooperation index).

### 2. Holding gathering range at 6, does cutting `attack_range` from 20 to 6 raise spatial clustering of living agents?

Possible surprising answer: clustering barely moves, because attacks are rare relative to movement, or clustering falls because local combat clears the agents who had packed onto a patch.

| Criterion | Score | Note |
|---|---|---|
| Matters | 4 | Combat range is a local-interaction knob. Group spacing is a group-level outcome. |
| Informative both ways | 5 | A null says the wide attack radius is not what sets spacing. A change says combat range organizes the map. |
| Testable now | 5 | `attack_range` is a live combat config field. Positions are logged every step. |
| Affordable | 5 | Two arms, paired seeds. |
| Not built in | 4 | Attack auto-targets a nearby agent and deals damage. The size and direction of a spacing effect are not fixed by that rule. |

Last three: 5, 5, 4. Keep. Runner-up.

Distinct from prior work: not census, not share range, not learning. Attack range was listed as a catalog/devlog concern only insofar as old YAML ranges were ignored; no current-engine study has varied it.

### 3. Does cutting `max_movement` from 8 to 2 raise the share of successful transfers that go to the same founding lineage?

Possible surprising answer: kin-share stays at the distance-matched chance rate, because `share` always targets the neediest agent in range and never reads relatedness.

| Criterion | Score | Note |
|---|---|---|
| Matters | 5 | Kin-directed help without kin recognition is a classic group-structure question. |
| Informative both ways | 5 | |
| Testable now | 4 | Successful shares log a target id. Lineage is recoverable from `genome_id`. Failed shares often log no target. |
| Affordable | 5 | Same two movement arms as candidate 1. |
| Not built in | 3 | The share rule is need-based, so a kin bias can appear only through spatial assortment. That makes the measure partly a restatement of candidate 1. |

Last three: 4, 5, 3. Keep, but weaker than 1.

Distinct from prior work: the share-range study measured late census, then named turnover as a follow-up. This candidate asks who receives a transfer, under a movement contrast, not whether share range changes census.

### 4. Do living agents stand closer to same-type agents than a type-label shuffle would predict?

Possible surprising answer: types mix freely, because movement is random and gather/attack targeting ignores type.

| Criterion | Score | Note |
|---|---|---|
| Matters | 3 | Type assortment would be a simple form of group structure. |
| Informative both ways | 4 | |
| Testable now | 5 | Agent type and positions are logged. |
| Affordable | 5 | Could be measured on default runs. |
| Not built in | 3 | Type weights differ, so some behaviour difference is expected. Spatial assortment of types is not. |

Last three: 5, 5, 3. Keep, weaker.

Distinct from prior work: One of a Kind studied type dominance on an older engine, scored as needing a re-run. This candidate is spatial type assortment on the current engine, not dominance or census. It is still close to that catalog case study, so it is not preferred.

### 5. Does withholding the attack action for the whole run change founding-lineage spatial assortment?

Possible surprising answer: assortment barely moves, because random movement, not combat deaths, sets mixing.

| Criterion | Score | Note |
|---|---|---|
| Matters | 3 | Conflict versus mixing matters, but the result may be specific to this damage formula. |
| Informative both ways | 4 | |
| Testable now | 5 | `curriculum_phases` can keep attack disabled. |
| Affordable | 5 | |
| Not built in | 3 | Attack removes agents, so some spatial effect is expected. The lineage-assortment effect is not. |

Last three: 5, 5, 3. Keep.

Distinct from prior work: a learning-vs-nolearn idea list mentioned withholding attack as a census question. That study did not run it. This candidate uses lineage assortment, not census. Still a close cousin of "does attack change the population," so it ranks below 1 and 2.

### 6. Do neighbouring agents choose the same action more often than a position-shuffled null, and does cutting `max_movement` change that agreement?

Possible surprising answer: action agreement sits at the shuffle baseline, because each agent decides from a private observation and a private network.

| Criterion | Score | Note |
|---|---|---|
| Matters | 5 | "When a group acts as a unit" is the program's own phrase. |
| Informative both ways | 5 | |
| Testable now | 4 | Actions and positions are logged. Agreement needs a careful null, because nearby agents see similar food. |
| Affordable | 4 | Two arms are affordable. The null must be computed per seed. |
| Not built in | 3 | Nearby agents share resource observations, so some agreement can appear without coordination. Separating shared input from joint action is the hard part. |

Last three: 4, 4, 3. Keep, weaker.

Distinct from prior work: neither census study measured action agreement. Learning vs no-learning asked whether training changes census, not whether neighbours act alike.

### 7. Does cutting observation radius from 6 to 3 change the spatial territory size of founding lineages?

Possible surprising answer: territory size barely moves, because gather targeting uses `gathering_range`, not the observation window.

| Criterion | Score | Note |
|---|---|---|
| Matters | 3 | Perception range is a standard ABM knob. Auto-target gather makes this world unusual. |
| Informative both ways | 4 | |
| Testable now | 5 | Observation radius is configurable. |
| Affordable | 3 | Larger windows cost more; two radii are still plausible. |
| Not built in | 3 | A weak effect is partly expected from auto-targeting. |

Last three: 5, 3, 3. Keep, weaker.

Distinct from prior work: prior idea lists asked whether radius changes late census. This candidate uses lineage territory size. It is still a radius-versus-census cousin, so it is not preferred.

### 8. On the current engine, does a population with heterogeneous intrinsic reward genes still finish smaller than a shared-goal control?

Possible surprising answer: the 2026-06-09 collapse does not return, because that result was measured while agents could not move or see food.

| Criterion | Score | Note |
|---|---|---|
| Matters | 4 | Goal diversity versus shared purpose is a real question. |
| Informative both ways | 5 | |
| Testable now | 4 | An intrinsic-goals runner exists and needs a current-engine check. |
| Affordable | 4 | |
| Not built in | 4 | |

Last three: 4, 4, 4. Drop for this iteration: the 2026-06-09 finding is already in the devlog, both prior research iterations listed this as a candidate, and the outcome they named was census.

## Choice

**Keep:** candidate 1, lineage spatial assortment under `max_movement` 8 vs 2.

**Runner-up:** candidate 2, living-agent spatial clustering under `attack_range` 20 vs 6.

Reason: candidate 1 scores 5/5/5/5/4, sits on spatial and lineage organization, and uses an outcome neither prior study used. Candidate 2 is the backup if literature shows the viscosity question is already answered in a way this engine cannot add to.
