# Ideas

Research program: multi-scale agency and emergent behavior. How individual learning, inheritance and local interaction produce group-level outcomes, and when a group acts as a unit.

Off limits: the inheritance dose ladder, and the spatial cooperation experiment.

The previous iteration asked whether DQN training changes late census relative to `no_learning`. That study is not repeated here. Its suggested follow-up, raising `max_population` so the cap does not bind, is candidate 1.

Scores are 1 to 5. Drop a candidate that scores 1 or 2 on Testable now, Affordable, or Not built in.

Planning speed: 7.54 ms per agent-step from Phase 0, with a 1.5× margin.

## Candidates

### 1. Does the learning-minus-`no_learning` late-census gap remain when `max_population` is raised so the cap does not bind?

Possible surprising answer: the gap shrinks or vanishes, because the earlier 4.25-agent difference was a post-peak rebound under a cap of 50, not a difference in unconstrained persistence.

| Criterion | Score | Note |
|---|---|---|
| Matters | 4 | A learning claim that depends on a binding cap is incomplete. The previous study is unmerged and unchecked. |
| Informative both ways | 5 | A remaining gap and a vanished gap both change how that earlier result should be read. |
| Testable now | 5 | `max_population` is a config field. Control arms already exist. |
| Affordable | 3 | Uncapped populations can grow. Memory on this host is tight, and cost scales with census. |
| Not built in | 5 | The code does not say whether the cap created the gap. |

Last three: 5, 3, 5. Keep.

### 2. On the current engine, does a population with heterogeneous intrinsic reward genes still finish smaller than a shared-goal control?

Possible surprising answer: the 2026-06-09 collapse does not return, because that result was measured while agents could not move or see food.

| Criterion | Score | Note |
|---|---|---|
| Matters | 5 | Goal diversity versus shared purpose is a real question in evolutionary biology and MARL. |
| Informative both ways | 5 | Either the old collapse returns or it does not. |
| Testable now | 4 | Reward genes and an intrinsic-goals runner exist. The runner needs a current-engine check before trusting it. |
| Affordable | 4 | Two arms and about 20 paired seeds is plausible; longer runs may be needed for selection to act. |
| Not built in | 4 | Heterogeneous objectives can hurt coordination, but hardcoded foraging rules might swamp that. |

Last three: 4, 4, 4. Keep.

### 3. Holding gathering range at 6, does cutting `share_range` from 30 to 6 change late census?

Possible surprising answer: late census barely moves, because share is rare and most transfers already fail or land on agents who would have survived anyway. The other surprise is a large drop, if nearly-global sharing is what keeps the crash from going further.

| Criterion | Score | Note |
|---|---|---|
| Matters | 5 | The program asks how local interaction produces group-level outcomes. Development foraging is local (`gathering_range` 6) while sharing still reaches 30 on a 50×50 map. |
| Informative both ways | 5 | A null says the wide share radius is not what sets persistence. A drop or a rise says local transfer rules change the group outcome. |
| Testable now | 5 | `share_range` is a live module config field. Census and share counts are in the run database. |
| Affordable | 5 | Two arms, paired seeds, a few hundred steps. At 7.54 ms per agent-step this fits easily. |
| Not built in | 4 | Share sends 2 resources to the neediest nearby agent. Whether a shorter range raises, lowers, or leaves census is not readable from that rule alone. |

Last three: 5, 5, 4. Keep.

This is not the spatial cooperation experiment. The primary outcome is living census, not a cooperation index or a spatial cluster score.

### 4. Does a mixed System / Independent / Control founding population persist better than an Independent monoculture of the same size?

Possible surprising answer: the mix finishes smaller, because Independents attack the agents whose weights favour sharing.

| Criterion | Score | Note |
|---|---|---|
| Matters | 4 | Division of labour versus conflict is a group-level question. |
| Informative both ways | 5 | Mix better, mix worse, or no difference all teach something. |
| Testable now | 5 | Founding counts and type weights are config. |
| Affordable | 5 | Two arms, paired seeds. |
| Not built in | 3 | Type weights differ by construction, so some behaviour difference is expected. Persistence is not readable from the weights alone. |

Last three: 5, 5, 3. Keep.

### 5. Holding gathering range at 6, does a larger observation radius change late census?

Possible surprising answer: radius barely matters, because gather targeting uses `gathering_range`, not the observation window.

| Criterion | Score | Note |
|---|---|---|
| Matters | 3 | Perception range is a standard ABM knob. The auto-target gather rule makes this world unusual. |
| Informative both ways | 4 | A null is informative about this engine. It is less informative about agents that choose where to go. |
| Testable now | 5 | `ObservationConfig.R` can be set on the simulation config. |
| Affordable | 3 | Larger `R` raises conv cost. |
| Not built in | 3 | A weak effect is partly expected from auto-targeting. |

Last three: 5, 3, 3. Keep, but weaker.

### 6. Does setting `prior_strength` to 0 and turning off action-weight exploration change late census relative to the default priors?

Possible surprising answer: census barely moves, so the default priors are not what holds the population up. The previous iteration already found that `no_learning` did not clearly beat random actions.

| Criterion | Score | Note |
|---|---|---|
| Matters | 4 | Anyone reading a learning-agent result on this engine needs to know whether the chromosome priors change the group outcome. |
| Informative both ways | 5 | |
| Testable now | 5 | Both flags are learning-config fields. |
| Affordable | 5 | Two arms, paired seeds. |
| Not built in | 4 | Priors raise the chance of gather and share relative to a uniform draw. The census effect of removing them is not determined. |

Last three: 5, 5, 4. Keep.

### 7. Does attaching chromosome mutation change late census relative to default clone reproduction?

Possible surprising answer: mutation lowers late census, because offspring leave the working default genes before selection has time to replace them.

| Criterion | Score | Note |
|---|---|---|
| Matters | 4 | Inheritance is in the program. This is mutation of genes, not the dose ladder. |
| Informative both ways | 5 | |
| Testable now | 4 | Mutation runs when `IntrinsicEvolutionPolicy` is attached. Default reproduction clones. |
| Affordable | 3 | Selection needs a longer horizon than a 400-step census contrast. |
| Not built in | 4 | |

Last three: 4, 3, 4. Keep.

### 8. Does withholding the attack action for the whole run raise late census?

Possible surprising answer: census barely moves, because starvation, not combat, sets the crash.

| Criterion | Score | Note |
|---|---|---|
| Matters | 3 | Conflict versus restraint matters, but the result may be specific to this damage formula. |
| Informative both ways | 4 | |
| Testable now | 5 | `curriculum_phases` can keep attack disabled. |
| Affordable | 5 | |
| Not built in | 3 | Attack deals damage, so some death from combat is expected. The size of the census effect is not. |

Last three: 5, 5, 3. Keep.

### Dropped: does the communicate action cause coordinated foraging?

`get_messages` is used in tests and in the communication component. A search of `farm/` found no decision or observation path that reads the inbox. A null is readable from the code. Not built in: 1. Drop.

## Choice

**Winner: candidate 3.** Holding gathering range at 6, does cutting `share_range` from 30 to 6 change late census, on paired seeds, in the development ecology?

Why this one: it sits in the research program (local interaction to group outcome), the catalog has no current-engine answer, gathering is already local while sharing still reaches most of the 50×50 map, both a yes and a no are informative, and a proper sample fits the budget. It is not the dose ladder and not the spatial cooperation experiment. It is not a repeat of the learning-versus-`no_learning` study.

**Runner-up: candidate 2.** Heterogeneous intrinsic goals on the current engine.

Candidate 1 stays available if literature closes candidate 3. It is a robustness check of an unmerged study, and uncapped memory is the weaker point. Candidate 6 is a possible secondary contrast if the share-range question stays open and the budget allows a prior-strength arm. It is not a second primary question.
