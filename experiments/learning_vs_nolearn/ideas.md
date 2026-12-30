# Ideas

Research program: multi-scale agency and emergent behavior. How individual learning, inheritance and local interaction produce group-level outcomes, and when a group acts as a unit.

Off limits: the inheritance dose ladder, and the spatial cooperation experiment.

Scores are 1 to 5. Drop a candidate that scores 1 or 2 on Testable now, Affordable, or Not built in.

## Candidates

### 1. Does DQN learning change late census once action-weight priors already steer untrained agents?

Possible surprising answer: learning on and `no_learning` finish with the same census, so the group outcome is carried by the priors and the hardcoded gather/share rules, not by gradient updates.

| Criterion | Score | Note |
|---|---|---|
| Matters | 5 | Anyone reading a learning-agent ABM needs to know whether the learner changes the population, not only the loss curve. |
| Informative both ways | 5 | A null says later "agents learned to forage" claims need a control. A positive says the current DQN earns its keep at the group level. |
| Testable now | 5 | `no_learning` is already implemented as a control arm. Census, births and deaths are in the run database. |
| Affordable | 5 | Two arms, paired seeds, a few hundred steps. At 19.21 ms per agent-step this fits easily. |
| Not built in | 5 | The code does not say whether training updates raise or lower survival. |

Last three: 5, 5, 5. Keep.

### 2. On the current engine, does a population with heterogeneous intrinsic reward genes still finish smaller than a shared-goal control?

Possible surprising answer: the 2026-06-09 collapse does not return, because that result was measured while agents could not move or see food.

| Criterion | Score | Note |
|---|---|---|
| Matters | 4 | Goal diversity versus shared purpose is a real question in evolutionary biology and MARL. |
| Informative both ways | 5 | Either the old collapse returns or it does not. |
| Testable now | 4 | Reward genes and an intrinsic-goals runner exist. The runner and configs need a current-engine check before trusting them. |
| Affordable | 4 | Two arms and about 20 paired seeds is plausible; longer runs may be needed for selection to act. |
| Not built in | 4 | Heterogeneous objectives can hurt coordination, but the current foraging rules might swamp that. |

Last three: 4, 4, 4. Keep. Runner-up.

### 3. Holding gathering range at 6, does a larger observation radius change late census?

Possible surprising answer: radius barely matters, because gather targeting uses `gathering_range`, not the observation window.

| Criterion | Score | Note |
|---|---|---|
| Matters | 3 | Perception range is a standard ABM knob. The auto-target gather rule makes this world unusual. |
| Informative both ways | 4 | A null is informative about this engine. It is less informative about agents that choose where to go. |
| Testable now | 5 | `ObservationConfig.R` is a config field. |
| Affordable | 3 | Larger `R` raises conv cost. Three radii times many seeds gets expensive on this host. |
| Not built in | 3 | A weak effect is partly expected from auto-targeting. A strong effect would still be a finding. |

Last three: 5, 3, 3. Keep, but weaker.

### 4. Does a mixed System / Independent / Control founding population persist better than an Independent monoculture of the same size?

Possible surprising answer: the mix finishes smaller, because Independents attack the agents whose weights favour sharing.

| Criterion | Score | Note |
|---|---|---|
| Matters | 4 | Division of labour versus conflict is a group-level question. |
| Informative both ways | 5 | Mix better, mix worse, or no difference all teach something. |
| Testable now | 5 | Founding counts and type weights are config. |
| Affordable | 5 | Two arms, paired seeds. |
| Not built in | 3 | Type weights differ by construction, so some behaviour difference is expected. Persistence is not readable from the weights alone. Spatial cooperation is off limits; this question would have to stay on census and combat, not on a cooperation index. |

Last three: 5, 5, 3. Keep.

### 5. Does withholding the attack action for the whole run raise late census?

Possible surprising answer: census barely moves, because starvation, not combat, sets the crash.

| Criterion | Score | Note |
|---|---|---|
| Matters | 3 | Conflict versus restraint matters, but the result may be specific to this damage formula. |
| Informative both ways | 4 | |
| Testable now | 5 | `curriculum_phases` can keep attack disabled. |
| Affordable | 5 | |
| Not built in | 3 | Attack deals damage, so some death from combat is expected. The size of the census effect is not. |

Last three: 5, 5, 3. Keep.

### 6. Does the learning-minus-`no_learning` census gap grow when regeneration is cut?

Possible surprising answer: under scarcity both arms crash, and learning has no room to help.

| Criterion | Score | Note |
|---|---|---|
| Matters | 4 | Learning should matter most when mistakes are costly. |
| Informative both ways | 5 | |
| Testable now | 5 | Regeneration is a config field. |
| Affordable | 3 | A 2×2 of learning and scarcity needs four cells. |
| Not built in | 5 | |

Last three: 5, 3, 5. Keep as a possible secondary contrast under candidate 1, not as the first study.

### 7. Does the communicate action cause coordinated foraging?

Possible surprising answer: communicate changes nothing, because inbox messages never enter observations or decisions.

| Criterion | Score | Note |
|---|---|---|
| Matters | 4 | Communication and group agency belong in the program. |
| Informative both ways | 2 | A null is already readable from the code. |
| Testable now | 2 | The action runs, but `get_messages` is unused outside tests. |
| Affordable | 5 | |
| Not built in | 1 | The missing wire decides the answer. |

Last three: 2, 5, 1. Drop.

### 8. Do untrained action-weight policies finish with a higher census than uniform random actions?

Possible surprising answer: they do not, because exploration and failed actions dominate.

| Criterion | Score | Note |
|---|---|---|
| Matters | 3 | Useful as a floor, weak as a standalone finding. |
| Informative both ways | 3 | |
| Testable now | 5 | `random` and `no_learning` both exist. |
| Affordable | 5 | |
| Not built in | 2 | Gather and share already have higher default weights than a uniform draw. A random-arm deficit is close to an implementation check. |

Last three: 5, 5, 2. Drop as a primary question. Keep `random` only if a floor is needed.

## Choice

**Winner: candidate 1.** Does DQN learning change late census relative to `no_learning`, on paired seeds, in the development ecology?

Why this one: it sits in the research program (individual learning to group outcome), the catalog has no current-engine answer, the 2026-05-16 "is the DQN learning?" numbers come from a different engine, #1356 says a learning claim needs `no_learning`, and both a yes and a no are informative. It is not the dose ladder and not the spatial cooperation experiment.

**Runner-up: candidate 2.** Heterogeneous intrinsic goals on the current engine.

Candidate 6 stays available as a secondary contrast if the literature leaves candidate 1 open and the budget allows a scarcity interaction. It is not a second primary question.
