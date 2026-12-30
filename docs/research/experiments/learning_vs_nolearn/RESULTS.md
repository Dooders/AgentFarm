# DQN training raised late census by 4.25 agents, with the interval starting below 3

Enabling DQN training raised the living census at step 400 by **4.25 agents** relative to the same seeds with training disabled (95% interval **1.78 to 6.72**; 20 paired seeds). The frozen verdict is **Supported**: the interval excludes zero in the predicted direction. The lower end of the interval is smaller than the pre-registered smallest effect that matters, 3 agents. The `no_learning` arm did not clearly finish above a random-action floor.

An AI agent ran this study. The model was Grok 4.7. No person has checked it yet.

## Question and why it matters

In the AgentFarm development ecology, with action-weight priors left on, does enabling DQN training change the living census at step 400 relative to the same seeds with training disabled?

The research program asks how individual learning produces group-level outcomes. On this engine, untrained agents are already steered by action weights, so a learning claim needs a `no_learning` control. Older AgentFarm notes that asked whether the DQN was learning used a different engine and are not evidence here.

## Prior work

We found no prior work that runs this contrast on the current AgentFarm engine. Other worlds have compared learning with non-learning or heuristic agents, and the sign was not uniform. Ackley and Littman found lifetime learning helped populations last longer than fixed random networks. Gastaldo and colleagues found online updates could help a random network and hurt a network that already copied a working rule. Those papers are background, not a prediction of this effect size. Details and reading status are in `experiments/learning_vs_nolearn/literature.md`.

## What was run

- Engine commit `959013a8ff87cbf69033cd7f07cad1c805560a17`.
- Development ecology, 400 steps, disk SQLite.
- Arms: `learning`, `no_learning`, `random`. Same seeds in every arm.
- Pilot seeds 9101–9105, not reused and not evidence.
- Main seeds 1001–1020. All 60 planned cells finished. No run was dropped.
- Freeze commit `4d2f7b1db961790aa0f2aff3334ab69eb853e598`, pushed before the first main run.

## Primary result and verdict

| Quantity | Value |
|---|---|
| Mean census, learning | 22.20 |
| Mean census, no_learning | 17.95 |
| Learning minus no_learning | 4.25 |
| 95% interval | 1.78 to 6.72 |
| p | 0.0019 |
| Cohen's dz | 0.81 |
| Verdict | Supported |

The independently written recompute script returned the same difference and interval. The manipulation check passed on every main run. Three seeds went the other way: 1002, 1008 and 1013.

![Late census by seed](../../../../experiments/learning_vs_nolearn/results/figures/census_by_seed.png)

![Paired difference by seed](../../../../experiments/learning_vs_nolearn/results/figures/paired_diff_by_seed.png)

## Secondary results

These were planned as secondary and cannot support the primary conclusion.

- Deaths by step 400: learning minus no_learning = −3.50 [−6.02, −0.98].
- Gather share of actions: learning minus no_learning = 0.097 [0.077, 0.117].
- `no_learning` minus `random`: −2.20 [−4.93, 0.53]. The interval includes zero.

## Rival explanations

1. Priors already do the work. The design predicted a census gap below 3 and similar gather share. The point estimate is above 3, the interval includes values below 3, and gather share differed. This rival is not cleanly ruled out.
2. Behaviour changes without a census change. The census interval excludes zero, so that prediction failed.
3. The cap hid a gap. No run finished step 400 at the cap of 50. Almost every run did reach a peak census of 50 earlier (19/20 learning, 20/20 no_learning, 19/20 random). Late census is a post-peak measure.

## What this does not show

- It does not show that the effect is at least 3 agents. The interval starts at 1.78.
- It does not show that `no_learning` is a strong floor above random actions.
- It does not show unconstrained carrying capacity. The development cap bound during almost every run.
- It does not show cooperation, understanding, or a group agent.
- It does not generalise beyond this engine commit, this ecology, and 400 steps.
- Secondary death and gather-share differences do not prove the mechanism.

## Departures from the plan

- The research brief required leave-one-seed-out and one alternative window after the freeze. Those checks are reported as fragility checks, not as extra confirmatory tests. Leave-one-seed-out mean differences ranged from 3.89 to 4.95. Census at step 300 differed by 2.55 [0.61, 4.49].
- A first reproduction of seed 1001 was started without pinning CPU math threads and was stopped when it slowed to tens of seconds per step. The pinned rerun matched the original late census, deaths, births and gather share.
- Pilot results were used only to choose 20 main seeds from the pilot variance.

## Reproduction

```bash
source venv/bin/activate
PYTHONHASHSEED=0 python experiments/learning_vs_nolearn/run_main.py
python experiments/learning_vs_nolearn/analyze.py
python experiments/learning_vs_nolearn/recompute_primary.py
python experiments/learning_vs_nolearn/robustness.py
python experiments/learning_vs_nolearn/report_numbers.py
```

Raw databases stay under `experiments/learning_vs_nolearn/raw/` and are not committed. The committed `results/main_records.json` is enough to recompute every number in this report. Rebuilding those records requires the raw databases or a rerun.

## Commit

Engine and freeze: branched from `dev` at `959013a8ff87cbf69033cd7f07cad1c805560a17`. Design freeze `4d2f7b1db961790aa0f2aff3334ab69eb853e598`.

## References

Reading status is recorded in `experiments/learning_vs_nolearn/literature.md`. The works used as background are:

- Ackley, D. H. and Littman, M. L. Interactions between learning and evolution. Artificial Life II, 1991/1992. Full text.
- Gastaldo, L., Carucci, F., Mascagni, L. and Bertolotti, F. A methodological exploration of rule-based and MLP-based agents in agent-based modeling. CEUR Vol-4307, 2026. Full text.
- Hinton, G. E. and Nowlan, S. J. How learning can guide evolution. Complex Systems 1:495–502, 1987. Full text.
- Sznajder, B., Sabelis, M. W. and Egas, M. How adaptive learning affects evolution. Evolutionary Biology 39:301–310, 2011. Full text.
- Brearcliffe, D. and Crooks, A. Creating intelligent agents. EasyChair preprint 4403, 2020. Full text.
- Saeidi, N. et al. Survival of agents in multi-agent systems based on Sugarscape model using reinforcement learning. 2016. Abstract only.

## Next question

Does the late-census gap remain when `max_population` is raised so the cap does not bind?
