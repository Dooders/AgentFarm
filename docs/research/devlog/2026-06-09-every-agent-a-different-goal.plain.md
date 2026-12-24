Until this experiment, every AgentFarm agent was graded by the same yardstick: gain resources, stay healthy, stay alive, and do something each step. Agents could differ in learning speed or habits, but not in what counted as success. This post asks what happens when the goal itself becomes an inherited trait.

The short version: giving each agent a different random goal is not harmless. Against a matched control, the mixed-goal population carried about 40% fewer agents and spent much more of its time gathering food. The effect was large and consistent across 20 paired seeds.

![Uniform vs unique intrinsic goals, 20 paired seeds]({{ '/research/devlog/figures/intrinsic_goals_aggregate.png' | relative_url }})

## What changed

Each agent received its own weights for resources, health, survival, death, and a few action bonuses. In the control, every agent kept the usual tuned goal. In the treatment, each starting agent drew a random goal, and children inherited a mutated copy. Other starting differences were turned off so only the goals changed.

The mixed goals stayed mixed for the whole 600-step run. Selection did not quickly force everyone onto one objective.

## What happened to the population

The control grew, peaked, and settled. The mixed-goal population peaked lower and kept declining. There were fewer births, and the population ended much smaller. Random goals were, on average, worse than the hand-tuned goal.

Behavior also narrowed. Mixed-goal agents spent about 48% of actions gathering, versus about 31% in the control. Almost every other action became less common.

## How to read this

This is random goals versus one carefully tuned goal. It is not a verdict on diversity in the abstract. Most random yardsticks are worse than the one the project tuned, and the population pays for that in births and headcount.

One caution: the death-penalty gene is drawn on a much larger scale than the others, so part of the "diversity" effect may be that one loud gene rather than many different goals. A later post separates "everyone got the same random goal" from "everyone got a different goal."

Switch to **Technical** for the gene table, statistics, and the original open questions.

## Related docs

- [Does selection pressure purge maladaptive goals?]({{ '/research/devlog/2026-07-29-selection-pressure-and-intrinsic-goals/' | relative_url }})
- [Intrinsic goals experiment notes]({{ '/research/experiments/intrinsic_evolution/intrinsic_goals/' | relative_url }})
