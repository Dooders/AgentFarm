A wildlife threshold is a small change in conditions that causes a large drop in whether a population can keep going. This experiment asks whether AgentFarm populations that evolve on their own show that kind of drop.

The short answer is yes, when food is scarce. Populations rise early, then fall hard, and several conditions end below a floor of five living agents. Putting the good conditions back does not restore the population. The genes we tracked do not move with the drop.

## The setup, in plain terms

Each run starts with 30 agents that inherit and mutate a small set of learning settings. The world is deliberately tight on food: eight food patches, slow regrowth, and little stored food at the start. A run counts as lasting if at least five agents are still alive at the end. If fewer than five are alive, agents cannot reproduce.

The experiment changes one condition at a time:

- how fast food grows back
- how many food patches remain, and how they are grouped
- how many agents the run starts with
- what mix of agent types the run starts with

The longer runs last 400 steps and repeat across five random seeds.

## What happens over time

![Mean population through time. The fragmentation panel only moved the food patches.]({{ '/research/devlog/figures/threshold_trajectories.png' | relative_url }})

Most populations peak around step 50 and fall sharply between steps 60 and 120. With healthy food growth, the average count is about 33 at step 50 and about 8 by the end. A shorter 200-step run stopped while some of those curves were still falling.

A starting group of three is different. It stays near three for the whole run.

## Food growth

![How often each condition still has at least five agents at the end.]({{ '/research/devlog/figures/threshold_persistence.png' | relative_url }})

When food grows back at the healthy rate, every seed finishes with at least five agents. When growth is cut to half that rate, no seed does, even though a few agents are often still alive. With no regrowth, every seed dies out. The drop is gradual across the middle of the ladder: more seeds last as growth improves.

The average learning setting of the survivors stays near the same value across that ladder.

## Starting population and community mix

A starting group of three never reaches the floor of five. A starting group of six grows, then settles near the floor, and lasts in four of five seeds. Larger starting groups also end near seven or eight agents.

A starting community with no Control agents lasts in only two of five seeds. A community made only of Control agents lasts in every seed.

## Moving food is not the same as losing food

The first fragmentation test only moved the eight food patches closer together. Every seed still lasted. Agents could still walk to the food.

The second test also removed patches. Keeping six of eight patches, only two of five seeds lasted. Keeping five or fewer, none lasted. With only two patches left, two seeds died out completely, and the population was already much smaller by step 50.

![Population over time after fragmentation also removes food patches.]({{ '/research/devlog/figures/threshold_fragmentation_trajectories.png' | relative_url }})

## Putting the good conditions back

![Healthy, damaged, and restored runs. The fragmentation panel only moved the food patches.]({{ '/research/devlog/figures/threshold_hysteresis.png' | relative_url }})

When food growth is shut off and later restored, the population does not come back. Healthy runs end near eight agents. Restored runs end at zero or one.

![Damaged and restored habitat after food patches are removed.]({{ '/research/devlog/figures/threshold_fragmentation_hysteresis.png' | relative_url }})

The same thing happens after food patches are removed and then returned. The restored runs stay near two agents.

## The warning sign arrives with the crash

![Population variance during the food-growth runs.]({{ '/research/devlog/figures/threshold_early_warning.png' | relative_url }})

The population becomes jumpy while it is already falling. That jump marks the crash. It does not show up clearly beforehand.

## Limits

Five seeds can show a drop. They cannot pin an exact tipping number. A run can fall from 30 agents to 8 and still count as lasting, so the useful score is whether at least five agents remain. The later fragmentation result is mostly about losing food patches.

Switch to **Technical** for the tables, detector rules, and reproduction commands.

## Related docs

- [Intrinsic thresholds design]({{ '/research/experiments/intrinsic_thresholds/intrinsic_thresholds/' | relative_url }})
- [Intrinsic evolution]({{ '/research/experiments/intrinsic_evolution/intrinsic_evolution/' | relative_url }})
