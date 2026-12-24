Someone asked a fair question: are AgentFarm's learning agents actually getting better at decisions, or are they dying before learning has time to work?

The short answer: agents were living long enough. The learning system was quietly half-broken in several places. After those bugs were fixed, agents trained much more and lived longer. Even then, late-life decisions were only slightly better than early-life ones. The remaining limit is a noisy world, not a dead learner.

## What the first measurements showed

A diagnostic run recorded whether agents stored experiences, whether training actually happened, and whether the decision network's weights moved. Experiences were being stored. Training almost never ran. Weights barely changed. Exploration was stuck off.

Lifespan was not the bottleneck. The average agent lived about 81 steps, and training needs 32 stored experiences to start. The problem sat between "ready to learn" and "actually learns."

## The bugs

Four real problems showed up, plus one cleanup:

- A global throttle allowed only a few training updates per step for the whole population, so each agent trained a handful of times.
- The configured exploration schedule was never applied, so agents were not exploring the way the settings claimed.
- Some YAML settings were written to unused fields, so changing them did nothing.
- The network-size setting was ignored; the network always used a hard-coded width.
- Errors during an agent's step were swallowed, which could hide later failures.

After the fixes, the same seed produced about nine times more training, weights that actually moved, a live exploration schedule, and about 23% longer survival at 300 steps.

## Are decisions actually better?

More training and longer life are not the same as better choices. A later analysis compared each long-lived agent's early decisions with its later ones, after subtracting the shared ups and downs of the whole group.

That test did not clear a normal significance bar. Even with aggressive training, the late-life improvement was small and noisy. What did show up: with enough training, agents started committing to a less random mix of actions, and they lived longer.

The world is noisy. A nearby food patch running out can swamp the effect of one better choice. The action picker also mixes the learned policy with built-in action biases, which makes the learned signal harder to see.

## What this means

The learner now trains. Seeing a clean "gets smarter with age" curve needs a quieter experiment: longer runs, fewer agents, or a direct probe of the policy that does not depend on one noisy reward. Unblocking the code was necessary. It was not sufficient to make learning obvious.

Switch to **Technical** for the bug-level details, tables, and reproduction commands.

## Related docs

- [Deep Q-learning module reference]({{ '/concepts/deep-q-learning/' | relative_url }})
- [The later transferable-signal gate]({{ '/research/devlog/2026-06-20-transferable-signal-budget/' | relative_url }})
