# Question and hypotheses

## Question

In the AgentFarm development ecology, with action-weight priors left on, does enabling DQN training change the living census at step 400 relative to the same seeds with training disabled?

## Definitions

- **Learning:** DQN training updates are enabled (`train_if_ready` runs; `algorithm.training_enabled` is true).
- **No learning:** the cohort-runner `no_learning` control: training updates are disabled, while the agent still chooses actions with the DQN, `prior_strength` 0.1, and action-weight exploration.
- **Late census:** the number of agents with a row in `agent_states` at step 400. An extinct population counts as 0. The development cap is 50; a run at the cap is kept.
- **Seed:** one paired run of both arms. Agents inside a run are not independent observations.

The study may claim only a difference in this census, plus the secondary measures named below. It may not claim that agents “understood” the world, cooperated, or formed a group agent.

## Primary hypothesis

Enabling DQN training raises late census. The proposed mechanism is that gradient updates change action choice beyond the action-weight prior, so agents gather more reliably and fewer lineages die of starvation.

Direction: learning census minus no-learning census is positive.

## What would prove it wrong

The 95% interval for the paired mean difference lies entirely at or below zero, or the whole interval lies closer to zero than the smallest effect that matters.

## Rival explanations

1. **Priors already do the work.** Untrained agents already prefer gather and share through action weights. Prediction: late census differs by less than the smallest effect that matters, and gather share among actions is similar in the two arms.
2. **Learning changes behaviour without changing census.** Training shifts action frequencies, but births and deaths cancel. Prediction: gather or move share differs between arms, while the census interval includes zero.
3. **The population cap hides a real gap.** Both arms sit on `max_population`. Prediction: a large fraction of runs finish at 50 in both arms, and the paired difference shrinks toward zero among those runs. This is a stated limit if it happens; the design keeps the development cap.

A `random` arm is a floor, not a rival for the primary contrast. If `no_learning` does not beat `random` on census, the no-learning policy is a weak control and that fact is reported.

## Smallest effect that matters

**3 agents** on the paired mean difference in late census.

Justification, without looking at study results: the development world founds 30 agents. Three agents is 10% of that founding census. A one-agent gap is ordinary demographic noise for a population that Phase 0 saw at 32 after 200 steps. Phase 0 was an instrument check, not a pilot of this contrast.

## Secondary questions

1. Does enabling learning change the number of deaths by step 400?
2. Does enabling learning change the share of `gather` actions over the whole run?
3. Does `no_learning` finish with a higher late census than `random`?

Secondary results cannot support the primary conclusion.
