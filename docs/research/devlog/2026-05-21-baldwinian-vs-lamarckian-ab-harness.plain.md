Should a child inherit only its parent's settings, or also a head start on the parent's learned decision skill? This post ran that comparison across three food worlds and six seeds: 36 matched simulations.

**Baldwinian** here means the child inherits settings and starts with a fresh learner. **Lamarckian** means the child also receives a copy of the parent's trained skill, when the two are compatible.

## The result

No food world showed a reliable win or loss. Copying the parent's skill did not earn a new default.

That does not mean nothing happened. The copy succeeded about 85% of the time. When parent and child networks did not match, the child fell back to a fresh start. Paired runs sometimes ended with different population sizes. Those swings were too mixed, across only six seeds, to clear the project's usual bar: the uncertainty range must exclude zero, and at least three quarters of seeds must agree on the sign.

The middling-food world came closest to a Lamarckian gain — five of six seeds ended with more agents — but one dissenting seed kept the result from counting as reliable. Tight food leaned slightly negative, mostly because of one bad seed. Comfortable food was flat.

No run showed a startup crash problem. Diversity measures barely moved.

## How to read this

The mechanism works: children really do receive the parent's skill most of the time. Whole-population numbers are a noisy second step after that. At this scale, the honest recommendation is to keep the fresh-start default. Copying the skill adds a little runtime cost and some fallback cases, without a demonstrated payoff on the outcomes this comparison scored.

A later post asked whether the effect was hiding in the first moments of a child's life. It was not a hidden fitness gain.

Switch to **Technical** for the paired tables, telemetry, and reproduction commands.

## Related docs

- [Are we measuring at the wrong level?]({{ '/research/devlog/2026-06-04-are-we-measuring-at-the-wrong-level/' | relative_url }})
- [Earlier Baldwinian context]({{ '/research/devlog/2026-04-23-evolving-hyperparameter-genomes-foraging-learning-agents/' | relative_url }})
