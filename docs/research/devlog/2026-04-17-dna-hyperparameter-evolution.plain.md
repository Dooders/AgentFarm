This is the first write-up of AgentFarm's genetics-style evolution work, told without the implementation detail.

The idea is simple: instead of treating an agent's settings as loose knobs, AgentFarm now stores them as genes. Each gene has a legal range. When an agent reproduces, offspring can inherit those genes, mix them, and receive small mutations. That makes experiments easier to audit and harder to break by accident.

Two short comparison runs showed a familiar trade-off:

- Stronger selection with milder mutation found better scores, but it also pushed one learning setting to the lowest allowed value.
- Weaker selection with more mutation kept more variety, and the best score barely moved.

The pipeline works from start to finish. The next step is gentler mutation, plus a guard so "better" does not just mean "hit the edge of the allowed range."

Switch to **Technical** for the design notes, run artifacts, and the original write-up.

## Related docs

- [Hyperparameter chromosome design]({{ '/design/hyperparameter_chromosome/' | relative_url }})
- [Convergence experiment notes]({{ '/research/experiments/hyperparameter_evolution_convergence/' | relative_url }})
