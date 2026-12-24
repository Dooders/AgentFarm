Before building richer ways to inherit a parent's learned skill, the project needed to know whether there was any skill worth inheriting. Earlier posts had found that default learning is hard to see, and that copying a parent's skill did not reliably help offspring. So this post ran a gate: in a world designed to make learning easier, does a trained policy make better decisions than a fresh one?

It passes — but only after the comparison is made fair, and the real gain is much smaller than it first looked.

## Why the first number was wrong

An early version compared a trained policy with a fresh network that always picked its single favorite action. That fresh network often got stuck and died. The huge apparent gain was mostly survival: the trained agent lived, the broken one did not.

The fair comparison uses the same action style agents actually use in the simulation. Then both fresh and trained agents survive, and what remains is a modest foraging improvement.

## What the fair test found

In three food worlds and six seeds, a trained policy earned about 15 to 18 more reward by age 10 than its own fresh start. Every seed agreed, and the uncertainty ranges sat above zero. By age 50 the edge grew to about 30. That is a few percent better foraging, not a transformed agent.

![Per-profile transferable decision-signal with 95% CI]({{ '/research/devlog/figures/transferable_signal_budget.png' | relative_url }})

![Decision-quality edge compounds with agent age]({{ '/research/devlog/figures/transferable_signal_reward_vs_age.png' | relative_url }})

The policies really did change during life. The important part is that, on a fair baseline, the change was a small improvement.

## What this means for inheritance

There is a real prize, and it is small. Later inheritance experiments should be judged on early-life reward, against a fresh-start child, not against a broken controller. Survival is not the thing being transferred in this setup. Foraging quality is.

The gate says a signal exists. It does not say that handing that signal to a child will help. The next posts test that.

Switch to **Technical** for the regime details, the two-tier measurement, and reproduction commands.

## Related docs

- [Is the DQN actually learning?]({{ '/research/devlog/2026-05-16-is-the-dqn-actually-learning/' | relative_url }})
- [The inheritance ladder doesn't climb]({{ '/research/devlog/2026-07-08-inheritance-ladder-warm-start-clamps-offspring/' | relative_url }})
- [Inherited payload design]({{ '/design/inherited_payload_design/' | relative_url }})
