# PettingZoo AEC adapter

`farm.core.environment.Environment` steps like a Gymnasium environment: `step`
returns a 5-tuple and dead agents are removed immediately. External PettingZoo
callers need the AEC contract instead: `reset` and `step` return `None`, a
terminated agent stays in `agents` until its final `step(None)`, and `last()`
reports reward accumulated since that agent last acted.

Use `make_pettingzoo_environment` or `PettingZooAECAdapter` for that contract.
The wrapped `Environment` still owns simulation state.

## Usage

```python
from farm.core.pettingzoo_adapter import make_pettingzoo_environment

env = make_pettingzoo_environment(seed=42, num_agents=3, max_steps=50)
env.reset(seed=42)
try:
    for agent in env.agent_iter():
        observation, reward, terminated, truncated, info = env.last()
        action = None if terminated or truncated else env.action_space(agent).sample()
        env.step(action)
finally:
    env.close()
```

`make_pettingzoo_environment` builds a small reset-stable adapter. Pass an
existing `SimulationConfig` to keep a custom world, or wrap a live
`Environment` with `PettingZooAECAdapter(environment)`.

To drive a populated environment you already constructed:

```python
from farm.core.pettingzoo_adapter import PettingZooAECAdapter, add_default_agents

adapter = PettingZooAECAdapter(
    environment,
    seed=11,
    agent_builder=lambda env: add_default_agents(env, 2),
)
adapter.reset(seed=11)
```

## Agent ID remapping

The adapter exposes stable PettingZoo IDs of the form `agent_<n>`:

- Default agents created by `add_default_agents` already use `agent_0`,
  `agent_1`, and so on. Those IDs pass through unchanged.
- Agents that enter with another environment ID, including offspring spawned
  mid-episode, are remapped to the next unused `agent_<n>` value.
- `possible_agents` keeps every remapped ID seen so far. `agents` lists the
  IDs that still need to act, including a dead agent that has not yet taken
  `step(None)`.

Callers should use the adapter IDs with `last()`, `observe()`, `step()`,
`action_space()`, and `observation_space()`. The original environment IDs stay
inside the wrapped `Environment`.

## Off-turn death rewards

`Environment.step` returns only the acting agent's reward. An agent that dies
on someone else's turn still records a terminal `step_reward` on the agent
object. The adapter credits that value into `rewards` immediately and into
`last()` when the dead agent is selected, so the final transition includes the
death penalty even though the agent did not take the killing action.

A dead agent remains selectable until that final `step(None)`. After the dead
step, `agent_selection` advances to the next live agent in round-robin order.
If several agents died in the same environment step, each one drains with
`step(None)` before play resumes. When every agent is gone, `agents` is empty
and `agent_iter()` stops.

## Related docs

- [Architecture](../concepts/architecture.md)
- [API reference](../reference/api-reference.md)
- [Usage examples](usage-examples.md)
