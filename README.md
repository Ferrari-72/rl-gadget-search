# RL Gadget Search

Research prototype for constructing small weighted QUBO gadgets from truth-table constraints with reinforcement learning and search baselines.

## Current Scope

This prototype currently covers:

- a fixed 4-node complete-graph QUBO task
- AND truth-table semantics with pins `[1, 2, 3]`
- a Python verifier aligned with the Julia reference energy function
- a Gymnasium environment for sequential weight assignment
- a Gymnasium environment for structure-only construction (`add_node`/`add_edge`/`stop`)
- a minimal REINFORCE baseline
- a minimal PPO baseline
- a minimal MCTS baseline

## Quickstart

```bash
uv sync
uv run --with-editable . python scripts/validate_known_solution.py
uv run --with-editable . python scripts/train_reinforce.py
uv run --with-editable . python scripts/train_ppo.py
uv run --with-editable . python scripts/train_reinforce_construction.py
uv run --with-editable . python scripts/train_ppo_construction.py
uv run --with-editable . python scripts/run_mcts.py
```

The validation script checks the known Julia reference solution.

The training script saves artifacts to:

`reports/results/reinforce-default`

and

`reports/results/ppo-default`

and

`reports/results/mcts-default`

Artifacts currently include:

- `metrics.json`
- `reward_curve.png`

## Current Status

- Milestone 1 is implemented and tested.
- REINFORCE is running and shows better reward than the first smoke baseline, but it does not yet reach non-zero success rate.
- PPO is also running and saving artifacts, but it likewise has not yet reached non-zero success rate on the AND task.
- MCTS is also implemented and runnable; with the current default configuration it reached `best_reward = -1`, which is still worse than the near-`0` plateau reached by the RL baselines.
- The current best default config is `reward_mode=proportional_terminal`, `episodes_per_update=5`, `total_episodes=800`.
- Value-baseline and entropy-capable REINFORCE code exists, but those knobs are currently left at `0.0` in the default config because they have not yet shown a consistent benefit on this task.
