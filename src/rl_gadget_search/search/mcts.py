"""Minimal MCTS baseline for the fixed AND task."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from rl_gadget_search.reward.shaping import energy_gap_reward, proportional_terminal_reward, sparse_reward
from rl_gadget_search.tasks.qubo_task import make_and_task
from rl_gadget_search.utils.logging import save_reinforce_artifacts
from rl_gadget_search.utils.seeding import set_global_seed
from rl_gadget_search.verifier.qubo import evaluate_assignment


def _compute_reward(verification, reward_mode: str) -> float:
    if reward_mode == "sparse":
        return sparse_reward(verification.is_valid)
    if reward_mode == "energy_gap":
        return energy_gap_reward(verification)
    if reward_mode == "proportional_terminal":
        return proportional_terminal_reward(verification)
    raise ValueError(f"Unsupported reward_mode={reward_mode!r}")


@dataclass
class SearchNode:
    partial_assignment: tuple[int, ...]
    depth: int
    visit_count: int = 0
    total_value: float = 0.0
    children: dict[int, "SearchNode"] = field(default_factory=dict)
    untried_actions: list[int] = field(default_factory=list)


def _ucb_score(parent_visits: int, child: SearchNode, exploration_constant: float) -> float:
    if child.visit_count == 0:
        return float("inf")
    exploit = child.total_value / child.visit_count
    explore = exploration_constant * math.sqrt(math.log(parent_visits) / child.visit_count)
    return exploit + explore


def _rollout(
    partial_assignment: tuple[int, ...],
    *,
    weight_values: tuple[int, ...],
    reward_mode: str,
) -> tuple[float, bool, tuple[int, ...]]:
    task = make_and_task()
    full_assignment = list(partial_assignment)
    while len(full_assignment) < len(task.parameter_names):
        full_assignment.append(random.choice(weight_values))
    h = tuple(full_assignment[: task.num_nodes])
    J = tuple(full_assignment[task.num_nodes :])
    verification = evaluate_assignment(task, h, J)
    reward = _compute_reward(verification, reward_mode)
    return reward, verification.is_valid, tuple(full_assignment)


def run_mcts_smoke(
    num_simulations: int = 10,
    seed: int = 0,
    *,
    max_depth: int = 10,
    reward_mode: str = "proportional_terminal",
    exploration_constant: float = 1.4,
    weight_values: tuple[int, ...] = (-4, -3, -2, -1, 0, 1, 2, 3, 4),
) -> dict[str, object]:
    set_global_seed(seed)
    root = SearchNode(partial_assignment=(), depth=0, untried_actions=list(weight_values))
    best_reward = float("-inf")
    best_is_valid = False
    best_assignment: tuple[int, ...] = ()
    best_reward_history: list[float] = []

    for _ in range(num_simulations):
        node = root
        path = [node]

        while not node.untried_actions and node.children and node.depth < max_depth:
            parent_visits = max(node.visit_count, 1)
            node = max(
                node.children.values(),
                key=lambda child: _ucb_score(parent_visits, child, exploration_constant),
            )
            path.append(node)

        if node.untried_actions and node.depth < max_depth:
            action = node.untried_actions.pop()
            child_assignment = node.partial_assignment + (action,)
            child = SearchNode(
                partial_assignment=child_assignment,
                depth=node.depth + 1,
                untried_actions=list(weight_values),
            )
            node.children[action] = child
            node = child
            path.append(node)

        reward, is_valid, assignment = _rollout(
            node.partial_assignment,
            weight_values=weight_values,
            reward_mode=reward_mode,
        )
        if reward > best_reward:
            best_reward = reward
            best_is_valid = is_valid
            best_assignment = assignment
        best_reward_history.append(best_reward)

        for visited in path:
            visited.visit_count += 1
            visited.total_value += reward

    return {
        "episode_rewards": best_reward_history,
        "best_reward": best_reward,
        "best_is_valid": best_is_valid,
        "best_assignment": best_assignment,
        "reward_mode": reward_mode,
        "exploration_constant": exploration_constant,
    }


def run_mcts_experiment(
    config: dict[str, object],
    *,
    artifacts_root: Path,
    run_name: str,
) -> dict[str, object]:
    metrics = run_mcts_smoke(
        num_simulations=int(config.get("num_simulations", 500)),
        seed=int(config.get("seed", 0)),
        max_depth=int(config.get("max_depth", 10)),
        reward_mode=str(config.get("reward_mode", "proportional_terminal")),
        exploration_constant=float(config.get("exploration_constant", 1.4)),
    )
    artifact_dir = save_reinforce_artifacts(artifacts_root, metrics, run_name=run_name)
    return {"metrics": metrics, "artifact_dir": artifact_dir}
