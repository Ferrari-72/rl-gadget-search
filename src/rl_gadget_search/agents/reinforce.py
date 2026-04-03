"""Minimal REINFORCE baseline for the fixed AND task."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from rl_gadget_search.envs.graph_assignment_env import GraphAssignmentEnv
from rl_gadget_search.models.mlp_policy import MLPPolicy
from rl_gadget_search.tasks.qubo_task import make_and_task
from rl_gadget_search.utils.logging import save_reinforce_artifacts
from rl_gadget_search.utils.seeding import set_global_seed


def _obs_to_tensor(obs: dict[str, np.ndarray | int]) -> torch.Tensor:
    params = torch.tensor(obs["params"], dtype=torch.float32)
    assigned_mask = torch.tensor(obs["assigned_mask"], dtype=torch.float32)
    step_index = torch.tensor([obs["step_index"]], dtype=torch.float32)
    task_id = torch.tensor([obs["task_id"]], dtype=torch.float32)
    return torch.cat((params, assigned_mask, step_index, task_id), dim=0)


def normalize_returns(returns: list[float]) -> list[float]:
    if not returns:
        return []
    returns_tensor = torch.tensor(returns, dtype=torch.float32)
    if len(returns) == 1:
        return [float(returns_tensor.item())]
    normalized = (returns_tensor - returns_tensor.mean()) / (returns_tensor.std(unbiased=False) + 1e-8)
    return normalized.tolist()


def compute_advantages(returns: list[float], baselines: list[float]) -> list[float]:
    return [ret - baseline for ret, baseline in zip(returns, baselines, strict=True)]


def run_reinforce_smoke(
    total_episodes: int = 2,
    seed: int = 0,
    *,
    episodes_per_update: int = 10,
    reward_mode: str = "proportional_terminal",
    learning_rate: float = 1e-2,
    hidden_dim: int = 64,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
) -> dict[str, object]:
    set_global_seed(seed)

    env = GraphAssignmentEnv(make_and_task(), reward_mode=reward_mode)
    sample_obs, _ = env.reset(seed=seed)
    input_dim = int(_obs_to_tensor(sample_obs).numel())
    policy = MLPPolicy(input_dim=input_dim, action_dim=env.action_space.n, hidden_dim=hidden_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    episode_rewards: list[float] = []
    success_count = 0
    batch_log_prob_sums: list[torch.Tensor] = []
    batch_value_means: list[torch.Tensor] = []
    batch_entropy_means: list[torch.Tensor] = []
    batch_rewards: list[float] = []

    for episode in range(total_episodes):
        obs, _ = env.reset(seed=seed + episode)
        log_probs: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        done = False
        final_reward = 0.0
        final_info: dict[str, object] = {}

        while not done:
            obs_tensor = _obs_to_tensor(obs)
            logits, value = policy(obs_tensor)
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            values.append(value)
            entropies.append(dist.entropy())
            obs, reward, terminated, truncated, info = env.step(int(action.item()))
            done = terminated or truncated
            final_reward = float(reward)
            final_info = info

        batch_log_prob_sums.append(torch.stack(log_probs).sum())
        batch_value_means.append(torch.stack(values).mean())
        batch_entropy_means.append(torch.stack(entropies).mean())
        batch_rewards.append(final_reward)

        episode_rewards.append(final_reward)
        verification = final_info.get("verification")
        if verification is not None and getattr(verification, "is_valid", False):
            success_count += 1

        reached_update_boundary = len(batch_rewards) == episodes_per_update or episode == total_episodes - 1
        if reached_update_boundary:
            value_predictions = [float(v.detach().item()) for v in batch_value_means]
            normalized_returns = normalize_returns(batch_rewards)
            normalized_baselines = normalize_returns(value_predictions)
            advantages = compute_advantages(normalized_returns, normalized_baselines)

            policy_loss_terms = [
                -log_prob_sum * advantage
                for log_prob_sum, advantage in zip(batch_log_prob_sums, advantages, strict=True)
            ]
            value_targets = torch.tensor(normalized_returns, dtype=torch.float32)
            value_preds = torch.stack(batch_value_means)
            value_loss = torch.nn.functional.mse_loss(value_preds, value_targets)
            entropy_bonus = torch.stack(batch_entropy_means).mean()

            loss = torch.stack(policy_loss_terms).sum() + value_coef * value_loss - entropy_coef * entropy_bonus
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_log_prob_sums.clear()
            batch_value_means.clear()
            batch_entropy_means.clear()
            batch_rewards.clear()

    return {
        "episode_rewards": episode_rewards,
        "success_rate": success_count / max(total_episodes, 1),
        "reward_mode": reward_mode,
        "entropy_coef": entropy_coef,
        "value_coef": value_coef,
    }


def run_reinforce_experiment(
    config: dict[str, object],
    *,
    artifacts_root: Path,
    run_name: str,
) -> dict[str, object]:
    metrics = run_reinforce_smoke(
        total_episodes=int(config.get("total_episodes", 200)),
        seed=int(config.get("seed", 0)),
        episodes_per_update=int(config.get("episodes_per_update", 10)),
        reward_mode=str(config.get("reward_mode", "proportional_terminal")),
        learning_rate=float(config.get("learning_rate", 1e-2)),
        hidden_dim=int(config.get("hidden_dim", 64)),
        entropy_coef=float(config.get("entropy_coef", 0.01)),
        value_coef=float(config.get("value_coef", 0.5)),
    )
    artifact_dir = save_reinforce_artifacts(artifacts_root, metrics, run_name=run_name)
    return {"metrics": metrics, "artifact_dir": artifact_dir}
