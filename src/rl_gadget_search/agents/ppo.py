"""Minimal PPO baseline for the fixed AND task."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from rl_gadget_search.envs.graph_assignment_env import GraphAssignmentEnv
from rl_gadget_search.models.mlp_policy import MLPPolicy
from rl_gadget_search.tasks.qubo_task import make_and_task
from rl_gadget_search.utils.logging import save_reinforce_artifacts
from rl_gadget_search.utils.seeding import set_global_seed


@dataclass
class EpisodeTrajectory:
    observations: list[torch.Tensor]
    actions: list[int]
    old_log_prob_sum: torch.Tensor
    reward: float
    is_valid: bool


def _obs_to_tensor(obs: dict[str, np.ndarray | int]) -> torch.Tensor:
    params = torch.tensor(obs["params"], dtype=torch.float32)
    assigned_mask = torch.tensor(obs["assigned_mask"], dtype=torch.float32)
    step_index = torch.tensor([obs["step_index"]], dtype=torch.float32)
    task_id = torch.tensor([obs["task_id"]], dtype=torch.float32)
    return torch.cat((params, assigned_mask, step_index, task_id), dim=0)


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    tensor = torch.tensor(values, dtype=torch.float32)
    if len(values) == 1:
        return [float(tensor.item())]
    normalized = (tensor - tensor.mean()) / (tensor.std(unbiased=False) + 1e-8)
    return normalized.tolist()


def _collect_episode(env: GraphAssignmentEnv, policy: MLPPolicy, seed: int) -> EpisodeTrajectory:
    obs, _ = env.reset(seed=seed)
    observations: list[torch.Tensor] = []
    actions: list[int] = []
    log_probs: list[torch.Tensor] = []
    done = False
    final_reward = 0.0
    final_info: dict[str, object] = {}

    while not done:
        obs_tensor = _obs_to_tensor(obs)
        logits, _ = policy(obs_tensor)
        dist = Categorical(logits=logits)
        action = int(dist.sample().item())
        observations.append(obs_tensor)
        actions.append(action)
        log_probs.append(dist.log_prob(torch.tensor(action)))
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        final_reward = float(reward)
        final_info = info

    verification = final_info.get("verification")
    is_valid = bool(getattr(verification, "is_valid", False))
    return EpisodeTrajectory(
        observations=observations,
        actions=actions,
        old_log_prob_sum=torch.stack(log_probs).sum().detach(),
        reward=final_reward,
        is_valid=is_valid,
    )


def _evaluate_trajectory(policy: MLPPolicy, trajectory: EpisodeTrajectory) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    log_probs: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    for obs_tensor, action in zip(trajectory.observations, trajectory.actions, strict=True):
        logits, value = policy(obs_tensor)
        dist = Categorical(logits=logits)
        action_tensor = torch.tensor(action)
        log_probs.append(dist.log_prob(action_tensor))
        values.append(value)
        entropies.append(dist.entropy())
    return torch.stack(log_probs).sum(), torch.stack(values).mean(), torch.stack(entropies).mean()


def run_ppo_smoke(
    total_episodes: int = 2,
    seed: int = 0,
    *,
    reward_mode: str = "proportional_terminal",
    learning_rate: float = 3e-3,
    hidden_dim: int = 64,
    rollout_episodes: int = 10,
    ppo_epochs: int = 4,
    clip_coef: float = 0.2,
    entropy_coef: float = 0.0,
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
    rollout: list[EpisodeTrajectory] = []

    for episode in range(total_episodes):
        trajectory = _collect_episode(env, policy, seed + episode)
        rollout.append(trajectory)
        episode_rewards.append(trajectory.reward)
        success_count += int(trajectory.is_valid)

        reached_update_boundary = len(rollout) == rollout_episodes or episode == total_episodes - 1
        if reached_update_boundary:
            normalized_returns = _normalize([traj.reward for traj in rollout])

            for _ in range(ppo_epochs):
                policy_losses: list[torch.Tensor] = []
                value_losses: list[torch.Tensor] = []
                entropy_terms: list[torch.Tensor] = []

                for trajectory, normalized_return in zip(rollout, normalized_returns, strict=True):
                    new_log_prob_sum, value_pred, entropy_mean = _evaluate_trajectory(policy, trajectory)
                    ratio = torch.exp(new_log_prob_sum - trajectory.old_log_prob_sum)
                    advantage = torch.tensor(normalized_return, dtype=torch.float32) - value_pred.detach()
                    unclipped = ratio * advantage
                    clipped = torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef) * advantage
                    policy_losses.append(-torch.min(unclipped, clipped))
                    value_target = torch.tensor(normalized_return, dtype=torch.float32)
                    value_losses.append(torch.nn.functional.mse_loss(value_pred, value_target))
                    entropy_terms.append(entropy_mean)

                loss = (
                    torch.stack(policy_losses).mean()
                    + value_coef * torch.stack(value_losses).mean()
                    - entropy_coef * torch.stack(entropy_terms).mean()
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            rollout.clear()

    return {
        "episode_rewards": episode_rewards,
        "success_rate": success_count / max(total_episodes, 1),
        "reward_mode": reward_mode,
        "clip_coef": clip_coef,
    }


def run_ppo_experiment(
    config: dict[str, object],
    *,
    artifacts_root: Path,
    run_name: str,
) -> dict[str, object]:
    metrics = run_ppo_smoke(
        total_episodes=int(config.get("total_episodes", 200)),
        seed=int(config.get("seed", 0)),
        reward_mode=str(config.get("reward_mode", "proportional_terminal")),
        learning_rate=float(config.get("learning_rate", 3e-3)),
        hidden_dim=int(config.get("hidden_dim", 64)),
        rollout_episodes=int(config.get("rollout_episodes", 10)),
        ppo_epochs=int(config.get("ppo_epochs", 4)),
        clip_coef=float(config.get("clip_coef", 0.2)),
        entropy_coef=float(config.get("entropy_coef", 0.0)),
        value_coef=float(config.get("value_coef", 0.5)),
    )
    artifact_dir = save_reinforce_artifacts(artifacts_root, metrics, run_name=run_name)
    return {"metrics": metrics, "artifact_dir": artifact_dir}
