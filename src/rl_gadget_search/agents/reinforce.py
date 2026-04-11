"""Minimal REINFORCE baseline for the fixed AND task."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from rl_gadget_search.envs import GraphAssignmentEnv, GraphConstructionEnv
from rl_gadget_search.models.mlp_policy import MLPPolicy
from rl_gadget_search.tasks.qubo_task import QuboTask, make_task_by_name
from rl_gadget_search.utils.expert_bootstrap import load_expert_templates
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


def _scheduled_expert_ratio(
    episode: int,
    total_episodes: int,
    *,
    start_ratio: float,
    final_ratio: float,
    anneal_portion: float,
) -> float:
    if total_episodes <= 1:
        return float(final_ratio)
    portion = max(0.0, min(1.0, anneal_portion))
    if portion == 0.0:
        return float(final_ratio)
    anneal_steps = max(int(total_episodes * portion), 1)
    if episode >= anneal_steps:
        return float(final_ratio)
    progress = episode / float(anneal_steps)
    return float(start_ratio + (final_ratio - start_ratio) * progress)


def _parse_bootstrap_paths(raw_paths: object) -> list[str]:
    if isinstance(raw_paths, list):
        return [str(item).strip() for item in raw_paths if str(item).strip()]
    if isinstance(raw_paths, str):
        return [segment.strip() for segment in raw_paths.split(",") if segment.strip()]
    return []


def _parse_task_names(raw_names: object) -> list[str]:
    if isinstance(raw_names, list):
        names = [str(item).strip().lower() for item in raw_names if str(item).strip()]
    elif isinstance(raw_names, str):
        names = [segment.strip().lower() for segment in raw_names.split(",") if segment.strip()]
    else:
        names = []
    return names or ["and"]


def _make_env(
    *,
    task: QuboTask,
    task_id: int,
    env_mode: str,
    reward_mode: str,
    max_steps: int,
    max_weight_trials: int,
    min_stop_steps: int,
    novelty_reward_coef: float,
    enforce_lattice_edges: bool,
    expert_templates: list[tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
):
    if env_mode == "assignment":
        return GraphAssignmentEnv(task, task_id=task_id, reward_mode=reward_mode)
    if env_mode == "construction":
        return GraphConstructionEnv(
            task,
            task_id=task_id,
            max_steps=max_steps,
            max_weight_trials=max_weight_trials,
            min_stop_steps=min_stop_steps,
            novelty_reward_coef=novelty_reward_coef,
            enforce_lattice_edges=enforce_lattice_edges,
            expert_templates=expert_templates,
        )
    raise ValueError(f"Unsupported env_mode={env_mode!r}")


def _evaluate_without_expert(
    env_pool: list[GraphAssignmentEnv | GraphConstructionEnv],
    policy: MLPPolicy,
    *,
    eval_episodes: int,
    seed: int,
) -> dict[str, float]:
    eval_rewards: list[float] = []
    success_count = 0
    for idx in range(max(eval_episodes, 1)):
        env = env_pool[idx % len(env_pool)]
        obs, _ = env.reset(seed=seed + idx)
        done = False
        episode_return = 0.0
        final_info: dict[str, object] = {}
        while not done:
            obs_tensor = _obs_to_tensor(obs)
            logits, _ = policy(obs_tensor)
            action = int(Categorical(logits=logits).sample().item())
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_return += float(reward)
            final_info = info
        eval_rewards.append(episode_return)
        verification = final_info.get("verification")
        success_count += int(bool(getattr(verification, "is_valid", False)))
    total = len(eval_rewards)
    return {
        "success_rate": float(success_count / max(total, 1)),
        "reward_mean": float(np.mean(eval_rewards) if eval_rewards else 0.0),
    }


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
    env_mode: str = "assignment",
    max_steps: int = 12,
    max_weight_trials: int = 512,
    min_stop_steps: int = 4,
    expert_demo_ratio: float = 0.0,
    expert_demo_ratio_final: float = 0.0,
    expert_demo_anneal_portion: float = 0.7,
    expert_bootstrap_paths: list[str] | None = None,
    expert_bootstrap_max_templates: int = 256,
    task_names: list[str] | None = None,
    novelty_reward_coef: float = 0.5,
    enforce_lattice_edges: bool = False,
    eval_interval: int = 50,
    eval_episodes: int = 12,
) -> dict[str, object]:
    set_global_seed(seed)
    repo_root = Path(__file__).resolve().parents[3]
    bootstrap_templates = (
        load_expert_templates(repo_root, expert_bootstrap_paths, max_templates=expert_bootstrap_max_templates)
        if env_mode == "construction" and expert_bootstrap_paths
        else []
    )

    names = _parse_task_names(task_names or ["and"])
    tasks = [make_task_by_name(name) for name in names]
    env_pool = [
        _make_env(
            task=task,
            task_id=task_idx,
            env_mode=env_mode,
            reward_mode=reward_mode,
            max_steps=max_steps,
            max_weight_trials=max_weight_trials,
            min_stop_steps=min_stop_steps,
            novelty_reward_coef=novelty_reward_coef,
            enforce_lattice_edges=enforce_lattice_edges,
            expert_templates=bootstrap_templates,
        )
        for task_idx, task in enumerate(tasks)
    ]
    env = env_pool[0]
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
    successful_structures: list[dict[str, object]] = []
    expert_ratio_trace: list[float] = []
    expert_takeover_ratio_trace: list[float] = []
    no_expert_eval_trace: list[dict[str, float | int]] = []

    for episode in range(total_episodes):
        env = env_pool[episode % len(env_pool)]
        current_expert_ratio = _scheduled_expert_ratio(
            episode,
            total_episodes,
            start_ratio=expert_demo_ratio,
            final_ratio=expert_demo_ratio_final,
            anneal_portion=expert_demo_anneal_portion,
        )
        expert_ratio_trace.append(current_expert_ratio)
        obs, _ = env.reset(seed=seed + episode)
        log_probs: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        done = False
        episode_return = 0.0
        final_info: dict[str, object] = {}
        expert_actions = 0
        total_actions = 0

        while not done:
            obs_tensor = _obs_to_tensor(obs)
            logits, value = policy(obs_tensor)
            dist = Categorical(logits=logits)
            if env_mode == "construction" and current_expert_ratio > 0.0 and np.random.random() < current_expert_ratio:
                action = torch.tensor(env.get_expert_action(), dtype=torch.int64)
                expert_actions += 1
            else:
                action = dist.sample()
            total_actions += 1
            log_probs.append(dist.log_prob(action))
            values.append(value)
            entropies.append(dist.entropy())
            obs, reward, terminated, truncated, info = env.step(int(action.item()))
            done = terminated or truncated
            episode_return += float(reward)
            final_info = info

        batch_log_prob_sums.append(torch.stack(log_probs).sum())
        batch_value_means.append(torch.stack(values).mean())
        batch_entropy_means.append(torch.stack(entropies).mean())
        batch_rewards.append(episode_return)

        episode_rewards.append(episode_return)
        expert_takeover_ratio_trace.append(float(expert_actions / max(total_actions, 1)))
        verification = final_info.get("verification")
        if verification is not None and getattr(verification, "is_valid", False):
            success_count += 1
            if env_mode == "construction" and len(successful_structures) < 20:
                successful_structures.append(
                    {
                        "episode": episode,
                        "reward": episode_return,
                        "node_mask": list(final_info.get("node_mask", ())),
                        "edge_mask": list(final_info.get("edge_mask", ())),
                        "best_h": list(getattr(final_info.get("structure_evaluation"), "best_h", ())),
                        "best_J": list(getattr(final_info.get("structure_evaluation"), "best_J", ())),
                        "task": str(getattr(env.task, "name", "unknown")),
                    }
                )

        if eval_interval > 0 and ((episode + 1) % eval_interval == 0 or episode == total_episodes - 1):
            eval_result = _evaluate_without_expert(
                env_pool,
                policy,
                eval_episodes=eval_episodes,
                seed=seed + 100000 + (episode * 17),
            )
            no_expert_eval_trace.append(
                {
                    "episode": episode + 1,
                    "success_rate": float(eval_result["success_rate"]),
                    "reward_mean": float(eval_result["reward_mean"]),
                }
            )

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
        "env_mode": env_mode,
        "expert_demo_ratio_start": expert_demo_ratio,
        "expert_demo_ratio_final": expert_demo_ratio_final,
        "expert_demo_anneal_portion": expert_demo_anneal_portion,
        "expert_ratio_trace": expert_ratio_trace,
        "expert_takeover_ratio_trace": expert_takeover_ratio_trace,
        "expert_takeover_ratio_mean": float(np.mean(expert_takeover_ratio_trace) if expert_takeover_ratio_trace else 0.0),
        "no_expert_eval_trace": no_expert_eval_trace,
        "task_names": names,
        "initial_expert_template_count": int(getattr(env, "expert_template_count", 0)),
        "successful_structures": successful_structures,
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
        env_mode=str(config.get("env_mode", "assignment")),
        max_steps=int(config.get("max_steps", 12)),
        max_weight_trials=int(config.get("max_weight_trials", 512)),
        min_stop_steps=int(config.get("min_stop_steps", 4)),
        expert_demo_ratio=float(config.get("expert_demo_ratio", 0.0)),
        expert_demo_ratio_final=float(config.get("expert_demo_ratio_final", 0.0)),
        expert_demo_anneal_portion=float(config.get("expert_demo_anneal_portion", 0.7)),
        expert_bootstrap_paths=_parse_bootstrap_paths(config.get("expert_bootstrap_paths", [])),
        expert_bootstrap_max_templates=int(config.get("expert_bootstrap_max_templates", 256)),
        task_names=_parse_task_names(config.get("task_names", "and")),
        novelty_reward_coef=float(config.get("novelty_reward_coef", 0.5)),
        enforce_lattice_edges=bool(config.get("enforce_lattice_edges", False)),
        eval_interval=int(config.get("eval_interval", 50)),
        eval_episodes=int(config.get("eval_episodes", 12)),
    )
    artifact_dir = save_reinforce_artifacts(artifacts_root, metrics, run_name=run_name)
    return {"metrics": metrics, "artifact_dir": artifact_dir}
