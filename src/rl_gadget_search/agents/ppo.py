"""Minimal PPO baseline for the fixed AND task."""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass
class EpisodeTrajectory:
    observations: list[torch.Tensor]
    actions: list[int]
    old_log_prob_sum: torch.Tensor
    reward: float
    is_valid: bool
    final_info: dict[str, object]
    expert_actions: int
    total_actions: int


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


def _collect_episode(env, policy: MLPPolicy, seed: int, *, use_expert: bool = True) -> EpisodeTrajectory:
    obs, _ = env.reset(seed=seed)
    observations: list[torch.Tensor] = []
    actions: list[int] = []
    log_probs: list[torch.Tensor] = []
    done = False
    episode_return = 0.0
    final_info: dict[str, object] = {}
    expert_ratio = float(getattr(env, "_expert_demo_ratio", 0.0))
    expert_actions = 0
    total_actions = 0

    while not done:
        obs_tensor = _obs_to_tensor(obs)
        logits, _ = policy(obs_tensor)
        dist = Categorical(logits=logits)
        if use_expert and expert_ratio > 0.0 and np.random.random() < expert_ratio and hasattr(env, "get_expert_action"):
            action = int(env.get_expert_action())
            expert_actions += 1
        else:
            action = int(dist.sample().item())
        total_actions += 1
        observations.append(obs_tensor)
        actions.append(action)
        log_probs.append(dist.log_prob(torch.tensor(action)))
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        episode_return += float(reward)
        final_info = info

    verification = final_info.get("verification")
    is_valid = bool(getattr(verification, "is_valid", False))
    return EpisodeTrajectory(
        observations=observations,
        actions=actions,
        old_log_prob_sum=torch.stack(log_probs).sum().detach(),
        reward=episode_return,
        is_valid=is_valid,
        final_info=final_info,
        expert_actions=expert_actions,
        total_actions=total_actions,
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
        setattr(env, "_expert_demo_ratio", 0.0)
        trajectory = _collect_episode(env, policy, seed + idx, use_expert=False)
        eval_rewards.append(float(trajectory.reward))
        success_count += int(trajectory.is_valid)
    total = len(eval_rewards)
    return {
        "success_rate": float(success_count / max(total, 1)),
        "reward_mean": float(np.mean(eval_rewards) if eval_rewards else 0.0),
    }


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
    init_model_path: str = "",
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
    if init_model_path.strip():
        checkpoint = torch.load(init_model_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        policy.load_state_dict(state_dict, strict=True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    episode_rewards: list[float] = []
    success_count = 0
    rollout: list[EpisodeTrajectory] = []
    successful_structures: list[dict[str, object]] = []
    expert_ratio_trace: list[float] = []
    expert_takeover_ratio_trace: list[float] = []
    no_expert_eval_trace: list[dict[str, float | int]] = []
    best_post_anneal_success_rate = -1.0
    best_post_anneal_episode = -1
    best_post_anneal_state_dict: dict[str, torch.Tensor] | None = None
    anneal_steps = max(int(total_episodes * max(0.0, min(1.0, expert_demo_anneal_portion))), 1)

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
        if env_mode == "construction" and current_expert_ratio > 0.0:
            setattr(env, "_expert_demo_ratio", float(current_expert_ratio))
        else:
            setattr(env, "_expert_demo_ratio", 0.0)
        trajectory = _collect_episode(env, policy, seed + episode)
        takeover_ratio = float(trajectory.expert_actions / max(trajectory.total_actions, 1))
        expert_takeover_ratio_trace.append(takeover_ratio)
        rollout.append(trajectory)
        episode_rewards.append(trajectory.reward)
        success_count += int(trajectory.is_valid)
        if trajectory.is_valid and env_mode == "construction" and len(successful_structures) < 20:
            structure_eval = trajectory.final_info.get("structure_evaluation")
            successful_structures.append(
                {
                    "episode": episode,
                    "reward": trajectory.reward,
                    "node_mask": list(trajectory.final_info.get("node_mask", ())),
                    "edge_mask": list(trajectory.final_info.get("edge_mask", ())),
                    "best_h": list(getattr(structure_eval, "best_h", ())),
                    "best_J": list(getattr(structure_eval, "best_J", ())),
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
            eval_success_rate = float(eval_result["success_rate"])
            no_expert_eval_trace.append(
                {
                    "episode": episode + 1,
                    "success_rate": eval_success_rate,
                    "reward_mean": float(eval_result["reward_mean"]),
                }
            )
            if episode >= anneal_steps and eval_success_rate > best_post_anneal_success_rate:
                best_post_anneal_success_rate = eval_success_rate
                best_post_anneal_episode = episode + 1
                best_post_anneal_state_dict = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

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
        "env_mode": env_mode,
        "expert_demo_ratio_start": expert_demo_ratio,
        "expert_demo_ratio_final": expert_demo_ratio_final,
        "expert_demo_anneal_portion": expert_demo_anneal_portion,
        "expert_ratio_trace": expert_ratio_trace,
        "expert_takeover_ratio_trace": expert_takeover_ratio_trace,
        "expert_takeover_ratio_mean": float(np.mean(expert_takeover_ratio_trace) if expert_takeover_ratio_trace else 0.0),
        "no_expert_eval_trace": no_expert_eval_trace,
        "best_post_anneal_no_expert_success_rate": best_post_anneal_success_rate,
        "best_post_anneal_no_expert_episode": best_post_anneal_episode,
        "best_post_anneal_no_expert_state_dict": best_post_anneal_state_dict,
        "final_state_dict": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
        "task_names": names,
        "initial_expert_template_count": int(getattr(env, "expert_template_count", 0)),
        "successful_structures": successful_structures,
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
        init_model_path=str(config.get("init_model_path", "")),
    )
    best_state_dict = metrics.pop("best_post_anneal_no_expert_state_dict", None)
    final_state_dict = metrics.pop("final_state_dict")
    artifact_dir = save_reinforce_artifacts(artifacts_root, metrics, run_name=run_name)
    latest_model_path = artifact_dir / "latest_model.pt"
    torch.save({"state_dict": final_state_dict, "tag": "latest_final"}, latest_model_path)
    # Save best checkpoint only from post-anneal no-expert evaluations.
    best_model_path = None
    if best_state_dict is not None:
        best_model_path = artifact_dir / "best_post_anneal_no_expert_model.pt"
        torch.save(
            {
                "state_dict": best_state_dict,
                "metric": "post_anneal_no_expert_success_rate",
                "success_rate": float(metrics.get("best_post_anneal_no_expert_success_rate", -1.0)),
                "episode": int(metrics.get("best_post_anneal_no_expert_episode", -1)),
            },
            best_model_path,
        )
    # Always save the final policy parameters as a fallback.
    final_model_path = artifact_dir / "final_model.pt"
    torch.save(
        {
            "state_dict": final_state_dict,
            "tag": "final",
        },
        final_model_path,
    )
    return {
        "metrics": metrics,
        "artifact_dir": artifact_dir,
        "best_model_path": str(best_model_path) if best_model_path is not None else None,
        "final_model_path": str(final_model_path),
    }
