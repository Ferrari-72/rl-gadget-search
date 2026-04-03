from rl_gadget_search.agents.ppo import run_ppo_experiment, run_ppo_smoke


def test_ppo_smoke_returns_metrics():
    metrics = run_ppo_smoke(total_episodes=2)
    assert "episode_rewards" in metrics
    assert "success_rate" in metrics
    assert len(metrics["episode_rewards"]) == 2


def test_run_ppo_experiment_writes_artifacts(tmp_path):
    config = {
        "seed": 0,
        "total_episodes": 2,
        "reward_mode": "proportional_terminal",
        "rollout_episodes": 2,
        "ppo_epochs": 1,
        "clip_coef": 0.2,
    }
    result = run_ppo_experiment(config, artifacts_root=tmp_path, run_name="ppo-test")
    assert result["metrics"]["reward_mode"] == "proportional_terminal"
    assert result["artifact_dir"].is_dir()
    assert (result["artifact_dir"] / "metrics.json").is_file()
