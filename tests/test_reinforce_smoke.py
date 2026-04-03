from rl_gadget_search.agents.reinforce import (
    compute_advantages,
    normalize_returns,
    run_reinforce_experiment,
    run_reinforce_smoke,
)


def test_normalize_returns_centers_batch():
    normalized = normalize_returns([1.0, 2.0, 3.0])
    assert len(normalized) == 3
    assert round(sum(normalized), 6) == 0.0


def test_compute_advantages_subtracts_value_baseline():
    advantages = compute_advantages([1.0, 2.0, -1.0], [0.5, 1.5, -0.5])
    assert advantages == [0.5, 0.5, -0.5]


def test_reinforce_smoke_returns_metrics():
    metrics = run_reinforce_smoke(total_episodes=2)
    assert "episode_rewards" in metrics
    assert "success_rate" in metrics
    assert len(metrics["episode_rewards"]) == 2


def test_reinforce_smoke_uses_terminal_proportional_reward():
    metrics = run_reinforce_smoke(total_episodes=1, entropy_coef=0.01, value_coef=0.5)
    assert metrics["reward_mode"] == "proportional_terminal"
    assert metrics["entropy_coef"] == 0.01
    assert metrics["value_coef"] == 0.5


def test_run_reinforce_experiment_writes_artifacts(tmp_path):
    config = {
        "seed": 0,
        "total_episodes": 2,
        "episodes_per_update": 2,
        "reward_mode": "proportional_terminal",
    }
    result = run_reinforce_experiment(config, artifacts_root=tmp_path, run_name="test-run")
    assert result["metrics"]["reward_mode"] == "proportional_terminal"
    assert result["artifact_dir"].is_dir()
    assert (result["artifact_dir"] / "metrics.json").is_file()
