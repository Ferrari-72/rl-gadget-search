from rl_gadget_search.search.mcts import run_mcts_experiment, run_mcts_smoke


def test_mcts_smoke_returns_metrics():
    metrics = run_mcts_smoke(num_simulations=10)
    assert "best_reward" in metrics
    assert "best_is_valid" in metrics
    assert "best_assignment" in metrics


def test_run_mcts_experiment_writes_artifacts(tmp_path):
    config = {
        "seed": 0,
        "num_simulations": 10,
        "max_depth": 10,
        "reward_mode": "proportional_terminal",
        "exploration_constant": 1.4,
    }
    result = run_mcts_experiment(config, artifacts_root=tmp_path, run_name="mcts-test")
    assert result["metrics"]["reward_mode"] == "proportional_terminal"
    assert result["artifact_dir"].is_dir()
    assert (result["artifact_dir"] / "metrics.json").is_file()
