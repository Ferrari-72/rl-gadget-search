from pathlib import Path


def test_readme_mentions_validate_and_reinforce_scripts():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    content = readme.read_text(encoding="utf-8")
    assert "validate_known_solution.py" in content
    assert "train_reinforce.py" in content
    assert "train_ppo.py" in content
    assert "run_mcts.py" in content
    assert "reports/results/reinforce-default" in content
    assert "reports/results/ppo-default" in content
    assert "reports/results/mcts-default" in content
