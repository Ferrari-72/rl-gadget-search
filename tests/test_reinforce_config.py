from pathlib import Path

from rl_gadget_search.utils.config import load_simple_config


def test_load_simple_config_parses_scalars():
    config = load_simple_config(Path("configs/reinforce.yaml"))
    assert config["seed"] == 0
    assert config["total_episodes"] == 800
    assert config["episodes_per_update"] == 5
    assert config["learning_rate"] == 0.01
    assert config["reward_mode"] == "proportional_terminal"
    assert config["entropy_coef"] == 0.0
    assert config["value_coef"] == 0.0
