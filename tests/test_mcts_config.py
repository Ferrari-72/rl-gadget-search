from pathlib import Path

from rl_gadget_search.utils.config import load_simple_config


def test_load_mcts_config_parses_scalars():
    config = load_simple_config(Path("configs/mcts.yaml"))
    assert config["seed"] == 0
    assert config["num_simulations"] == 500
    assert config["max_depth"] == 10
    assert config["exploration_constant"] == 1.4
    assert config["reward_mode"] == "proportional_terminal"
