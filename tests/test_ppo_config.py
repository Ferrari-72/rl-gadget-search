from pathlib import Path

from rl_gadget_search.utils.config import load_simple_config


def test_load_ppo_config_parses_scalars():
    config = load_simple_config(Path("configs/ppo.yaml"))
    assert config["seed"] == 0
    assert config["total_episodes"] == 800
    assert config["rollout_episodes"] == 10
    assert config["ppo_epochs"] == 4
    assert config["clip_coef"] == 0.2
    assert config["reward_mode"] == "proportional_terminal"
