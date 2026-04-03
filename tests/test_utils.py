from pathlib import Path

from rl_gadget_search.utils.logging import save_reinforce_artifacts
from rl_gadget_search.utils.seeding import set_global_seed


def test_set_global_seed_is_repeatable():
    a = set_global_seed(123)
    b = set_global_seed(123)
    assert a == b == 123


def test_save_reinforce_artifacts_writes_json_and_plot(tmp_path: Path):
    metrics = {
        "episode_rewards": [-3.0, -2.0, -1.0],
        "success_rate": 0.0,
        "reward_mode": "proportional_terminal",
    }
    output_dir = save_reinforce_artifacts(tmp_path, metrics, run_name="smoke")
    assert (output_dir / "metrics.json").is_file()
    assert (output_dir / "reward_curve.png").is_file()
