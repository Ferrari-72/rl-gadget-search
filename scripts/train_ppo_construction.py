"""Run PPO on the structure-construction environment."""

from pathlib import Path

from rl_gadget_search.agents.ppo import run_ppo_experiment
from rl_gadget_search.utils.config import load_simple_config


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    config = load_simple_config(root / "configs" / "ppo_construction.yaml")
    result = run_ppo_experiment(
        config,
        artifacts_root=root / "reports" / "results",
        run_name="ppo-construction",
    )
    print(result["metrics"])
    print(f"artifacts: {result['artifact_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
