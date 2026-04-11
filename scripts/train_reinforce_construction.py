"""Run REINFORCE on the structure-construction environment."""

from pathlib import Path

from rl_gadget_search.agents.reinforce import run_reinforce_experiment
from rl_gadget_search.utils.config import load_simple_config


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    config = load_simple_config(root / "configs" / "reinforce_construction.yaml")
    result = run_reinforce_experiment(
        config,
        artifacts_root=root / "reports" / "results",
        run_name="reinforce-construction",
    )
    print(result["metrics"])
    print(f"artifacts: {result['artifact_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
