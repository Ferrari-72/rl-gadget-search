"""Run MCTS search and save artifacts."""

from pathlib import Path

from rl_gadget_search.search.mcts import run_mcts_experiment
from rl_gadget_search.utils.config import load_simple_config


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    config = load_simple_config(root / "configs" / "mcts.yaml")
    result = run_mcts_experiment(
        config,
        artifacts_root=root / "reports" / "results",
        run_name="mcts-default",
    )
    print(result["metrics"])
    print(f"artifacts: {result['artifact_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
