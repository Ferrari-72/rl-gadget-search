"""Artifact helpers for training runs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_reinforce_artifacts(base_dir: Path, metrics: dict[str, object], *, run_name: str) -> Path:
    output_dir = base_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    rewards = metrics.get("episode_rewards", [])
    figure_path = output_dir / "reward_curve.png"
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(rewards) + 1), rewards)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("REINFORCE Reward Curve")
    plt.tight_layout()
    plt.savefig(figure_path)
    plt.close()

    return output_dir
