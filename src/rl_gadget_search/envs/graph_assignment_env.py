"""Gymnasium environment for sequential QUBO weight assignment."""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from rl_gadget_search.reward.shaping import energy_gap_reward, proportional_terminal_reward, sparse_reward
from rl_gadget_search.tasks.qubo_task import QuboTask
from rl_gadget_search.verifier.qubo import AssignmentEvaluation, evaluate_assignment


class GraphAssignmentEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        task: QuboTask,
        *,
        weight_values: tuple[int, ...] = (-4, -3, -2, -1, 0, 1, 2, 3, 4),
        task_id: int = 0,
        reward_mode: str = "proportional_terminal",
    ) -> None:
        super().__init__()
        self.task = task
        self.weight_values = tuple(weight_values)
        self.task_id = task_id
        self.reward_mode = reward_mode
        self.num_parameters = len(task.parameter_names)
        low_weight = min(self.weight_values)
        high_weight = max(self.weight_values)
        max_task_id = max(self.task_id, 0)

        self.action_space = spaces.Discrete(len(self.weight_values))
        self.observation_space = spaces.Dict(
            {
                "params": spaces.Box(low=low_weight, high=high_weight, shape=(self.num_parameters,), dtype=np.int64),
                "assigned_mask": spaces.Box(low=0, high=1, shape=(self.num_parameters,), dtype=np.int64),
                "step_index": spaces.Discrete(self.num_parameters + 1),
                "task_id": spaces.Discrete(max_task_id + 1 if max_task_id >= 0 else 1),
            }
        )

        self._params = np.zeros(self.num_parameters, dtype=np.int64)
        self._assigned_mask = np.zeros(self.num_parameters, dtype=np.int64)
        self._step_index = 0
        self._terminated = False

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._params = np.zeros(self.num_parameters, dtype=np.int64)
        self._assigned_mask = np.zeros(self.num_parameters, dtype=np.int64)
        self._step_index = 0
        self._terminated = False
        return self._get_obs(), {}

    def step(self, action: int):
        if self._terminated:
            raise RuntimeError("Cannot call step() after the episode has terminated")

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action index: {action}")

        self._params[self._step_index] = self.action_to_weight(action)
        self._assigned_mask[self._step_index] = 1
        self._step_index += 1

        if self._step_index < self.num_parameters:
            return self._get_obs(), 0.0, False, False, {}

        verification = self._evaluate_current_assignment()
        reward = self._compute_reward(verification)
        self._terminated = True
        return self._get_obs(), reward, True, False, {"verification": verification}

    def action_to_weight(self, action: int) -> int:
        return self.weight_values[action]

    def weight_to_action(self, weight: int) -> int:
        if weight not in self.weight_values:
            raise ValueError(f"Weight {weight} is not available in weight_values={self.weight_values}")
        return self.weight_values.index(weight)

    def _evaluate_current_assignment(self) -> AssignmentEvaluation:
        h = tuple(int(value) for value in self._params[: self.task.num_nodes])
        J = tuple(int(value) for value in self._params[self.task.num_nodes :])
        return evaluate_assignment(self.task, h, J)

    def _compute_reward(self, verification: AssignmentEvaluation) -> float:
        if self.reward_mode == "sparse":
            return sparse_reward(verification.is_valid)
        if self.reward_mode == "energy_gap":
            return energy_gap_reward(verification)
        if self.reward_mode == "proportional_terminal":
            return proportional_terminal_reward(verification)
        raise ValueError(f"Unsupported reward_mode={self.reward_mode!r}")

    def _get_obs(self) -> dict[str, np.ndarray | int]:
        return {
            "params": self._params.copy(),
            "assigned_mask": self._assigned_mask.copy(),
            "step_index": self._step_index,
            "task_id": self.task_id,
        }
