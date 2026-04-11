"""Gymnasium environment for structure-only graph construction."""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_gadget_search.tasks.qubo_task import QuboTask
from rl_gadget_search.verifier.structure import StructureEvaluation, evaluate_structure_by_weight_search


class GraphConstructionEnv(gym.Env):
    """Build graph structure with add-node/add-edge actions, then validate."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        task: QuboTask,
        *,
        task_id: int = 0,
        max_steps: int = 12,
        max_weight_trials: int = 512,
        min_stop_steps: int = 4,
        vertex_weight_values: tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3),
        edge_weight_values: tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3),
        valid_reward: float = 10.0,
        invalid_reward: float = -2.0,
        invalid_action_penalty: float = -0.2,
        disconnected_penalty: float = 0.5,
        isolated_penalty: float = 0.25,
        active_node_penalty: float = 0.01,
        structural_progress_coef: float = 0.2,
        novelty_reward_coef: float = 0.5,
        enforce_lattice_edges: bool = False,
        expert_templates: list[tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
    ) -> None:
        super().__init__()
        self.task = task
        self.task_id = task_id
        self.max_steps = max_steps
        self.max_weight_trials = max_weight_trials
        self.min_stop_steps = min_stop_steps
        self.vertex_weight_values = tuple(vertex_weight_values)
        self.edge_weight_values = tuple(edge_weight_values)
        self.valid_reward = valid_reward
        self.invalid_reward = invalid_reward
        self.invalid_action_penalty = invalid_action_penalty
        self.disconnected_penalty = disconnected_penalty
        self.isolated_penalty = isolated_penalty
        self.active_node_penalty = active_node_penalty
        self.structural_progress_coef = structural_progress_coef
        self.novelty_reward_coef = novelty_reward_coef
        self.enforce_lattice_edges = enforce_lattice_edges

        self.num_nodes = task.num_nodes
        self.num_edges = len(task.edge_list)
        self.num_slots = self.num_nodes + self.num_edges
        self.action_space = spaces.Discrete(1 + self.num_nodes + self.num_edges)
        max_task_id = max(self.task_id, 0)
        self.observation_space = spaces.Dict(
            {
                "params": spaces.Box(low=0, high=1, shape=(self.num_slots,), dtype=np.int64),
                "assigned_mask": spaces.Box(low=0, high=1, shape=(self.num_slots,), dtype=np.int64),
                "step_index": spaces.Discrete(self.max_steps + 1),
                "task_id": spaces.Discrete(max_task_id + 1 if max_task_id >= 0 else 1),
            }
        )

        self._node_mask = np.zeros(self.num_nodes, dtype=np.int64)
        self._edge_mask = np.zeros(self.num_edges, dtype=np.int64)
        self._assigned_mask = np.zeros(self.num_slots, dtype=np.int64)
        self._step_index = 0
        self._terminated = False
        self._cache: dict[tuple[tuple[int, ...], tuple[int, ...]], StructureEvaluation] = {}
        self._expert_templates: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self._expert_template_use_count: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        self._structure_visit_count: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        self._max_expert_templates = 256
        if expert_templates:
            for node_mask, edge_mask in expert_templates:
                self.add_expert_structure(node_mask, edge_mask)
        self.add_expert_structure(
            tuple(1 if int(weight) != 0 else 0 for weight in self.task.reference_h),
            tuple(1 if int(weight) != 0 else 0 for weight in self.task.reference_J),
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._node_mask = np.zeros(self.num_nodes, dtype=np.int64)
        self._edge_mask = np.zeros(self.num_edges, dtype=np.int64)
        # Pins are required by definition and are active from the start.
        for pin in self.task.pins:
            self._node_mask[pin - 1] = 1
        self._assigned_mask = np.zeros(self.num_slots, dtype=np.int64)
        self._step_index = 0
        self._terminated = False
        return self._get_obs(), {}

    def step(self, action: int):
        if self._terminated:
            raise RuntimeError("Cannot call step() after the episode has terminated")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action index: {action}")

        self._step_index += 1

        if action == 0:
            if self._step_index < self.min_stop_steps:
                return self._get_obs(), self.invalid_action_penalty, False, False, {"invalid_action": True}
            reward, info = self._finalize()
            self._terminated = True
            return self._get_obs(), reward, True, False, info

        penalty_before = self._structure_penalty()
        changed = self._apply_action(action)
        if not changed:
            if self._step_index >= self.max_steps:
                reward, info = self._finalize(extra_penalty=self.invalid_action_penalty)
                self._terminated = True
                return self._get_obs(), reward, True, False, info
            return self._get_obs(), self.invalid_action_penalty, False, False, {"invalid_action": True}

        penalty_after = self._structure_penalty()
        progress_reward = self.structural_progress_coef * (penalty_before - penalty_after)

        if self._step_index >= self.max_steps:
            reward, info = self._finalize()
            self._terminated = True
            return self._get_obs(), reward, True, False, info

        return self._get_obs(), float(progress_reward), False, False, {}

    def _apply_action(self, action: int) -> bool:
        # [1..num_nodes] => add_node, remaining => add_edge
        if 1 <= action <= self.num_nodes:
            node_idx = action - 1
            if self._node_mask[node_idx] == 1:
                return False
            self._node_mask[node_idx] = 1
            self._assigned_mask[node_idx] = 1
            return True

        edge_idx = action - 1 - self.num_nodes
        if edge_idx < 0 or edge_idx >= self.num_edges:
            return False
        if self._edge_mask[edge_idx] == 1:
            return False
        if self.enforce_lattice_edges and self.task.triangular_lattice_edge_mask[edge_idx] == 0:
            return False
        u, v = self.task.edge_list[edge_idx]
        if self._node_mask[u - 1] == 0 or self._node_mask[v - 1] == 0:
            return False
        self._edge_mask[edge_idx] = 1
        self._assigned_mask[self.num_nodes + edge_idx] = 1
        return True

    def get_expert_action(self) -> int:
        """Return a heuristic action from the current expert template pool."""
        template = self._select_expert_template()
        if template is not None:
            action = self._action_towards_template(template)
            if action is not None:
                return action

        # Fallback to reference-derived behavior when no template applies.
        required_nodes = [idx + 1 for idx, weight in enumerate(self.task.reference_h) if int(weight) != 0]
        for node in required_nodes:
            if self._node_mask[node - 1] == 0:
                return node

        required_edges = [idx for idx, weight in enumerate(self.task.reference_J) if int(weight) != 0]
        for edge_idx in required_edges:
            if self._edge_mask[edge_idx] == 1:
                continue
            u, v = self.task.edge_list[edge_idx]
            if self._node_mask[u - 1] and self._node_mask[v - 1]:
                return 1 + self.num_nodes + edge_idx

        if self._step_index >= self.min_stop_steps:
            return 0

        for node in range(1, self.num_nodes + 1):
            if self._node_mask[node - 1] == 0:
                return node
        for edge_idx in range(self.num_edges):
            if self._edge_mask[edge_idx] == 0:
                u, v = self.task.edge_list[edge_idx]
                if self._node_mask[u - 1] and self._node_mask[v - 1]:
                    return 1 + self.num_nodes + edge_idx
        return 0

    def add_expert_structure(self, node_mask: tuple[int, ...], edge_mask: tuple[int, ...]) -> None:
        """Add a successful structure template for future expert guidance."""
        if len(node_mask) != self.num_nodes or len(edge_mask) != self.num_edges:
            return
        normalized_nodes = tuple(1 if int(v) else 0 for v in node_mask)
        normalized_edges = tuple(1 if int(v) else 0 for v in edge_mask)
        for pin in self.task.pins:
            if normalized_nodes[pin - 1] == 0:
                return
        template = (normalized_nodes, normalized_edges)
        if template in self._expert_templates:
            return
        self._expert_templates.append(template)
        self._expert_template_use_count.setdefault(template, 0)
        if len(self._expert_templates) > self._max_expert_templates:
            removed = self._expert_templates.pop(0)
            self._expert_template_use_count.pop(removed, None)

    @property
    def expert_template_count(self) -> int:
        return len(self._expert_templates)

    def _select_expert_template(self) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        if not self._expert_templates:
            return None
        candidates: list[tuple[float, tuple[tuple[int, ...], tuple[int, ...]]]] = []
        for template in self._expert_templates:
            nodes, edges = template
            missing_nodes = sum(1 for idx, flag in enumerate(nodes) if flag and self._node_mask[idx] == 0)
            missing_edges = sum(1 for idx, flag in enumerate(edges) if flag and self._edge_mask[idx] == 0)
            missing_total = missing_nodes + missing_edges
            use_count = self._expert_template_use_count.get(template, 0)
            # Prefer closer templates while keeping under-used templates alive.
            score = (1.0 / (1.0 + float(missing_total))) * (1.0 / (1.0 + float(use_count)))
            candidates.append((score, template))
        candidates.sort(key=lambda item: item[0], reverse=True)
        top_candidates = candidates[: min(8, len(candidates))]
        weights = np.array([max(score, 1e-6) for score, _ in top_candidates], dtype=np.float64)
        probs = weights / weights.sum()
        selected_idx = int(np.random.choice(len(top_candidates), p=probs))
        selected = top_candidates[selected_idx][1]
        self._expert_template_use_count[selected] = self._expert_template_use_count.get(selected, 0) + 1
        return selected

    def _action_towards_template(self, template: tuple[tuple[int, ...], tuple[int, ...]]) -> int | None:
        nodes, edges = template
        for node_idx, required in enumerate(nodes, start=1):
            if required and self._node_mask[node_idx - 1] == 0:
                return node_idx

        for edge_idx, required in enumerate(edges):
            if not required or self._edge_mask[edge_idx] == 1:
                continue
            u, v = self.task.edge_list[edge_idx]
            if self._node_mask[u - 1] and self._node_mask[v - 1]:
                return 1 + self.num_nodes + edge_idx

        if self._step_index >= self.min_stop_steps:
            return 0
        return None

    def _finalize(self, *, extra_penalty: float = 0.0) -> tuple[float, dict[str, object]]:
        node_tuple = tuple(int(v) for v in self._node_mask)
        edge_tuple = tuple(int(v) for v in self._edge_mask)
        key = (node_tuple, edge_tuple)
        if key in self._cache:
            evaluation = self._cache[key]
        else:
            evaluation = evaluate_structure_by_weight_search(
                self.task,
                node_mask=node_tuple,
                edge_mask=edge_tuple,
                vertex_weight_values=self.vertex_weight_values,
                edge_weight_values=self.edge_weight_values,
                max_weight_trials=self.max_weight_trials,
            )
            self._cache[key] = evaluation

        structural_penalty = self._structure_penalty()
        base = self.valid_reward if evaluation.is_valid else self.invalid_reward
        prior_visit_count = self._structure_visit_count.get(key, 0)
        novelty_bonus = 0.0
        if evaluation.is_valid and self.novelty_reward_coef > 0.0:
            novelty_bonus = self.novelty_reward_coef / (1.0 + float(prior_visit_count))
        if evaluation.is_valid:
            self.add_expert_structure(node_tuple, edge_tuple)
        self._structure_visit_count[key] = prior_visit_count + 1
        reward = base - structural_penalty + novelty_bonus + extra_penalty
        return reward, {
            "verification": evaluation.best_assignment,
            "structure_evaluation": evaluation,
            "node_mask": node_tuple,
            "edge_mask": edge_tuple,
            "structural_penalty": structural_penalty,
            "novelty_bonus": novelty_bonus,
            "structure_visit_count": self._structure_visit_count[key],
        }

    def _structure_penalty(self) -> float:
        active_nodes = [idx + 1 for idx, active in enumerate(self._node_mask) if active]
        if not active_nodes:
            return 0.0

        adjacency: dict[int, list[int]] = {node: [] for node in active_nodes}
        for idx, (u, v) in enumerate(self.task.edge_list):
            if self._edge_mask[idx] and u in adjacency and v in adjacency:
                adjacency[u].append(v)
                adjacency[v].append(u)

        isolated_count = sum(1 for node in active_nodes if len(adjacency[node]) == 0 and node not in self.task.pins)
        components = self._count_components(active_nodes, adjacency)
        disconnected_count = max(components - 1, 0)
        return (
            self.isolated_penalty * float(isolated_count)
            + self.disconnected_penalty * float(disconnected_count)
            + self.active_node_penalty * float(len(active_nodes))
        )

    @staticmethod
    def _count_components(nodes: list[int], adjacency: dict[int, list[int]]) -> int:
        visited: set[int] = set()
        component_count = 0
        for node in nodes:
            if node in visited:
                continue
            component_count += 1
            queue: deque[int] = deque([node])
            visited.add(node)
            while queue:
                current = queue.popleft()
                for nxt in adjacency[current]:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
        return component_count

    def _get_obs(self) -> dict[str, np.ndarray | int]:
        params = np.concatenate((self._node_mask, self._edge_mask), axis=0)
        return {
            "params": params.copy(),
            "assigned_mask": self._assigned_mask.copy(),
            "step_index": self._step_index,
            "task_id": self.task_id,
        }
