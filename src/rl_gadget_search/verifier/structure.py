"""Structure-level evaluation helpers for graph-construction policies."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence

import numpy as np

from rl_gadget_search.tasks.qubo_task import QuboTask
from rl_gadget_search.verifier.qubo import AssignmentEvaluation, evaluate_assignment


@dataclass(frozen=True)
class StructureEvaluation:
    """Best assignment result found for a graph structure."""

    is_valid: bool
    best_assignment: AssignmentEvaluation
    best_h: tuple[int, ...]
    best_J: tuple[int, ...]
    checked_trials: int


def evaluate_structure_by_weight_search(
    task: QuboTask,
    *,
    node_mask: Sequence[int],
    edge_mask: Sequence[int],
    vertex_weight_values: Sequence[int] = (-1, 0, 1),
    edge_weight_values: Sequence[int] = (-1, 0, 1),
    max_weight_trials: int = 512,
    include_reference_trial: bool = True,
) -> StructureEvaluation:
    """Search weight assignments for a fixed structure and return the best one.

    The policy controls only structure (node/edge selection). This helper supplies
    an oracle-style validation signal by checking whether *some* weight assignment
    can satisfy the task semantics (`is_valid`) for that structure.
    """

    if len(node_mask) != task.num_nodes:
        raise ValueError(f"Expected node_mask of length {task.num_nodes}, got {len(node_mask)}")
    if len(edge_mask) != len(task.edge_list):
        raise ValueError(f"Expected edge_mask of length {len(task.edge_list)}, got {len(edge_mask)}")
    if max_weight_trials <= 0:
        raise ValueError(f"max_weight_trials must be positive, got {max_weight_trials}")

    normalized_nodes = tuple(1 if int(v) else 0 for v in node_mask)
    normalized_edges = tuple(1 if int(v) else 0 for v in edge_mask)

    # Pins must always be active for the truth table to be meaningful.
    for pin in task.pins:
        if normalized_nodes[pin - 1] == 0:
            dummy = evaluate_assignment(task, tuple(0 for _ in range(task.num_nodes)), tuple(0 for _ in task.edge_list))
            return StructureEvaluation(
                is_valid=False,
                best_assignment=dummy,
                best_h=tuple(0 for _ in range(task.num_nodes)),
                best_J=tuple(0 for _ in task.edge_list),
                checked_trials=0,
            )

    h_slots: list[int] = [idx for idx, active in enumerate(normalized_nodes) if active]
    j_slots: list[int] = []
    for idx, (u, v) in enumerate(task.edge_list):
        if normalized_edges[idx] and normalized_nodes[u - 1] and normalized_nodes[v - 1]:
            j_slots.append(idx)

    total_dims = len(h_slots) + len(j_slots)
    if not vertex_weight_values or not edge_weight_values:
        raise ValueError("At least one weight candidate value is required")

    # Enumerate exactly when the search space is small; otherwise sample deterministically.
    exhaustive_space = (len(vertex_weight_values) ** len(h_slots)) * (len(edge_weight_values) ** len(j_slots))
    trials_to_run = min(max_weight_trials, max(exhaustive_space, 1))

    assignments: list[tuple[int, ...]] = []
    if include_reference_trial:
        ref_h = tuple(
            int(task.reference_h[idx]) if idx in h_slots else 0
            for idx in range(task.num_nodes)
        )
        ref_j = tuple(
            int(task.reference_J[idx]) if idx in j_slots else 0
            for idx in range(len(task.edge_list))
        )
        packed_ref = tuple(ref_h[idx] for idx in h_slots) + tuple(ref_j[idx] for idx in j_slots)
        assignments.append(packed_ref)

    if exhaustive_space <= max_weight_trials:
        h_products = list(product(tuple(int(v) for v in vertex_weight_values), repeat=len(h_slots)))
        j_products = list(product(tuple(int(v) for v in edge_weight_values), repeat=len(j_slots)))
        assignments.extend(tuple(h_vals) + tuple(j_vals) for h_vals in h_products for j_vals in j_products)
    else:
        seed = 0
        for value in normalized_nodes + normalized_edges:
            seed = (seed * 131 + value) % (2**32 - 1)
        rng = np.random.default_rng(seed)
        for _ in range(trials_to_run):
            h_vals = tuple(int(rng.choice(vertex_weight_values)) for _ in h_slots)
            j_vals = tuple(int(rng.choice(edge_weight_values)) for _ in j_slots)
            assignments.append(h_vals + j_vals)

    best_assignment: AssignmentEvaluation | None = None
    best_h: tuple[int, ...] | None = None
    best_J: tuple[int, ...] | None = None
    checked = 0

    for packed in assignments:
        checked += 1
        h = [0] * task.num_nodes
        J = [0] * len(task.edge_list)

        cursor = 0
        for slot in h_slots:
            h[slot] = int(packed[cursor])
            cursor += 1
        for slot in j_slots:
            J[slot] = int(packed[cursor])
            cursor += 1

        result = evaluate_assignment(task, tuple(h), tuple(J))

        if best_assignment is None:
            best_assignment = result
            best_h = tuple(h)
            best_J = tuple(J)
        else:
            best_score = best_assignment.separation_margin - best_assignment.target_energy_span
            candidate_score = result.separation_margin - result.target_energy_span
            if (int(result.is_valid), candidate_score) > (int(best_assignment.is_valid), best_score):
                best_assignment = result
                best_h = tuple(h)
                best_J = tuple(J)

        if result.is_valid:
            return StructureEvaluation(
                is_valid=True,
                best_assignment=result,
                best_h=tuple(h),
                best_J=tuple(J),
                checked_trials=checked,
            )

    assert best_assignment is not None
    assert best_h is not None
    assert best_J is not None
    return StructureEvaluation(
        is_valid=False,
        best_assignment=best_assignment,
        best_h=best_h,
        best_J=best_J,
        checked_trials=checked,
    )
