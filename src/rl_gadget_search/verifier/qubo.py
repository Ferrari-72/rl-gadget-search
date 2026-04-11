"""QUBO verifier for truth-table functional equivalence checks."""

from dataclasses import dataclass
from typing import Sequence

from rl_gadget_search.tasks.qubo_task import QuboTask


DEFAULT_EPSILON = 1.0


@dataclass(frozen=True)
class AssignmentEvaluation:
    target_states: tuple[int, ...]
    wrong_states: tuple[int, ...]
    state_energies: tuple[int, ...]
    target_energy: int
    best_wrong_energy: int
    target_energy_span: int
    separation_margin: int
    is_valid: bool


def enumerate_states(num_nodes: int) -> list[int]:
    return list(range(1 << num_nodes))


def extract_pin_pattern(state: int, pins: Sequence[int]) -> int:
    extracted = 0
    for bit_pos, pin in enumerate(pins):
        extracted |= ((state >> (pin - 1)) & 0x1) << bit_pos
    return extracted


def state_energy(
    state: int,
    h: Sequence[int],
    J: Sequence[int],
    edge_list: Sequence[tuple[int, int]],
) -> int:
    vertex_energy = sum(((state >> (v - 1)) & 0x1) * h[v - 1] for v in range(1, len(h) + 1))
    edge_energy = sum(
        ((state >> (u - 1)) & 0x1) * ((state >> (v - 1)) & 0x1) * J[idx]
        for idx, (u, v) in enumerate(edge_list)
    )
    return vertex_energy + edge_energy


def _row_to_mask(row: Sequence[int]) -> int:
    target_mask = 0
    for bit_pos, value in enumerate(row):
        if value:
            target_mask |= 1 << bit_pos
    return target_mask


def evaluate_assignment(
    task: QuboTask,
    h: Sequence[int],
    J: Sequence[int],
    *,
    epsilon: float = DEFAULT_EPSILON,
) -> AssignmentEvaluation:
    if len(h) != task.num_nodes:
        raise ValueError(f"Expected {task.num_nodes} vertex weights, got {len(h)}")
    if len(J) != len(task.edge_list):
        raise ValueError(f"Expected {len(task.edge_list)} edge weights, got {len(J)}")

    states = enumerate_states(task.num_nodes)
    energies = tuple(state_energy(state, h, J, task.edge_list) for state in states)

    target_states: list[int] = []
    for row in task.truth_table:
        row_mask = _row_to_mask(row)
        matching_states = [state for state in states if extract_pin_pattern(state, task.pins) == row_mask]
        if not matching_states:
            raise ValueError(f"No full states matched truth-table row {row}")
        best_state = max(matching_states, key=lambda state: (energies[state], -state))
        target_states.append(best_state)

    target_state_tuple = tuple(target_states)
    wrong_state_tuple = tuple(state for state in states if state not in set(target_state_tuple))

    target_energy_values = tuple(energies[state] for state in target_state_tuple)
    target_energy = target_energy_values[0]
    target_energy_span = max(target_energy_values) - min(target_energy_values)
    best_wrong_energy = max(energies[state] for state in wrong_state_tuple)
    separation_margin = target_energy - best_wrong_energy
    is_valid = target_energy_span == 0 and separation_margin >= epsilon

    return AssignmentEvaluation(
        target_states=target_state_tuple,
        wrong_states=wrong_state_tuple,
        state_energies=energies,
        target_energy=target_energy,
        best_wrong_energy=best_wrong_energy,
        target_energy_span=target_energy_span,
        separation_margin=separation_margin,
        is_valid=is_valid,
    )
