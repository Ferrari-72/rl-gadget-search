import pytest

from rl_gadget_search.tasks.qubo_task import make_and_task
from rl_gadget_search.verifier.qubo import (
    enumerate_states,
    evaluate_assignment,
    extract_pin_pattern,
    state_energy,
)


def test_extract_pin_pattern_matches_julia_lsb_pin_order():
    task = make_and_task()
    assert extract_pin_pattern(0b0000, task.pins) == 0b000
    assert extract_pin_pattern(0b0110, task.pins) == 0b110
    assert extract_pin_pattern(0b1101, task.pins) == 0b101


def test_enumerate_states_covers_full_four_node_space():
    states = enumerate_states(4)
    assert len(states) == 16
    assert states[0] == 0
    assert states[-1] == 15


def test_state_energy_matches_hand_calculation():
    task = make_and_task()
    energy = state_energy(0b0011, task.reference_h, task.reference_J, task.edge_list)
    assert energy == 0


def test_reference_solution_satisfies_and_constraint():
    task = make_and_task()
    result = evaluate_assignment(task, task.reference_h, task.reference_J)
    assert result.is_valid is True
    assert result.target_states == (8, 2, 1, 7)
    assert len(result.wrong_states) == 12
    assert result.target_energy == 1
    assert result.best_wrong_energy == 0
    assert result.target_energy_span == 0
    assert result.separation_margin >= 1


def test_evaluate_assignment_rejects_wrong_weight_lengths():
    task = make_and_task()
    with pytest.raises(ValueError):
        evaluate_assignment(task, (1, 2), task.reference_J)
