from types import SimpleNamespace

from rl_gadget_search.reward.shaping import (
    energy_gap_reward,
    proportional_terminal_reward,
    sparse_reward,
)


def test_sparse_reward_returns_one_for_valid_assignment():
    assert sparse_reward(True) == 1.0
    assert sparse_reward(False) == 0.0


def test_proportional_reward_uses_margin_and_target_span():
    verification = SimpleNamespace(is_valid=False, separation_margin=0.5, target_energy_span=2)
    assert proportional_terminal_reward(verification) == -1.5


def test_energy_gap_reward_prefers_larger_margins():
    low = SimpleNamespace(separation_margin=0.0, target_energy_span=0)
    high = SimpleNamespace(separation_margin=2.0, target_energy_span=0)
    assert energy_gap_reward(high) > energy_gap_reward(low)
