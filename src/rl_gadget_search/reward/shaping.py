"""Terminal reward shaping functions."""

from __future__ import annotations


def sparse_reward(is_valid: bool) -> float:
    return 1.0 if is_valid else 0.0


def proportional_terminal_reward(verification) -> float:
    return float(verification.separation_margin - verification.target_energy_span)


def energy_gap_reward(verification) -> float:
    return float(verification.separation_margin)
