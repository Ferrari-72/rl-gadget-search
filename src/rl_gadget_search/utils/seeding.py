"""Seeding helpers for reproducible experiments."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_global_seed(seed: int) -> int:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return seed
