"""Task definitions for RL Gadget Search."""

from .qubo_task import (
    QuboTask,
    make_and_task,
    make_nand_task,
    make_or_task,
    make_task_by_name,
    make_xor_task,
)

__all__ = [
    "QuboTask",
    "make_and_task",
    "make_or_task",
    "make_xor_task",
    "make_nand_task",
    "make_task_by_name",
]
