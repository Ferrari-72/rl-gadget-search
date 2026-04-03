"""Fixed QUBO task definitions."""

from dataclasses import dataclass

from .truth_tables import AND_TRUTH_TABLE


@dataclass(frozen=True)
class QuboTask:
    name: str
    num_nodes: int
    pins: tuple[int, ...]
    edge_list: tuple[tuple[int, int], ...]
    parameter_names: tuple[str, ...]
    truth_table: tuple[tuple[int, ...], ...]
    reference_h: tuple[int, ...]
    reference_J: tuple[int, ...]


def make_and_task() -> QuboTask:
    return QuboTask(
        name="and",
        num_nodes=4,
        pins=(1, 2, 3),
        edge_list=((1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)),
        parameter_names=("h1", "h2", "h3", "h4", "J12", "J13", "J14", "J23", "J24", "J34"),
        truth_table=AND_TRUTH_TABLE,
        reference_h=(1, 1, -3, 1),
        reference_J=(-2, 2, -3, 2, -3, 2),
    )
