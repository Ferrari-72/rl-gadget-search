"""Fixed QUBO task definitions."""

from dataclasses import dataclass

from .truth_tables import AND_TRUTH_TABLE, NAND_TRUTH_TABLE, OR_TRUTH_TABLE, XOR_TRUTH_TABLE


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
    triangular_lattice_edge_mask: tuple[int, ...]


_EDGE_LIST = ((1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))
_PARAMETER_NAMES = ("h1", "h2", "h3", "h4", "J12", "J13", "J14", "J23", "J24", "J34")
# Parallelogram embedding on a triangular lattice: all edges except (1,4).
_TRIANGULAR_EDGE_MASK = (1, 1, 0, 1, 1, 1)


def _make_task(
    *,
    name: str,
    truth_table: tuple[tuple[int, ...], ...],
    reference_h: tuple[int, ...],
    reference_J: tuple[int, ...],
) -> QuboTask:
    return QuboTask(
        name=name,
        num_nodes=4,
        pins=(1, 2, 3),
        edge_list=_EDGE_LIST,
        parameter_names=_PARAMETER_NAMES,
        truth_table=truth_table,
        reference_h=reference_h,
        reference_J=reference_J,
        triangular_lattice_edge_mask=_TRIANGULAR_EDGE_MASK,
    )


def make_and_task() -> QuboTask:
    return _make_task(
        name="and",
        truth_table=AND_TRUTH_TABLE,
        reference_h=(1, 1, -3, 1),
        reference_J=(-2, 2, -3, 2, -3, 2),
    )


def make_or_task() -> QuboTask:
    return _make_task(
        name="or",
        truth_table=OR_TRUTH_TABLE,
        reference_h=(1, 1, -1, 0),
        reference_J=(-1, -1, 0, 1, 0, 0),
    )


def make_xor_task() -> QuboTask:
    return _make_task(
        name="xor",
        truth_table=XOR_TRUTH_TABLE,
        reference_h=(1, 1, 1, 0),
        reference_J=(-2, -2, 0, 4, 0, 0),
    )


def make_nand_task() -> QuboTask:
    return _make_task(
        name="nand",
        truth_table=NAND_TRUTH_TABLE,
        reference_h=(1, 1, 3, 1),
        reference_J=(-2, 2, -3, 2, -3, 2),
    )


def make_task_by_name(name: str) -> QuboTask:
    normalized = name.strip().lower()
    if normalized == "and":
        return make_and_task()
    if normalized == "or":
        return make_or_task()
    if normalized == "xor":
        return make_xor_task()
    if normalized == "nand":
        return make_nand_task()
    raise ValueError(f"Unsupported task name: {name!r}")
