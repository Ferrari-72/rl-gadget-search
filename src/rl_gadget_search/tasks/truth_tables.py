"""Fixed truth-table definitions used by the prototype."""

AND_TRUTH_TABLE = (
    (0, 0, 0),
    (0, 1, 0),
    (1, 0, 0),
    (1, 1, 1),
)

OR_TRUTH_TABLE = (
    (0, 0, 0),
    (0, 1, 1),
    (1, 0, 1),
    (1, 1, 1),
)

XOR_TRUTH_TABLE = (
    (0, 0, 0),
    (0, 1, 1),
    (1, 0, 1),
    (1, 1, 0),
)

NAND_TRUTH_TABLE = (
    (0, 0, 1),
    (0, 1, 1),
    (1, 0, 1),
    (1, 1, 0),
)
