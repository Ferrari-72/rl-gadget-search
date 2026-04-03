from rl_gadget_search.tasks.qubo_task import make_and_task


def test_and_task_uses_expected_pin_and_parameter_order():
    task = make_and_task()
    assert task.pins == (1, 2, 3)
    assert task.edge_list == ((1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))
    assert task.parameter_names == (
        "h1",
        "h2",
        "h3",
        "h4",
        "J12",
        "J13",
        "J14",
        "J23",
        "J24",
        "J34",
    )


def test_and_task_contains_known_reference_solution():
    task = make_and_task()
    assert task.reference_h == (1, 1, -3, 1)
    assert task.reference_J == (-2, 2, -3, 2, -3, 2)


def test_and_task_truth_table_matches_expected_rows():
    task = make_and_task()
    assert task.truth_table == (
        (0, 0, 0),
        (0, 1, 0),
        (1, 0, 0),
        (1, 1, 1),
    )
