"""Validate the known Julia reference solution in Python."""

from rl_gadget_search.tasks.qubo_task import make_and_task
from rl_gadget_search.verifier.qubo import evaluate_assignment


def main() -> int:
    task = make_and_task()
    result = evaluate_assignment(task, task.reference_h, task.reference_J)
    print(result)
    return 0 if result.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
