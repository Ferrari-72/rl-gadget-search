import pytest

from rl_gadget_search.envs.graph_assignment_env import GraphAssignmentEnv
from rl_gadget_search.tasks.qubo_task import make_and_task


def test_env_reaches_done_after_ten_assignments():
    env = GraphAssignmentEnv(make_and_task())
    obs, info = env.reset()
    assert obs["step_index"] == 0
    assert len(obs["params"]) == 10
    assert len(obs["assigned_mask"]) == 10
    assert obs["task_id"] == 0
    done = False
    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(0)
        done = terminated or truncated
    assert done is True


def test_env_accepts_reference_solution_actions():
    env = GraphAssignmentEnv(make_and_task())
    obs, info = env.reset()
    for value in (1, 1, -3, 1, -2, 2, -3, 2, -3, 2):
        action = env.weight_to_action(value)
        obs, reward, terminated, truncated, info = env.step(action)
    assert terminated is True
    assert reward > 0
    assert info["verification"].is_valid is True


def test_env_uses_zero_reward_before_terminal_step():
    env = GraphAssignmentEnv(make_and_task())
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(env.weight_to_action(0))
    assert reward == 0.0
    assert terminated is False


def test_env_rejects_stepping_after_termination():
    env = GraphAssignmentEnv(make_and_task())
    obs, info = env.reset()
    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(env.weight_to_action(0))
    with pytest.raises(RuntimeError):
        env.step(env.weight_to_action(0))


def test_env_observation_space_tracks_custom_weight_values_and_task_id():
    env = GraphAssignmentEnv(make_and_task(), weight_values=(-7, 0, 7), task_id=23)
    obs, info = env.reset()
    assert env.observation_space.contains(obs)


def test_env_uses_named_reward_mode():
    env = GraphAssignmentEnv(make_and_task(), reward_mode="sparse")
    obs, info = env.reset()
    for value in (1, 1, -3, 1, -2, 2, -3, 2, -3, 2):
        obs, reward, terminated, truncated, info = env.step(env.weight_to_action(value))
    assert terminated is True
    assert reward == 1.0
