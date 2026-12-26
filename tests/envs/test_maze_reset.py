"""Reset contract tests for the Maze environment."""

import asyncio

import numpy as np
import pytest
from envs.maze_env.server.app import app
from envs.maze_env.server.maze_env_environment import MazeEnvironment
from fastapi.testclient import TestClient


def test_reset_preserves_requested_episode_id() -> None:
    env = MazeEnvironment()

    env.reset(episode_id="requested-episode")

    assert env.state.episode_id == "requested-episode"


def test_reset_async_preserves_requested_episode_id() -> None:
    env = MazeEnvironment()

    asyncio.run(env.reset_async(episode_id="requested-async-episode"))

    assert env.state.episode_id == "requested-async-episode"


def test_reset_preserves_empty_episode_id() -> None:
    env = MazeEnvironment()

    env.reset(episode_id="")

    assert env.state.episode_id == ""


def test_reset_accepts_start_cell_as_list() -> None:
    env = MazeEnvironment()

    obs = env.reset(start_cell=[1, 0])

    assert obs.current_position == [1, 0]


def test_http_reset_with_start_cell() -> None:
    client = TestClient(app)

    response = client.post("/reset", json={"start_cell": [1, 0]})

    assert response.status_code == 200
    assert response.json()["observation"]["current_position"] == [1, 0]


def test_seeded_reset_leaves_numpy_random_state_untouched() -> None:
    env = MazeEnvironment()
    original = np.random.get_state()
    try:
        np.random.seed(123)
        before = np.random.get_state()
        env.reset(seed=7)
        np.testing.assert_equal(np.random.get_state(), before)
    finally:
        np.random.set_state(original)


def test_reset_accepts_large_seed_on_fixed_maze() -> None:
    env = MazeEnvironment()
    expected = env.reset(start_cell=[1, 0])
    assert env.reset(seed=2**40, start_cell=[1, 0]) == expected


@pytest.mark.parametrize("seed", [-1, "invalid", 0.5])
def test_invalid_seed_preserves_current_episode(seed) -> None:
    env = MazeEnvironment()
    env.reset(start_cell=[1, 0], episode_id="active")
    before = env.state.model_dump()
    with pytest.raises((TypeError, ValueError)):
        env.reset(seed=seed)
    assert env.state.model_dump() == before
