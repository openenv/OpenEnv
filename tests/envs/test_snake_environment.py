# SPDX-License-Identifier: BSD-3-Clause

"""The Snake board and moves in the web playground."""

import asyncio

import numpy as np
import pytest

pytest.importorskip("marlenv")

from marlenv.core.snake import Cell, Snake
from snake_env.models import SnakeAction
from snake_env.server.snake_environment import SnakeEnvironment


def test_snake_web_playground():
    env = SnakeEnvironment(height=10, width=10)
    obs = env.reset().model_dump()
    assert env.web_actions(obs) == [
        ("0 · straight", {"action": 0}),
        ("1 · turn left", {"action": 1}),
        ("2 · turn right", {"action": 2}),
    ]
    obs = env.step(SnakeAction(action=0)).model_dump()
    board = env.render_web(obs)
    assert 'aria-label="Snake board"' in board
    assert board.count("<span") == 100
    assert "radius:4px" in env.render_web({"grid": [[13]]})  # a second snake's head
    assert "#" not in board  # theme colours only, so it reads in dark mode
    assert env.render_web({}) is None


def test_step_after_time_limit_keeps_the_final_score_and_board():
    env = SnakeEnvironment(height=10, width=10, max_episode_steps=1)
    env.reset(seed=11)
    straight = SnakeAction(action=0)
    final = env.step(straight)
    assert final.done and final.reward >= 0  # Timed out before hitting the wall

    repeated = env.step(straight)

    assert repeated.episode_score == final.episode_score
    assert repeated == final
    assert env.state.step_count == 1


def test_step_after_collision_returns_independent_copies_until_reset():
    env = SnakeEnvironment(height=10, width=10)
    env.reset(seed=11)
    straight = SnakeAction(action=0)
    for _ in range(10):
        final = env.step(straight)
        if final.done:
            break
    assert final.done and final.reward == -1.0

    expected = final.model_dump()
    final.grid.clear()
    repeated = env.step(straight)
    assert repeated.model_dump() == expected
    repeated.metadata.clear()
    assert env.step(straight).model_dump() == expected
    assert env.state.step_count == final.episode_steps

    env.reset(seed=11)
    assert not env.step(straight).done
    assert env.state.step_count == 1


def _play(env, seed=None, steps=40):
    """Reset (seeded if given), play a fixed action cycle, return what was seen."""
    obs = env.reset() if seed is None else env.reset(seed=seed)
    seen = [obs.grid]
    for i in range(steps):
        obs = env.step(SnakeAction(action=i % 3))
        seen.append((obs.grid, obs.reward))
        if obs.done:
            break
    return seen


class TestResetSeed:
    """reset(seed=...) makes the snake and fruit placement reproducible."""

    def test_same_seed_same_observations_across_instances(self):
        first = _play(SnakeEnvironment(height=10, width=10), seed=11)
        second = _play(SnakeEnvironment(height=10, width=10), seed=11)
        assert first == second

    def test_reseeding_restarts_the_sequence(self):
        env = SnakeEnvironment(height=10, width=10)
        first = _play(env, seed=11)
        _play(env)  # an unseeded game in between
        assert _play(env, seed=11) == first

    def test_different_seeds_give_different_games(self):
        env = SnakeEnvironment(height=10, width=10)
        assert len({str(_play(env, seed=seed)) for seed in range(10)}) > 1

    def test_seed_does_not_touch_the_global_numpy_rng(self):
        env = SnakeEnvironment(height=10, width=10)
        np.random.seed(5)
        expected = np.random.rand()
        np.random.seed(5)
        env.reset(seed=11)
        env.step(SnakeAction(action=0))
        assert np.random.rand() == expected

    def test_sessions_do_not_share_a_seed(self):
        first = SnakeEnvironment(height=10, width=10)
        second = SnakeEnvironment(height=10, width=10)
        expected = _play(first, seed=11)
        second.reset(seed=12)  # must not disturb the first session
        assert _play(first, seed=11) == expected

    def test_unseeded_reset_still_varies(self):
        env = SnakeEnvironment(height=10, width=10)
        assert len({str(env.reset().grid) for _ in range(20)}) > 1

    def test_episode_id_is_kept_or_generated(self):
        env = SnakeEnvironment(height=10, width=10)
        env.reset(episode_id="game-1")
        assert env.state.episode_id == "game-1"
        env.reset(seed=3, episode_id="game-2")
        assert env.state.episode_id == "game-2"
        env.reset()
        first = env.state.episode_id
        env.reset()
        assert first and env.state.episode_id != first
        assert env.state.step_count == 0

    def test_reset_async_forwards_seed_and_episode_id(self):
        env = SnakeEnvironment(height=10, width=10)
        expected = env.reset(seed=3).grid
        obs = asyncio.run(env.reset_async(seed=3, episode_id="async-1"))
        assert env.state.episode_id == "async-1"
        assert obs.grid == expected


class TestEpisodeStatus:
    """The fruit count and `alive` describe the snake at every step."""

    @staticmethod
    def _fruit_ahead(env):
        """Reset, then move the fruit to the cell in front of the snake's head."""
        env.reset(seed=11)
        game = env.base_env
        # A straight snake in the middle of the board, heading right
        game.grid[1:-1, 1:-1] = Cell.EMPTY.value
        game.snakes = [Snake(0, [(5, 5), (5, 4), (5, 3)])]
        game.grid[5, 3:7] = [
            Cell.TAIL.value,
            Cell.BODY.value,
            Cell.HEAD.value,
            Cell.FRUIT.value,
        ]

    def test_fruits_are_counted_while_the_episode_runs(self):
        env = SnakeEnvironment(height=12, width=12)
        self._fruit_ahead(env)
        obs = env.step(SnakeAction(action=0))
        assert not obs.done
        assert obs.reward >= 1.0
        assert obs.episode_fruits == 1
        obs = env.step(SnakeAction(action=1))
        assert obs.episode_fruits == 1 + (obs.reward >= 1.0)
        assert env.reset().episode_fruits == 0

    def test_fruits_are_kept_on_the_last_step(self):
        env = SnakeEnvironment(height=12, width=12, max_episode_steps=2)
        self._fruit_ahead(env)
        env.step(SnakeAction(action=0))
        obs = env.step(SnakeAction(action=1))
        assert obs.done
        assert obs.episode_fruits >= 1

    def test_snake_is_alive_when_the_step_limit_ends_the_episode(self):
        env = SnakeEnvironment(height=12, width=12, max_episode_steps=1)
        self._fruit_ahead(env)
        obs = env.step(SnakeAction(action=0))
        assert obs.done
        assert obs.alive

    def test_snake_is_not_alive_after_hitting_a_wall(self):
        env = SnakeEnvironment(height=12, width=12)
        self._fruit_ahead(env)
        for _ in range(12):
            obs = env.step(SnakeAction(action=0))
            if obs.done:
                break
        assert obs.done
        assert not obs.alive
        assert obs.episode_fruits >= 1
