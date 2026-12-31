# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Snake Environment Implementation.

A multi-agent snake game environment that wraps marlenv's Snake-v1.
This implementation provides a single-agent interface by wrapping the
multi-agent marlenv environment.
"""

from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import gym
import marlenv.envs  # Register marlenv environments with gym
import numpy as np
from marlenv.core.grid_util import dfs_sweep_empty
from marlenv.core.snake import Snake
from marlenv.envs.snake_env import SnakeEnv as MarlenvSnake

# Support both in-repo and standalone imports
try:
    # Package import path used by installed envs and PYTHONPATH=src:envs.
    from openenv.core.env_server.interfaces import Environment
    from openenv.core.env_server.types import State

    from ..models import SnakeAction, SnakeObservation
except ImportError:
    # Direct execution from envs/snake_env.
    from models import SnakeAction, SnakeObservation
    from openenv.core.env_server.interfaces import Environment
    from openenv.core.env_server.types import State


class SingleAgentWrapper(gym.Wrapper):
    """
    Custom wrapper to convert multi-agent marlenv to single-agent.

    This wrapper properly handles the conversion without triggering
    gym 0.24.1's strict type checking on done flags.
    """

    def __init__(self, env):
        super().__init__(env)
        # Unwrap observation and action spaces for single agent
        if hasattr(env.observation_space, "__getitem__"):
            self.observation_space = env.observation_space[0]
        if hasattr(env.action_space, "__getitem__"):
            self.action_space = env.action_space[0]

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        # Remove first dimension if it's a multi-agent array (num_agents, H, W, C)
        if hasattr(obs, "shape") and len(obs.shape) == 4 and obs.shape[0] == 1:
            return obs[0]  # Return (H, W, C)
        # Return first agent's observation if it's a list
        if isinstance(obs, list):
            return obs[0]
        return obs

    def step(self, action):
        # Wrap action in list for multi-agent env
        obs, rewards, dones, info = self.env.step([action])

        # Unwrap returns for single agent
        # Handle observation: remove first dimension if shape is (1, H, W, C)
        if hasattr(obs, "shape") and len(obs.shape) == 4 and obs.shape[0] == 1:
            obs = obs[0]  # Convert (1, H, W, C) -> (H, W, C)
        elif isinstance(obs, list):
            obs = obs[0]

        reward = rewards[0] if isinstance(rewards, list) else rewards
        done = dones[0] if isinstance(dones, list) else dones

        # Ensure done is a boolean (not numpy bool)
        done = bool(done)

        return obs, reward, done, info


class SeedableSnakeEnv(MarlenvSnake):
    """
    marlenv's SnakeEnv with a per-instance random generator.

    marlenv draws the snake spawn and the fruit positions from the process-wide
    ``np.random``, and its ``seed()`` method only sets an ``np_random`` attribute
    that nothing reads. Seeding ``np.random`` would be shared by all sessions of
    the server, so this subclass draws from its own generator once ``set_rng``
    has been called. Until then it behaves exactly like marlenv's SnakeEnv.
    """

    _rng: Optional[np.random.Generator] = None

    def set_rng(self, seed: int) -> None:
        """Draw from a new generator seeded with ``seed`` from now on."""
        self._rng = np.random.default_rng(seed)

    def _generate_snakes(self):
        if self._rng is None:
            return super()._generate_snakes()
        # Same as marlenv's, with the generator in place of np.random
        candidates = dfs_sweep_empty(self.grid, self.snake_length)
        while True:
            sample_idx = self._rng.permutation(len(candidates))[: self.num_snakes]
            samples = [candidates[si] for si in sample_idx]
            if self._clear_overlap(samples):
                break
        return [Snake(idx, coords) for idx, coords in enumerate(samples)]

    def _generate_fruits(self, num_fruits=1):
        if self._rng is None:
            return super()._generate_fruits(num_fruits)
        xs = ys = None
        if num_fruits:
            xs, ys = np.where(self.grid == 0)
            if len(xs) == 0:
                return None, None
            idxes = self._rng.integers(0, len(xs), size=num_fruits)
            xs, ys = xs[idxes], ys[idxes]
        return xs, ys


def _json_safe(value: Any) -> Any:
    """Convert marlenv metadata into JSON-serializable Python types."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()

    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return tolist()
        except Exception:
            pass

    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:
            pass

    return str(value)


class SnakeEnvironment(Environment):
    """
    A snake game environment that wraps marlenv's Snake-v1.

    This environment provides a single-agent interface to the multi-agent
    snake game. The snake must navigate a grid, eat fruits, and avoid walls
    and its own body.

    Args:
        height: Height of the grid map (default: 20)
        width: Width of the grid map (default: 20)
        snake_length: Initial length of the snake (default: 3)
        vision_range: Vision range for partial observability (default: None for full grid)
        observer: 'snake' for relative actions or 'human' for global directions (default: 'snake')
        max_episode_steps: Maximum steps per episode (default: 1000)
        reward_dict: Custom reward function (default: fruit=1.0, others=0.0)

    Example:
        >>> env = SnakeEnvironment()
        >>> obs = env.reset()
        >>> print(obs.alive)  # True
        >>>
        >>> obs = env.step(SnakeAction(action=1))  # Turn left
        >>> print(obs.episode_score)
        >>> print(obs.reward)
    """

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(
        self,
        height: int = 20,
        width: int = 20,
        snake_length: int = 3,
        vision_range: int = None,
        observer: str = "snake",
        max_episode_steps: int = 1000,
        reward_dict: dict = None,
    ):
        """Initialize the snake environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)

        # Default reward function
        if reward_dict is None:
            reward_dict = {
                "fruit": 1.0,
                "kill": 0.0,
                "lose": -1.0,
                "win": 100.0,
                "time": 0.001,
            }

        # Create the marlenv snake environment for single agent
        # Note: We don't use gym.make directly to avoid gym 0.24.1 wrappers
        self.base_env = SeedableSnakeEnv(
            height=height,
            width=width,
            num_snakes=1,  # Single agent
            snake_length=snake_length,
            vision_range=vision_range,
            frame_stack=1,
            observer=observer,
            reward_dict=reward_dict,
            max_episode_steps=max_episode_steps,
        )

        # Wrap with our custom SingleAgent wrapper
        self.env = SingleAgentWrapper(self.base_env)

        self._final_observation: Optional[SnakeObservation] = None

        # Track episode statistics
        self._episode_score = 0.0
        self._episode_fruits = 0
        self._episode_kills = 0

    def web_actions(
        self, observation: Dict[str, Any]
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """The moves as buttons, named for the observer's action space."""
        if self.base_env.observer == "human":
            names = ["noop", "left", "right", "down", "up"]
        else:
            names = ["straight", "turn left", "turn right"]
        return [(f"{a} · {name}", {"action": a}) for a, name in enumerate(names)]

    def render_web(self, observation: Dict[str, Any]) -> Optional[str]:
        """Draw the grid: walls, the fruit, and the snake with its head highlighted."""
        if "grid" not in observation:
            return None
        grid = observation["grid"]
        styles = {
            0: "background:var(--background-fill-primary);border-radius:2px",
            1: "background:var(--border-color-primary);border-radius:2px",
            2: "background:var(--body-text-color);border-radius:50%",
            3: "background:var(--color-accent);border-radius:4px",
        }
        body = "background:var(--color-accent);opacity:0.45;border-radius:2px"
        cells = [
            f'<span style="{styles.get(value % 10, body)}"></span>'
            for row in grid
            for value in row
        ]
        return (
            '<div role="img" aria-label="Snake board" style="display:inline-grid;'
            f"grid-template-columns:repeat({len(grid[0])},16px);grid-auto-rows:16px;gap:2px;padding:10px;"
            'border:1px solid var(--border-color-primary);border-radius:10px;background:var(--background-fill-secondary)">'
            + "".join(cells)
            + "</div>"
        )

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        **kwargs: Any,
    ) -> SnakeObservation:
        """
        Reset the environment.

        Args:
            seed (`int`, *optional*):
                Seeds this environment's own random generator, which places the
                snake and the fruits, from this reset on. The same seed always
                yields the same observations for the same actions. marlenv has no
                per-instance seed, so this is a ``SeedableSnakeEnv`` generator and
                the process-wide ``np.random`` is left alone.
            episode_id (`str`, *optional*):
                Episode identifier. A UUID is generated when it is not given.

        Returns:
            SnakeObservation with initial game state
        """
        if seed is not None:
            self.base_env.set_rng(seed)
        self._state = State(
            episode_id=episode_id if episode_id is not None else str(uuid4()),
            step_count=0,
        )
        self._episode_score = 0.0
        self._episode_fruits = 0
        self._episode_kills = 0

        # Reset the marlenv environment
        obs = self.env.reset()
        self._final_observation = None

        # Convert observation to list format
        obs_list = obs.tolist() if isinstance(obs, np.ndarray) else obs

        # Get the grid from the environment (access base env directly)
        grid = self.base_env.grid.tolist() if hasattr(self.base_env, "grid") else []

        return SnakeObservation(
            grid=grid,
            observation=obs_list,
            episode_score=self._episode_score,
            episode_steps=self._state.step_count,
            episode_fruits=self._episode_fruits,
            episode_kills=self._episode_kills,
            alive=True,
            done=False,
            reward=0.0,
        )

    def step(self, action: SnakeAction) -> SnakeObservation:  # type: ignore[override]
        """
        Execute a step in the environment.

        Args:
            action: SnakeAction containing the action to take

        Returns:
            SnakeObservation with the result of the action
        """
        if self._final_observation is not None:
            return self._final_observation.model_copy(deep=True)

        self._state.step_count += 1

        # Execute action in marlenv
        obs, reward, done, info = self.env.step(action.action)

        # Update episode statistics
        self._episode_score += reward

        # Convert observation to list format
        obs_list = obs.tolist() if isinstance(obs, np.ndarray) else obs

        # Get the grid from the environment (access base env directly)
        grid = self.base_env.grid.tolist() if hasattr(self.base_env, "grid") else []

        # marlenv moves its running episode counters into info on the last step
        if "episode_fruits" in info:
            fruits, kills = info["episode_fruits"], info["episode_kills"]
        else:
            fruits, kills = self.base_env.epi_fruits, self.base_env.epi_kills
        self._episode_fruits = int(fruits[0])
        self._episode_kills = int(kills[0])

        observation = SnakeObservation(
            grid=grid,
            observation=obs_list,
            episode_score=self._episode_score,
            episode_steps=self._state.step_count,
            episode_fruits=self._episode_fruits,
            episode_kills=self._episode_kills,
            # The step limit also ends the episode, with the snake still alive
            alive=self.base_env.snakes[0].alive,
            done=done,
            reward=float(reward),
            metadata={"info": _json_safe(info)},
        )
        if done:
            self._final_observation = observation.model_copy(deep=True)
        return observation

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state
