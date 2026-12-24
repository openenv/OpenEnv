"""OpenEnv MCP boundary. Agents receive tools, never simulation controls."""

import logging
import os
import secrets
import threading
from uuid import uuid4

import numpy as np
from fastmcp import FastMCP
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolObservation
from openenv.core.env_server.types import Observation, State
from pydantic import StrictFloat

try:
    from ..models import (
        AnalysisKind,
        DEFAULT_QUANTILE_LEVELS,
        ForecastFeedback,
        TaskView,
        validate_quantiles,
    )
except ImportError:
    from models import (
        AnalysisKind,
        DEFAULT_QUANTILE_LEVELS,
        ForecastFeedback,
        TaskView,
        validate_quantiles,
    )

from .generator import make_task
from .rubric import ForecastSkillRubric

MAX_ANALYSES = 3
LEVELS = np.asarray(DEFAULT_QUANTILE_LEVELS)
SECRET_ENV_VAR = "FORECASTING_ENV_SECRET"
# Public default for the train split only: train tasks are reproducible across
# restarts and replicas without configuration, but an agent that can execute this
# package's code could regenerate them. Set FORECASTING_ENV_SECRET to prevent that.
PUBLIC_TRAIN_SECRET = "forecasting-env-public-train"

logger = logging.getLogger(__name__)
_PROCESS_SECRET: str | None = None
_PROCESS_SECRET_LOCK = threading.Lock()


def resolve_secret(secret: str | None = None, split: str = "train") -> str:
    """Secret that keys task generation.

    Order: the argument, then ``FORECASTING_ENV_SECRET``. Without either, the
    train split uses the public ``PUBLIC_TRAIN_SECRET`` (reproducible), and the
    test split uses a random per-process secret, so held-out answers cannot be
    regenerated from the public code (and test tasks differ across restarts).
    """
    global _PROCESS_SECRET
    secret = secret or os.getenv(SECRET_ENV_VAR)
    if secret:
        return secret
    if split == "train":
        return PUBLIC_TRAIN_SECRET
    with _PROCESS_SECRET_LOCK:
        if _PROCESS_SECRET is None:
            _PROCESS_SECRET = secrets.token_hex(32)
            logger.warning(
                "%s is not set; the %s split uses a random per-process secret, so "
                "its tasks are not reproducible across restarts",
                SECRET_ENV_VAR,
                split,
            )
        return _PROCESS_SECRET


def analyze(history: np.ndarray, periods: list[int], kind: str) -> dict:
    """Deterministic summaries of the observed history only."""
    if kind == "summary":
        qs = np.quantile(history, [0.05, 0.25, 0.5, 0.75, 0.95])
        return {
            "n": int(len(history)),
            "mean": round(float(history.mean()), 3),
            "std": round(float(history.std()), 3),
            "min": float(history.min()),
            "max": float(history.max()),
            "last": float(history[-1]),
            "zero_fraction": round(float(np.mean(history == 0.0)), 3),
            "quantiles": {
                f"{p:.2f}": round(float(v), 3)
                for p, v in zip([0.05, 0.25, 0.5, 0.75, 0.95], qs)
            },
        }
    if kind == "acf":
        x = history - history.mean()
        denom = float(np.dot(x, x)) or 1.0
        lags = sorted(
            {*range(1, 11), *periods, *(2 * p for p in periods)} & set(range(1, len(x)))
        )
        return {
            "acf": {
                str(k): round(float(np.dot(x[k:], x[:-k]) / denom), 3) for k in lags
            }
        }
    # classical additive decomposition on the primary period
    p = periods[0]
    kernel = np.ones(p) / p
    trend = np.convolve(history, kernel, mode="valid")
    offset = (p - 1) // 2
    detrended = history[offset : offset + len(trend)] - trend
    phase = (np.arange(len(detrended)) + offset) % p
    seasonal = np.array([detrended[phase == j].mean() for j in range(p)])
    residual = detrended - seasonal[phase]
    return {
        "period": p,
        "trend_last": round(float(trend[-1]), 3),
        "trend_slope_per_step": round(float((trend[-1] - trend[-1 - p]) / p), 4)
        if len(trend) > p
        else 0.0,
        "seasonal_indices": [round(float(v), 3) for v in seasonal],
        "seasonal_phase_of_next_step": int(len(history) % p),
        "residual_std": round(float(residual.std()), 3),
    }


class ForecastingEnvironment(MCPEnvironment):
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self, split=None, secret=None):
        self.split = split or os.getenv("FORECASTING_SPLIT", "train")
        self._secret = resolve_secret(secret, self.split)
        self._task = None
        self._analyses_left = MAX_ANALYSES
        self._reward = 0.0
        self._done = False
        self._state = State(episode_id=str(uuid4()), step_count=0)
        # FastMCP runs tools on worker threads; one session can call them concurrently.
        self._lock = threading.Lock()
        mcp = FastMCP("forecasting_env")

        @mcp.tool
        def get_task() -> dict:
            """Read the series history and the forecasting request; does not end the episode."""
            self._require_task()
            return self._view()

        @mcp.tool(
            description=(
                "Summarize the history: 'summary', 'acf' or 'decomposition'. "
                f"Limited to {MAX_ANALYSES} calls per episode; gives no score."
            )
        )
        def analyze_history(kind: AnalysisKind) -> dict:
            self._require_task()
            with self._lock:
                if self._done:
                    raise ValueError("episode is over; no further analyses")
                if self._analyses_left <= 0:
                    raise ValueError("invalid call: analysis budget exhausted")
                self._analyses_left -= 1
            return analyze(self._task.history, self._task.seasonal_periods, kind)

        @mcp.tool
        def submit_forecast(quantiles: list[list[StrictFloat]]) -> dict:
            """Submit the forecast once: one row per future step, one value per quantile level, nondecreasing within a row.

            Ends the episode. Reward is 1 - WQL(forecast) / WQL(seasonal naive), clipped to [-1, 1].
            """
            task = self._require_task()
            with self._lock:
                if self._done:
                    raise ValueError("episode is over; forecast already submitted")
                q = validate_quantiles(quantiles, len(task.future), len(LEVELS))
                return self._score(q).model_dump()

        super().__init__(mcp)
        self.rubric = ForecastSkillRubric(LEVELS)

    def _require_task(self):
        if self._task is None:
            raise ValueError("environment not reset; call reset() first")
        return self._task

    def _view(self) -> dict:
        task = self._task
        return TaskView(
            task_id=task.task_id,
            frequency=task.frequency,
            seasonal_periods=task.seasonal_periods,
            history=task.history.tolist(),
            horizon=len(task.future),
            quantile_levels=LEVELS.tolist(),
            analyses_remaining=self._analyses_left,
            submitted=self._done,
        ).model_dump()

    def _score(self, q: np.ndarray) -> ForecastFeedback:
        task = self._task
        self._reward = self.rubric(q, task)
        self._done = True
        return ForecastFeedback(
            reward=self._reward,
            **self.rubric.last_components,
            actual=task.future.tolist(),
        )

    def reset(self, seed=None, episode_id=None, **kwargs):
        if seed is None:
            seed = int(np.random.default_rng().integers(2**31))
        self._task = make_task(seed, self.split, self._secret)
        self._reset_rubric()
        self._analyses_left = MAX_ANALYSES
        self._reward = 0.0
        self._done = False
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        return Observation(reward=0.0, done=False, metadata=self._view())

    def _finish(self, observation):
        self._state.step_count += 1
        observation.done = self._done
        # Only the one accepted submission carries the reward.
        ended_episode = (
            isinstance(observation, CallToolObservation)
            and observation.tool_name == "submit_forecast"
            and observation.error is None
        )
        observation.reward = self._reward if ended_episode else 0.0
        return observation

    def step(self, action, timeout_s=None, **kwargs):
        return self._finish(super().step(action, timeout_s=timeout_s, **kwargs))

    async def step_async(self, action, timeout_s=None, **kwargs):
        return self._finish(
            await super().step_async(action, timeout_s=timeout_s, **kwargs)
        )

    def _step_impl(self, action, timeout_s=None, **kwargs):
        raise ValueError("Use MCP tools: get_task, analyze_history or submit_forecast")

    @property
    def state(self):
        return self._state.model_copy(deep=True)
