"""Wire types and scoring helpers shared by the forecasting client and server.

The helpers are pure functions. The reference forecast depends only on the
observed history, so a client can reproduce it; computing the loss or the
reward also needs the realized future, which only the server has until the
forecast is submitted.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

DEFAULT_QUANTILE_LEVELS: tuple[float, ...] = (
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
)

AnalysisKind = Literal["summary", "acf", "decomposition"]


class TaskView(BaseModel):
    """What the agent sees: the history and the forecasting request."""

    task_id: str
    frequency: str = Field(description="Sampling frequency, e.g. 'hourly'.")
    seasonal_periods: list[int] = Field(
        description="Known seasonal periods in steps; the first is the primary one."
    )
    history: list[float] = Field(description="Observed values, oldest first.")
    horizon: int = Field(description="Number of future steps to forecast.")
    quantile_levels: list[float]
    analyses_remaining: int
    submitted: bool = False


class ForecastFeedback(BaseModel):
    """Returned once, after a valid forecast is submitted."""

    reward: float = Field(
        description="1 - WQL(forecast) / WQL(seasonal naive), clipped to [-1, 1]."
    )
    wql: float = Field(description="Weighted quantile loss of the forecast.")
    baseline_wql: float = Field(description="Weighted quantile loss of the baseline.")
    interval_coverage: dict[str, float] = Field(
        description="Empirical coverage of each central interval, e.g. '80%'."
    )
    actual: list[float] = Field(description="The realized future, revealed at the end.")


def pinball_loss(y: np.ndarray, q: np.ndarray, levels: np.ndarray) -> float:
    """Total pinball loss of quantiles ``q`` (H x Q) for outcomes ``y`` (H)."""
    diff = y[:, None] - q
    return float(np.sum(np.maximum(levels * diff, (levels - 1.0) * diff)))


def weighted_quantile_loss(y: np.ndarray, q: np.ndarray, levels: np.ndarray) -> float:
    """WQL as used in GluonTS/fev: 2 * total pinball loss / (Q * sum |y|).

    The normalizer cancels in the reward ratio; it is kept so that reported
    values are comparable with the standard definition.
    """
    scale = float(np.sum(np.abs(y))) * len(levels)
    return 2.0 * pinball_loss(y, q, levels) / max(scale, 1e-12)


def seasonal_naive_quantiles(
    history: list[float] | np.ndarray,
    period: int,
    horizon: int,
    levels: list[float] | np.ndarray,
) -> np.ndarray:
    """Seasonal-naive reference forecast, an H x Q array.

    The point forecast repeats the last observed season. Quantiles add the
    empirical quantiles of the in-sample lag-``period`` differences,
    scaled by sqrt(k) for steps that are k seasons ahead, and are clipped at 0
    because every series in this environment is nonnegative.
    """
    y = np.asarray(history, dtype=float)
    levels = np.asarray(levels, dtype=float)
    if len(y) <= period:
        raise ValueError("history must be longer than the seasonal period")
    residuals = y[period:] - y[:-period]
    offsets = np.quantile(residuals, levels)
    steps = np.arange(horizon)
    k = steps // period + 1
    point = y[len(y) - period + steps % period]
    q = point[:, None] + np.sqrt(k)[:, None] * offsets[None, :]
    return np.maximum(q, 0.0)


def reward_from_losses(wql: float, baseline_wql: float) -> float:
    """Skill score against the baseline, clipped to [-1, 1]."""
    if baseline_wql <= 0.0:
        return 0.0 if wql <= 0.0 else -1.0
    return float(min(1.0, max(-1.0, 1.0 - wql / baseline_wql)))


def validate_quantiles(
    quantiles: list[list[float]], horizon: int, n_levels: int
) -> np.ndarray:
    """Check shape, finiteness and monotonicity; return an H x Q array."""
    if len(quantiles) != horizon or any(len(row) != n_levels for row in quantiles):
        raise ValueError(
            f"invalid shape: expected {horizon} rows of {n_levels} quantiles"
        )
    q = np.asarray(quantiles, dtype=float)
    if not all(math.isfinite(v) for v in q.ravel()):
        raise ValueError("invalid value: quantiles must be finite numbers")
    if np.any(np.diff(q, axis=1) < 0):
        raise ValueError(
            "invalid quantiles: each row must be nondecreasing across levels"
        )
    return q
