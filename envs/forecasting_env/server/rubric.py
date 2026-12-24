"""Reward for the forecasting environment as an RFC 004 rubric.

See RFC 004 for the rubric design: `rfcs/004-rubrics.md`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from openenv.core.rubrics import Rubric

try:
    from ..models import (
        reward_from_losses,
        seasonal_naive_quantiles,
        weighted_quantile_loss,
    )
except ImportError:
    from models import (
        reward_from_losses,
        seasonal_naive_quantiles,
        weighted_quantile_loss,
    )


class ForecastSkillRubric(Rubric):
    """Skill score 1 - WQL(forecast) / WQL(seasonal naive), clipped to [-1, 1].

    ``action`` is the validated (horizon, levels) quantile array and
    ``observation`` is the episode's task (history, seasonal periods, realized
    future). After each call, ``last_components`` holds the agent's WQL, the
    baseline's WQL and the empirical coverage of each central interval.
    """

    def __init__(self, levels: np.ndarray):
        super().__init__()
        self.levels = np.asarray(levels, dtype=float)
        self.last_components: dict[str, Any] | None = None

    def forward(self, action: Any, observation: Any) -> float:
        q, task = np.asarray(action, dtype=float), observation
        baseline = seasonal_naive_quantiles(
            task.history, task.seasonal_periods[0], len(task.future), self.levels
        )
        wql = weighted_quantile_loss(task.future, q, self.levels)
        baseline_wql = weighted_quantile_loss(task.future, baseline, self.levels)
        coverage = {}
        for i in range(len(self.levels) // 2):
            lo, hi = q[:, i], q[:, -1 - i]
            width = round(100 * (self.levels[-1 - i] - self.levels[i]))
            coverage[f"{width}%"] = float(
                np.mean((task.future >= lo) & (task.future <= hi))
            )
        self.last_components = {
            "wql": wql,
            "baseline_wql": baseline_wql,
            "interval_coverage": coverage,
        }
        return reward_from_losses(wql, baseline_wql)

    def reset(self) -> None:
        """Clear the components of the previous episode."""
        self.last_components = None
