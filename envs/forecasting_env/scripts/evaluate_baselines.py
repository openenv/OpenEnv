"""Reproduce the baseline table in the README.

Usage (from the repository root):

    PYTHONPATH=src:envs python envs/forecasting_env/scripts/evaluate_baselines.py --seeds 500

The oracle rows use ``oracle_quantiles``, which conditions on the generator's
latent level and parameters; an agent never sees them. ``--scales`` adds a
calibration sweep: oracle intervals scaled around the oracle median.
"""

import argparse

import numpy as np

from forecasting_env.models import (
    DEFAULT_QUANTILE_LEVELS,
    reward_from_losses,
    seasonal_naive_quantiles,
    weighted_quantile_loss,
)
from forecasting_env.server.generator import make_task, oracle_quantiles

LEVELS = np.asarray(DEFAULT_QUANTILE_LEVELS)
SECRET = "forecasting-env-baselines"


def seasonal_average(history, period, horizon, cycles=4):
    """Average of the last ``cycles`` seasons plus empirical residual quantiles."""
    y = np.asarray(history)
    k = max(1, min(cycles, len(y) // period - 1))
    seasons = y[len(y) - k * period :].reshape(k, period)
    point = seasons.mean(axis=0)
    fitted = np.array(
        [y[t - period * np.arange(1, k + 1)].mean() for t in range(k * period, len(y))]
    )
    offsets = np.quantile(y[k * period :] - fitted, LEVELS)
    steps = np.arange(horizon)
    q = point[steps % period][:, None] + offsets[None, :]
    return np.maximum(q, 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=500)
    parser.add_argument("--split", default="test")
    parser.add_argument("--secret", default=SECRET)
    parser.add_argument("--scales", type=float, nargs="*", default=[])
    args = parser.parse_args()

    rows = {
        "seasonal naive": [],
        "seasonal average (4 cycles)": [],
        "oracle median only": [],
        "oracle, intervals x0.3": [],
        "oracle, intervals x2": [],
        "oracle": [],
        **{f"oracle, intervals x{c:g}": [] for c in args.scales},
    }
    for seed in range(args.seeds):
        task = make_task(seed, args.split, args.secret)
        period, horizon = task.seasonal_periods[0], len(task.future)
        base = seasonal_naive_quantiles(task.history, period, horizon, LEVELS)
        base_wql = weighted_quantile_loss(task.future, base, LEVELS)
        q = oracle_quantiles(seed, args.split, args.secret)
        median = q[:, [len(LEVELS) // 2]]
        forecasts = {
            "seasonal naive": base,
            "seasonal average (4 cycles)": seasonal_average(
                task.history, period, horizon
            ),
            "oracle median only": np.repeat(median, len(LEVELS), axis=1),
            "oracle, intervals x0.3": median + 0.3 * (q - median),
            "oracle, intervals x2": median + 2.0 * (q - median),
            "oracle": q,
            **{
                f"oracle, intervals x{c:g}": median + c * (q - median)
                for c in args.scales
            },
        }
        for name, f in forecasts.items():
            wql = weighted_quantile_loss(task.future, f, LEVELS)
            rows[name].append(reward_from_losses(wql, base_wql))

    print(f"| Forecaster ({args.seeds} {args.split} seeds) | Mean reward | Share > 0 |")
    print("|---|---|---|")
    for name, rewards in rows.items():
        r = np.asarray(rewards)
        print(f"| {name} | {r.mean():.3f} | {np.mean(r > 0):.2f} |")


if __name__ == "__main__":
    main()
