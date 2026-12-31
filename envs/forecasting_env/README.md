---
title: Probabilistic Forecasting
emoji: 📈
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 8000
base_path: /web
license: bsd-3-clause
tags:
  - openenv
  - reinforcement-learning
  - forecasting
  - time-series
  - uncertainty
---

# Probabilistic Forecasting

An OpenEnv MCP environment for probabilistic time-series forecasting. The agent
reads the history of a series and submits quantile forecasts for the next steps.
The reward is a skill score built on a proper scoring rule, so it pays for
forecasts that are both accurate and calibrated: intervals that are too narrow
or too wide both score lower than the true predictive distribution.

## Task and interaction

Each episode is one series. The observation gives the history (nonnegative
values, oldest first), the frequency, the known seasonal periods, the horizon
`H` and the quantile levels (0.1, 0.2, ..., 0.9).

Agent-facing MCP tools:

- `get_task()`: read the history and the request; does not end the episode.
- `analyze_history(kind)`: a deterministic summary of the history, with `kind`
  one of `summary`, `acf` or `decomposition` (a classical moving-average
  decomposition, approximate for even periods). At most 3 calls per episode; no
  score is returned.
- `submit_forecast(quantiles)`: an `H x 9` list of numbers, one row per future
  step, nondecreasing within each row. Ends the episode and returns the reward,
  the loss of the forecast and of the baseline, the empirical coverage of each
  central interval, and the realized future.

A forecast with the wrong shape, non-numeric or non-finite values, or crossing
quantiles is rejected with an error; the episode continues and the agent can
submit again. The training orchestrator owns `reset(seed=...)`, `step` and
`state`; these are not exposed as agent tools.

## Reward

```
reward = clip(1 - WQL(forecast) / WQL(seasonal naive), -1, 1)
```

`WQL` is the weighted quantile loss (twice the pinball loss summed over steps
and levels, divided by the number of levels and the sum of absolute actuals),
a discrete approximation of CRPS. The seasonal-naive reference repeats the last
season and adds the empirical quantiles of the in-sample seasonal differences,
widened by `sqrt(k)` for steps `k` seasons ahead. It is computed from the history
alone (`forecasting_env.seasonal_naive_quantiles`), so submitting it scores
exactly 0. A perfect forecast scores 1. The reward is emitted once, on the
step that submits a valid forecast; every other step has reward 0.

The WQL is a proper scoring rule. The per-episode ratio divides by the
baseline's loss on the same outcome, so it is only approximately proper; in
practice the true predictive distribution still scores best. Scaling the
oracle intervals around the oracle median by 0.7, 0.85, 1, 1.15 and 1.3 gives
mean rewards of 0.335, 0.344, **0.347**, 0.339 and 0.327 over 1,000 `test`
seeds.

## Tasks

Series are generated from a seed. Each combines a level, a linear trend, one or
two seasonal components, random level shifts, Student-t or Gaussian noise,
clipping at zero and, in about a quarter of the series, intermittent zeros. Four
frequencies are used:

| Frequency | Seasonal periods | History length | Horizon |
|---|---|---|---|
| hourly | 24, 168 | 504 or 720 | 24 or 48 |
| daily | 7 | 180 or 365 | 14 or 28 |
| weekly | 52 | 156 or 260 | 13 or 26 |
| monthly | 12 | 96 or 144 | 12 or 18 |

The `train` and `test` splits are different random streams of the same
process, so `test` is an in-distribution held-out set, not a shift. Select a
split with the `FORECASTING_SPLIT` environment variable (default `train`).

Every random draw is keyed by a secret as well as the seed, and the task id is
an opaque hash. The secret is `FORECASTING_ENV_SECRET` if it is set. Otherwise
the `train` split uses a fixed public secret, so training tasks are reproducible
across restarts and replicas without configuration, and the `test` split uses a
random per-process secret (with a logged warning), so held-out answers cannot be
regenerated from the public code. If the agent can execute this package's code
during training, set `FORECASTING_ENV_SECRET` so that `train` answers cannot be
regenerated either.

Because the generating process is known, `oracle_quantiles` in
`server/generator.py` gives the quantiles of the future under the true process,
conditioned on the latent level and parameters at the end of the history. They
are estimated from 20,000 simulated futures; over 100 `test` seeds the reward
of this estimate differs from a 200,000-draw estimate by 0.001 on average
(at most 0.004). The server never computes them; they are used only by the
evaluation script and the tests.

## Baselines

Mean reward over 500 `test` seeds
(`envs/forecasting_env/scripts/evaluate_baselines.py`, fixed secret
`forecasting-env-baselines`):

| Forecaster | Mean reward | Share > 0 |
|---|---|---|
| seasonal naive | 0.000 | 0.00 |
| seasonal average of the last 4 cycles, with residual quantiles | 0.112 | 0.81 |
| oracle median, used for every level | 0.178 | 0.79 |
| oracle, intervals shrunk to 0.3x | 0.268 | 0.91 |
| oracle, intervals widened to 2x | 0.236 | 0.92 |
| oracle | 0.341 | 0.97 |

The oracle knows the latent level and the true parameters, which an agent
never sees, so it is an upper benchmark, not a target reachable from the
history alone. It is also not the maximum reward: a reward of 1 requires
knowing the future, which only the true future submitted at every level
attains. The `validation` block in `openenv.yaml` therefore declares the reward
range [-1, 1] without an `oracle:` entry.

The reward is computed by `ForecastSkillRubric` (`server/rubric.py`, RFC 004),
set as `env.rubric`; after each submission its `last_components` holds the
agent's WQL, the baseline's WQL and the interval coverage.

## Quick start

```bash
cd envs/forecasting_env
uv run --project . server
```

```python
from forecasting_env import ForecastingEnv, seasonal_naive_quantiles

with ForecastingEnv(base_url="http://localhost:8000").sync() as env:
    env.reset(seed=0)
    task = env.call_tool("get_task")
    q = seasonal_naive_quantiles(
        task["history"],
        task["seasonal_periods"][0],
        task["horizon"],
        task["quantile_levels"],
    )
    result = env.call_tool("submit_forecast", quantiles=q.tolist())
    print(result["reward"])  # 0.0 for the reference forecast
```

## Tests

```bash
PYTHONPATH=src:envs uv run pytest tests/envs/test_forecasting_env.py -v
```
