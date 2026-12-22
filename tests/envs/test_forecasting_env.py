import asyncio
import json
import time

import numpy as np
import pytest
from forecasting_env.models import (
    DEFAULT_QUANTILE_LEVELS,
    reward_from_losses,
    seasonal_naive_quantiles,
    weighted_quantile_loss,
)
from forecasting_env.server.forecasting_environment import (
    ForecastingEnvironment,
    MAX_ANALYSES,
    PUBLIC_TRAIN_SECRET,
    resolve_secret,
    SECRET_ENV_VAR,
)
from forecasting_env.server.generator import make_task, oracle_quantiles
from openenv.core.env_server.mcp_types import CallToolAction

LEVELS = np.asarray(DEFAULT_QUANTILE_LEVELS)
SECRET = "test-secret"


def make_env(**kwargs):
    return ForecastingEnvironment(secret=SECRET, **kwargs)


def call(env, tool, **arguments):
    return env.step(CallToolAction(tool_name=tool, arguments=arguments))


def naive(view):
    return seasonal_naive_quantiles(
        view["history"],
        view["seasonal_periods"][0],
        view["horizon"],
        view["quantile_levels"],
    )


def reward_of(task, q):
    baseline = seasonal_naive_quantiles(
        task.history, task.seasonal_periods[0], len(task.future), LEVELS
    )
    return reward_from_losses(
        weighted_quantile_loss(task.future, q, LEVELS),
        weighted_quantile_loss(task.future, baseline, LEVELS),
    )


def test_tasks_are_deterministic_and_splits_differ():
    a, b = make_task(5, "train", SECRET), make_task(5, "train", SECRET)
    assert np.array_equal(a.history, b.history)
    assert np.array_equal(a.future, b.future)
    assert a.task_id == b.task_id
    assert np.array_equal(
        oracle_quantiles(5, "train", SECRET, draws=500),
        oracle_quantiles(5, "train", SECRET, draws=500),
    )
    assert not np.array_equal(a.history, make_task(5, "test", SECRET).history)
    with pytest.raises(ValueError):
        make_task(5, "valid", SECRET)
    with pytest.raises(ValueError):
        make_task(5, "train", "")


def test_episode_is_deterministic_given_seed():
    rewards = []
    for _ in range(2):
        env = make_env()
        try:
            view = env.reset(seed=21).metadata
            result = call(env, "submit_forecast", quantiles=naive(view).tolist())
            rewards.append((view["history"], result.reward))
        finally:
            env.close()
    assert rewards[0] == rewards[1]


@pytest.mark.parametrize("seed", range(10))
def test_seasonal_naive_forecast_scores_exactly_zero(seed):
    env = make_env()
    try:
        view = env.reset(seed=seed).metadata
        result = call(env, "submit_forecast", quantiles=naive(view).tolist())
        assert result.error is None
        assert result.reward == 0.0 and result.done
    finally:
        env.close()


def test_oracle_beats_baseline_and_miscalibrated_variants():
    oracle, shrunk, widened = [], [], []
    for seed in range(200):
        task = make_task(seed, "test", SECRET)
        q = oracle_quantiles(seed, "test", SECRET)
        median = q[:, [len(LEVELS) // 2]]
        oracle.append(reward_of(task, q))
        shrunk.append(reward_of(task, median + 0.3 * (q - median)))
        widened.append(reward_of(task, median + 2.0 * (q - median)))
    assert np.mean(oracle) > 0.2
    assert np.mean(oracle) > np.mean(shrunk)
    assert np.mean(oracle) > np.mean(widened)


def test_reward_is_clipped_and_perfect_forecast_scores_one():
    task = make_task(0, "test", SECRET)
    perfect = np.repeat(task.future[:, None], len(LEVELS), axis=1)
    assert reward_of(task, perfect) == 1.0
    assert reward_of(task, perfect + 1e6) == -1.0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda q: q[:-1],  # too few rows
        lambda q: [row[:-1] for row in q],  # too few levels
        lambda q: [row[::-1] for row in q],  # crossing quantiles
        lambda q: [[True] * len(row) for row in q],  # not floats
        lambda q: [["1.0"] * len(row) for row in q],  # strings are not coerced
    ],
)
def test_invalid_forecasts_are_rejected_without_ending_episode(mutate):
    env = make_env()
    try:
        view = env.reset(seed=4).metadata
        good = naive(view)
        good[:, -1] += 1.0  # strictly increasing so reversing creates crossings
        bad = call(env, "submit_forecast", quantiles=mutate(good.tolist()))
        assert bad.error is not None
        assert bad.reward == 0.0 and not bad.done
        retry = call(env, "submit_forecast", quantiles=naive(view).tolist())
        assert retry.error is None and retry.done
    finally:
        env.close()


def test_integer_quantiles_are_accepted():
    env = make_env()
    try:
        view = env.reset(seed=4).metadata
        q = np.round(naive(view)).astype(int)
        q = np.maximum.accumulate(q, axis=1)
        result = call(env, "submit_forecast", quantiles=q.tolist())
        assert result.error is None and result.done
    finally:
        env.close()


def test_process_secret_is_shared_across_threads(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import forecasting_env.server.forecasting_environment as fe

    monkeypatch.delenv(SECRET_ENV_VAR, raising=False)
    monkeypatch.setattr(fe, "_PROCESS_SECRET", None)
    token_hex = fe.secrets.token_hex

    def slow_token_hex(n):  # widen the window between the check and the set
        time.sleep(0.01)
        return token_hex(n)

    monkeypatch.setattr(fe.secrets, "token_hex", slow_token_hex)
    with ThreadPoolExecutor(max_workers=16) as pool:
        got = set(pool.map(lambda _: resolve_secret(split="test"), range(64)))
    assert len(got) == 1


def test_second_submission_is_rejected_and_reward_emitted_once():
    env = make_env()
    try:
        view = env.reset(seed=8).metadata
        first = call(env, "submit_forecast", quantiles=naive(view).tolist())
        assert first.done and first.error is None
        again = call(env, "submit_forecast", quantiles=naive(view).tolist())
        assert again.error is not None and again.reward == 0.0 and again.done
    finally:
        env.close()


async def test_concurrent_submissions_are_scored_once(monkeypatch):
    import forecasting_env.server.forecasting_environment as fe

    validate = fe.validate_quantiles

    def slow_validate(*args):  # widen the window between the check and the score
        time.sleep(0.01)
        return validate(*args)

    monkeypatch.setattr(fe, "validate_quantiles", slow_validate)
    env = make_env()
    try:
        view = env.reset(seed=8).metadata
        action = CallToolAction(
            tool_name="submit_forecast",
            arguments={"quantiles": naive(view).tolist()},
        )
        results = await asyncio.gather(*(env.step_async(action) for _ in range(4)))
        assert sum(result.error is None for result in results) == 1
        assert [result.reward for result in results if result.error] == [0.0] * 3
        assert all(result.done for result in results)
    finally:
        env.close()


def test_analysis_budget_is_enforced_and_gives_no_reward():
    env = make_env()
    try:
        env.reset(seed=2)
        for kind in ("summary", "acf", "decomposition")[:MAX_ANALYSES]:
            result = call(env, "analyze_history", kind=kind)
            assert result.error is None and result.reward == 0.0 and not result.done
        over = call(env, "analyze_history", kind="summary")
        assert over.error is not None and over.reward == 0.0
        unknown = call(env, "analyze_history", kind="forecast")
        assert unknown.error is not None
        view = call(env, "get_task").result
        assert json.loads(view.content[0].text)["analyses_remaining"] == 0
    finally:
        env.close()


def test_future_is_never_exposed_before_submission():
    env = make_env()
    try:
        observation = env.reset(seed=13)
        future = env._task.future
        exposed = [
            observation.model_dump_json(),
            env.state.model_dump_json(),
            call(env, "get_task").model_dump_json(),
        ]
        exposed += [
            call(env, "analyze_history", kind=kind).model_dump_json()
            for kind in ("summary", "acf", "decomposition")
        ]
        blob = " ".join(exposed)
        view = observation.metadata
        assert len(view["history"]) == len(env._task.history)
        assert "future" not in blob and "oracle" not in blob
        # no run of future values appears verbatim anywhere
        tail = json.dumps(future[:3].tolist())[1:-1]
        assert tail not in blob
    finally:
        env.close()


def test_state_is_a_copy():
    env = make_env()
    try:
        env.reset(seed=1)
        call(env, "get_task")
        snapshot = env.state
        snapshot.step_count = 99
        assert env.state.step_count == 1
    finally:
        env.close()


@pytest.mark.parametrize(
    "tool, arguments",
    [
        ("get_task", {}),
        ("analyze_history", {"kind": "summary"}),
        ("submit_forecast", {"quantiles": [[0.0] * len(LEVELS)]}),
    ],
)
def test_tools_before_reset_return_a_clear_error(tool, arguments):
    env = make_env()
    try:
        result = call(env, tool, **arguments)
        assert result.error is not None
        assert "not reset" in json.dumps(result.error.model_dump())
        assert "AttributeError" not in json.dumps(result.error.model_dump())
    finally:
        env.close()


def test_task_id_does_not_reveal_the_seed():
    ids = set()
    for seed in range(50):
        task_id = make_task(seed, "test", SECRET).task_id
        assert str(seed) not in task_id.split("-")
        assert len(task_id) == 16 and int(task_id, 16) >= 0
        assert task_id != make_task(seed, "test", "other-secret").task_id
        ids.add(task_id)
    assert len(ids) == 50


def test_seed_alone_does_not_regenerate_the_future():
    env = make_env()
    try:
        env.reset(seed=3)
        future = env._task.future
    finally:
        env.close()
    for guess in ("other-secret", "forecasting-env", "0", "3"):
        regenerated = make_task(3, "train", guess)
        assert not np.array_equal(regenerated.history, env._task.history)
        assert len(regenerated.future) != len(future) or not np.allclose(
            regenerated.future, future
        )


def test_secret_from_environment_variable_is_reproducible(monkeypatch):
    monkeypatch.setenv(SECRET_ENV_VAR, SECRET)
    envs = [ForecastingEnvironment(), ForecastingEnvironment()]
    try:
        views = [env.reset(seed=11).metadata for env in envs]
        assert views[0] == views[1]
        assert views[0]["history"] == make_task(11, "train", SECRET).history.tolist()
    finally:
        for env in envs:
            env.close()


def test_long_secrets_are_not_truncated():
    prefix = "x" * 64
    a = make_task(5, "test", prefix + "a")
    b = make_task(5, "test", prefix + "b")
    assert a.task_id != b.task_id
    assert not np.array_equal(a.history, b.history)


def test_default_train_secret_is_public_and_test_secret_is_private(monkeypatch):
    monkeypatch.delenv(SECRET_ENV_VAR, raising=False)
    envs = [ForecastingEnvironment(split="train"), ForecastingEnvironment()]
    held_out = ForecastingEnvironment(split="test")
    try:
        views = [env.reset(seed=7).metadata for env in envs]
        assert views[0] == views[1]
        assert views[0]["history"] == (
            make_task(7, "train", PUBLIC_TRAIN_SECRET).history.tolist()
        )
        test_view = held_out.reset(seed=7).metadata
        public = make_task(7, "test", PUBLIC_TRAIN_SECRET)
        assert test_view["task_id"] != public.task_id
        assert test_view["history"] != public.history.tolist()
    finally:
        for env in (*envs, held_out):
            env.close()


def test_rubric_exposes_reward_components():
    env = make_env()
    try:
        view = env.reset(seed=4).metadata
        assert env.rubric.last_components is None
        q = naive(view)
        result = call(env, "submit_forecast", quantiles=q.tolist())
        components = env.rubric.last_components
        assert result.reward == pytest.approx(env.rubric.last_score) == 0.0
        assert components["wql"] == pytest.approx(components["baseline_wql"])
        assert set(components["interval_coverage"]) == {"80%", "60%", "40%", "20%"}
        env.reset(seed=5)
        assert env.rubric.last_components is None
    finally:
        env.close()
