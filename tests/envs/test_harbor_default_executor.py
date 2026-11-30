# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The server loop's default executor is sized for the rollouts it admits.

Sandbox backends that wrap a blocking SDK run it through `asyncio.to_thread`, and every rollout of a
served deployment shares one loop. With Python's default of min(32, CPUs + 4) threads, an agent run
holding its thread for minutes leaves every other sandbox call of every other rollout queueing.
"""

from __future__ import annotations

import asyncio
import time

import pytest

pytest.importorskip("openenv.harbor.tasks")

from openenv.harbor import environment  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("OPENENV_SANDBOX_THREADS", raising=False)
    monkeypatch.delenv("MAX_CONCURRENT_ENVS", raising=False)
    environment._SIZED_LOOPS.clear()
    yield
    environment._SIZED_LOOPS.clear()


def _blocking_calls_wall_time(n: int, seconds: float) -> float:
    """Wall time of `n` concurrent blocking calls through `to_thread`, after the rollout hook ran."""

    async def main() -> float:
        environment._size_default_executor()
        start = time.perf_counter()
        await asyncio.gather(
            *(asyncio.to_thread(time.sleep, seconds) for _ in range(n))
        )
        return time.perf_counter() - start

    return asyncio.run(main())


def test_blocking_sandbox_calls_run_concurrently_up_to_the_admitted_rollouts(
    monkeypatch,
):
    """4 x MAX_CONCURRENT_ENVS threads: as many blocking calls as that run at once, not 32 at a time."""
    monkeypatch.setenv("MAX_CONCURRENT_ENVS", "64")
    n = 4 * environment._DEFAULT_EXECUTOR_WORKERS
    # With the default pool this takes at least 4 rounds (0.8 s); with the sized one, one round
    assert _blocking_calls_wall_time(n, 0.2) < 0.6


def test_explicit_thread_count_wins(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_ENVS", "64")
    monkeypatch.setenv("OPENENV_SANDBOX_THREADS", "300")
    assert environment._executor_workers() == 300


def test_never_smaller_than_pythons_default(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_ENVS", "1")
    assert environment._executor_workers() == environment._DEFAULT_EXECUTOR_WORKERS

    async def main() -> object:
        environment._size_default_executor()
        # Not replaced: the loop still lazily creates Python's own default on first use
        return asyncio.get_running_loop()._default_executor

    assert asyncio.run(main()) is None


def test_sized_once_per_loop(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_ENVS", "64")

    async def main() -> bool:
        environment._size_default_executor()
        first = asyncio.get_running_loop()._default_executor
        environment._size_default_executor()
        return asyncio.get_running_loop()._default_executor is first

    assert asyncio.run(main())
