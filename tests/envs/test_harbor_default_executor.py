# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Default executor capacity for served Harbor rollouts."""

from __future__ import annotations

import asyncio
import gc
import os
import sys
import threading
from unittest.mock import Mock

import pytest
from openenv.core.env_server.mcp_environment import CallToolAction
from openenv.harbor import environment, rollout
from openenv.harbor.models import HarborRolloutResult
from openenv.harbor.serving import HarborService


def test_rollout_has_room_for_blocking_sandbox_calls(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENENV_SANDBOX_THREADS", raising=False)
    monkeypatch.setenv("MAX_CONCURRENT_ENVS", "9")
    monkeypatch.setattr(HarborService, "_instance", HarborService(datasets=[]))
    env = environment.HarborEnvironment()
    monkeypatch.setattr(env._provider, "task_dir", lambda *_: tmp_path)

    # A default pool has at most 32 workers. Each call holds its worker until all 33 arrive.
    barrier = threading.Barrier(33, timeout=10)

    async def run_sandbox_calls(**kwargs):
        await asyncio.gather(
            *(asyncio.to_thread(barrier.wait) for _ in range(barrier.parties))
        )
        return HarborRolloutResult()

    monkeypatch.setattr(rollout, "run_rollout", run_sandbox_calls)
    response = asyncio.run(
        env.step_async(CallToolAction(tool_name="run_rollout", arguments={}))
    )
    assert response.error is None
    assert env.state.rollouts_completed == 1


@pytest.mark.parametrize(
    ("concurrent", "override", "expected"),
    [(4, None, 16), (64, "8", 8), (1, None, None), (64, "1", None), (64, "0", None)],
)
def test_installed_pool_size(monkeypatch, concurrent, override, expected):
    # Python 3.13+ sizes its default pool from the CPUs available to this process.
    if sys.version_info >= (3, 13):
        monkeypatch.setattr(os, "cpu_count", lambda: 64)
        monkeypatch.setattr(os, "process_cpu_count", lambda: 1)
    else:
        monkeypatch.setattr(os, "cpu_count", lambda: 1)
    monkeypatch.setenv("MAX_CONCURRENT_ENVS", str(concurrent))
    if override is None:
        monkeypatch.delenv("OPENENV_SANDBOX_THREADS", raising=False)
    else:
        monkeypatch.setenv("OPENENV_SANDBOX_THREADS", override)

    async def check_pool():
        loop = asyncio.get_running_loop()
        install = Mock(wraps=loop.set_default_executor)
        monkeypatch.setattr(loop, "set_default_executor", install)
        environment._size_default_executor()
        if expected is None:
            install.assert_not_called()
        else:
            install.assert_called_once()
            assert install.call_args.args[0]._max_workers == expected

    asyncio.run(check_pool())


def test_sizes_each_loop_once_and_forgets_closed_loops(monkeypatch):
    monkeypatch.setenv("OPENENV_SANDBOX_THREADS", "64")
    original_size = len(environment._SIZED_LOOPS)

    async def check_loop():
        loop = asyncio.get_running_loop()
        with monkeypatch.context() as patch:
            install = Mock(wraps=loop.set_default_executor)
            patch.setattr(loop, "set_default_executor", install)
            environment._size_default_executor()
            environment._size_default_executor()
            install.assert_called_once()

    for _ in range(2):
        asyncio.run(check_loop())
    gc.collect()
    assert len(environment._SIZED_LOOPS) <= original_size
