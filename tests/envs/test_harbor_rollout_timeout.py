# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`OPENENV_HARBOR_ROLLOUT_TIMEOUT_S` sets how long one `run_rollout` call may take, on both ends."""

from __future__ import annotations

import pytest
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.harbor import client, environment
from openenv.harbor.serving import HarborService


@pytest.fixture
def harbor_env(monkeypatch):
    monkeypatch.setattr(HarborService, "_instance", HarborService(datasets=[]))
    return environment.HarborEnvironment()


def _captured_step_timeouts(monkeypatch):
    seen: list[float | None] = []

    def step(self, action, timeout_s=None, **kwargs):
        seen.append(timeout_s)

    async def step_async(self, action, timeout_s=None, **kwargs):
        seen.append(timeout_s)

    monkeypatch.setattr(MCPEnvironment, "step", step)
    monkeypatch.setattr(MCPEnvironment, "step_async", step_async)
    return seen


async def test_server_defaults_to_1800s(monkeypatch, harbor_env):
    monkeypatch.delenv("OPENENV_HARBOR_ROLLOUT_TIMEOUT_S", raising=False)
    seen = _captured_step_timeouts(monkeypatch)
    harbor_env.step(object())
    await harbor_env.step_async(object())
    assert seen == [1800.0, 1800.0]


async def test_server_reads_the_variable_per_call(monkeypatch, harbor_env):
    seen = _captured_step_timeouts(monkeypatch)
    monkeypatch.setenv("OPENENV_HARBOR_ROLLOUT_TIMEOUT_S", "21600")
    harbor_env.step(object())
    await harbor_env.step_async(object())
    assert seen == [21600.0, 21600.0]


def test_server_keeps_an_explicit_timeout(monkeypatch, harbor_env):
    monkeypatch.setenv("OPENENV_HARBOR_ROLLOUT_TIMEOUT_S", "21600")
    seen = _captured_step_timeouts(monkeypatch)
    harbor_env.step(object(), timeout_s=60.0)
    assert seen == [60.0]


@pytest.mark.parametrize(
    ("value", "expected"), [(None, 1800.0), ("", 1800.0), ("7200", 7200.0)]
)
def test_client_default_follows_the_variable(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("OPENENV_HARBOR_ROLLOUT_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("OPENENV_HARBOR_ROLLOUT_TIMEOUT_S", value)
    seen = {}

    def init(self, base_url, message_timeout_s=60.0, **kwargs):
        seen["timeout"] = message_timeout_s

    monkeypatch.setattr(client.MCPToolClient, "__init__", init)
    env = client.HarborEnv("http://localhost:8000")
    env._http.close()
    assert seen["timeout"] == expected


def test_client_keeps_an_explicit_timeout(monkeypatch):
    monkeypatch.setenv("OPENENV_HARBOR_ROLLOUT_TIMEOUT_S", "7200")
    seen = {}

    def init(self, base_url, message_timeout_s=60.0, **kwargs):
        seen["timeout"] = message_timeout_s

    monkeypatch.setattr(client.MCPToolClient, "__init__", init)
    env = client.HarborEnv("http://localhost:8000", message_timeout_s=90.0)
    env._http.close()
    assert seen["timeout"] == 90.0
