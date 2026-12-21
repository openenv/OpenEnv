# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""pi's models.json sets `maxTokens`, so pi's 16384 default is not the output limit."""

from __future__ import annotations

import json
import shlex

import pytest

pytest.importorskip("harbor")

from harbor.agents.installed.pi import Pi  # noqa: E402
from openenv.harbor import install_fixes  # noqa: E402
from openenv.harbor.install_fixes import (  # noqa: E402
    build_models_json,
    InterceptPi,
    PI_MAX_TOKENS,
)


def _model(config: str) -> dict:
    return json.loads(config)["providers"]["intercept"]["models"][0]


def test_models_json_sets_max_tokens_by_default():
    model = _model(build_models_json("http://proxy", "sess", "m"))
    assert model == {"id": "m", "maxTokens": PI_MAX_TOKENS}
    assert PI_MAX_TOKENS > 16384


@pytest.mark.parametrize(
    ("configured", "expected"), [(None, PI_MAX_TOKENS), (65536, 65536)]
)
async def test_setup_writes_the_limit(monkeypatch, tmp_path, configured, expected):
    async def no_setup(self, environment):
        return None

    commands: list[str] = []

    async def exec_as_agent(self, environment, command, **kwargs):
        commands.append(command)

    monkeypatch.setattr(Pi, "setup", no_setup)
    monkeypatch.setattr(install_fixes.InterceptPi, "exec_as_agent", exec_as_agent)
    config = {"base_url": "http://proxy", "api_key": "sess", "model": "m"}
    if configured:
        config["max_tokens"] = configured
    agent = InterceptPi(
        logs_dir=tmp_path, model_name="intercept/m", intercept_config=config
    )
    await agent.setup(environment=None)

    (command,) = commands
    payload = shlex.split(command.split("printf '%s' ", 1)[1])[0]
    assert _model(payload)["maxTokens"] == expected
