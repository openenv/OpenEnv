# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The oh-my-pi seam and `InterceptOhMyPi`."""

from __future__ import annotations

import json
import shlex

import pytest

pytest.importorskip("harbor")

from openenv.harbor import oh_my_pi as omp, seams  # noqa: E402


@pytest.fixture(autouse=True)
def _no_overrides(monkeypatch):
    monkeypatch.delenv("OPENENV_OMP_TOOLS", raising=False)
    monkeypatch.delenv("OPENENV_OMP_MAX_TOKENS", raising=False)


def _resolve():
    return seams.get("oh-my-pi").resolve(
        base_url="http://proxy", session="sess", model="Org/M"
    )


def test_seam_routes_omp_to_the_proxy():
    model, kwargs, agent_env, proc_env = _resolve()
    assert model == "intercept/M"
    assert kwargs["intercept_config"] == {
        "base_url": "http://proxy",
        "api_key": "sess",
        "model": "M",
    }
    assert not agent_env and not proc_env


def test_seam_reads_the_servers_settings(monkeypatch):
    monkeypatch.setenv("OPENENV_OMP_TOOLS", "read,bash")
    monkeypatch.setenv("OPENENV_OMP_MAX_TOKENS", "16384")
    config = _resolve()[1]["intercept_config"]
    assert (config["tools"], config["max_tokens"]) == ("read,bash", 16384)


def test_models_yml_keeps_the_capture_consistent():
    config = json.loads(omp.build_models_yml("http://proxy", "sess", "M", 32768))
    provider = config["providers"][omp.PROVIDER]
    assert provider["baseUrl"] == "http://proxy/v1"
    assert provider["api"] == "openai-completions"
    # The effort stays the engine's; past reasoning is replayed even behind a public URL
    assert provider["compat"] == {
        "supportsReasoningEffort": False,
        "replayReasoningContent": True,
    }
    assert provider["models"] == [{"id": "M", "input": ["text"], "maxTokens": 32768}]


def _agent(tmp_path, monkeypatch, **kwargs):
    commands: list[str] = []

    async def exec_as_agent(self, environment, command, **kwargs):
        commands.append(command)

    async def ensure_system_dependencies(self, environment, packages):
        commands.append("deps " + " ".join(packages))

    monkeypatch.setattr(omp.InterceptOhMyPi, "exec_as_agent", exec_as_agent)
    monkeypatch.setattr(
        omp.InterceptOhMyPi, "ensure_system_dependencies", ensure_system_dependencies
    )
    agent = omp.InterceptOhMyPi(logs_dir=tmp_path, model_name="intercept/M", **kwargs)
    return agent, commands


async def test_preinstalled_omp_is_not_installed_again(tmp_path, monkeypatch):
    agent, commands = _agent(tmp_path, monkeypatch)
    await agent.install(environment=None)
    assert commands == [agent.get_version_command()]


async def test_install_uses_the_checked_bundle(tmp_path, monkeypatch):
    agent, commands = _agent(tmp_path, monkeypatch)
    calls = {"n": 0}

    async def exec_as_agent(self, environment, command, **kwargs):
        commands.append(command)
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("omp: command not found")

    monkeypatch.setattr(omp.InterceptOhMyPi, "exec_as_agent", exec_as_agent)
    await agent.install(environment=None)
    installs = [c for c in commands if omp.BUNDLE_URL in c]
    assert len(installs) == 1
    assert omp.BUNDLE_SHA256 in installs[0]
    assert not any("bun install -g" in c for c in commands)


async def test_install_falls_back_to_npm(tmp_path, monkeypatch):
    agent, commands = _agent(tmp_path, monkeypatch)
    calls = {"n": 0}

    async def exec_as_agent(self, environment, command, **kwargs):
        commands.append(command)
        calls["n"] += 1
        if calls["n"] == 1 or omp.BUNDLE_URL in command:
            raise RuntimeError("failed")

    monkeypatch.setattr(omp.InterceptOhMyPi, "exec_as_agent", exec_as_agent)
    await agent.install(environment=None)
    assert any(
        f"bun install -g {omp.OMP_PACKAGE}@{omp.OMP_VERSION}" in c for c in commands
    )


async def test_run_uses_the_proxy_route_and_pis_session_folder(tmp_path, monkeypatch):
    agent, commands = _agent(
        tmp_path, monkeypatch, intercept_config={"model": "M", "tools": "read,bash"}
    )
    await agent.run("fix it", environment=None, context=None)
    command = commands[-1]
    assert f"--provider {omp.PROVIDER} --model M " in command
    assert "--no-tools --tools read,bash " in command
    assert "--thinking off" in command
    assert '--config "$D/overlay.yml"' in command
    # Where Harbor's trajectory converter and OpenEnv's session reader (agent/pi/sessions) look
    assert "--session-dir /logs/agent/pi/sessions " in command


@pytest.mark.parametrize("instruction", ["- fix the failing test", "@app.py crashes"])
async def test_run_passes_a_flag_like_instruction_as_the_prompt(
    tmp_path, monkeypatch, instruction
):
    """omp reads a leading `-` as a flag and a leading `@` as a file to attach, unless after `--`."""
    agent, commands = _agent(tmp_path, monkeypatch, intercept_config={"model": "M"})
    await agent.run(instruction, environment=None, context=None)
    assert f' --config "$D/overlay.yml" -- {shlex.quote(instruction)} ' in commands[-1]


async def test_setup_refuses_to_run_without_the_route(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch)

    async def no_setup(self, environment):
        return None

    monkeypatch.setattr(omp.Pi, "setup", no_setup)
    with pytest.raises(ValueError, match="intercept_config"):
        await agent.setup(environment=None)


@pytest.mark.parametrize(("configured", "expected"), [(None, 32768), (16384, 16384)])
async def test_setup_writes_the_output_limit(
    tmp_path, monkeypatch, configured, expected
):
    agent, commands = _agent(tmp_path, monkeypatch)
    agent._intercept_config = {"base_url": "http://proxy", "api_key": "s", "model": "M"}
    if configured:
        agent._intercept_config["max_tokens"] = configured

    async def no_setup(self, environment):
        return None

    monkeypatch.setattr(omp.Pi, "setup", no_setup)
    await agent.setup(environment=None)
    (command,) = [c for c in commands if "models.yml" in c]
    assert f'"maxTokens": {expected}' in command
