# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The hermes seam and `InterceptHermes`, whose install works against hermes-agent's releases."""

from __future__ import annotations

import re

import pytest

pytest.importorskip("harbor")

from openenv.harbor import seams  # noqa: E402
from openenv.harbor.install_fixes import HERMES_VERSION, InterceptHermes  # noqa: E402
from openenv.harbor.rollout import build_trial_config  # noqa: E402


def test_seam_routes_hermes_to_the_proxy():
    seam = seams.get("hermes")
    model, kwargs, agent_env, proc_env = seam.resolve(
        base_url="http://proxy", session="sess", model="Qwen/Qwen3-8B"
    )
    assert seam.import_path == "openenv.harbor.install_fixes:InterceptHermes"
    assert model == "openai/Qwen3-8B"
    assert agent_env == {"OPENAI_API_KEY": "sess", "OPENAI_BASE_URL": "http://proxy/v1"}
    assert not proc_env, "the key must not replace the grader's OPENAI_API_KEY"


def _agent(tmp_path, monkeypatch, *, installed_in=None, version=None):
    """`InterceptHermes` in a sandbox where hermes is installed under `installed_in`, or absent.

    As in hermes, `hermes --version` runs under HERMES_HOME, or ~/.hermes when it is unset, and fails
    under any home other than the one hermes was installed into. Harbor's own version probe runs the
    version command with no extra env, so the home has to be in the command itself.
    """
    commands: list[str] = []

    async def exec_as_agent(self, environment, command, env=None, **kwargs):
        commands.append(command)
        inline = re.search(r"HERMES_HOME=(\S+) hermes --version", command)
        home = inline[1] if inline else (env or {}).get("HERMES_HOME", "~/.hermes")
        if command == self.get_version_command() and home != installed_in:
            raise RuntimeError(
                "no dependency environment is committed for this install"
            )

    async def ensure_system_dependencies(self, environment, packages):
        commands.append("deps " + " ".join(packages))

    monkeypatch.setattr(InterceptHermes, "exec_as_agent", exec_as_agent)
    monkeypatch.setattr(
        InterceptHermes, "ensure_system_dependencies", ensure_system_dependencies
    )
    agent = InterceptHermes(logs_dir=tmp_path, model_name="openai/m", version=version)
    return agent, commands


@pytest.mark.parametrize(
    "installed_in,reinstalled",
    [("/tmp/hermes", False), ("~/.hermes", True), (None, True)],
)
async def test_only_hermes_installed_in_the_run_home_is_kept(
    tmp_path, monkeypatch, installed_in, reinstalled
):
    """`Hermes.run` sets HERMES_HOME=/tmp/hermes, where a default install in ~/.hermes has no environment."""
    agent, commands = _agent(tmp_path, monkeypatch, installed_in=installed_in)
    await agent.install(environment=None)
    assert commands[0].endswith("hermes --version")
    assert (len(commands) > 1) == reinstalled


async def test_harbors_version_probe_sees_the_run_home(tmp_path, monkeypatch):
    """Harbor's `setup` runs the version command after `install` with no extra env."""
    agent, _ = _agent(tmp_path, monkeypatch, installed_in="/tmp/hermes")
    await agent.exec_as_agent(None, command=agent.get_version_command())


async def test_install_is_pinned_and_uses_the_run_home(tmp_path, monkeypatch):
    agent, commands = _agent(tmp_path, monkeypatch)
    await agent.install(environment=None)
    install = commands[-1]
    assert f"hermes-agent/v{HERMES_VERSION}/scripts/install.sh" in install
    assert f"--branch v{HERMES_VERSION} " in install
    assert "--hermes-home /tmp/hermes" in install
    assert "export HERMES_HOME=/tmp/hermes &&" in install
    assert "PIP_CONFIG_FILE=/dev/null" in install
    assert install.endswith("hermes --version")
    assert "hermes version" not in install


async def test_a_deployment_pin_installs_that_release(tmp_path, monkeypatch):
    """OPENENV_HARBOR_AGENT_VERSIONS takes numeric pins; hermes-agent tags its releases `v<version>`."""
    monkeypatch.setenv("OPENENV_HARBOR_AGENT_VERSIONS", '{"hermes": "0.22.5"}')
    config = build_trial_config(
        task_dir=tmp_path,
        harness="hermes",
        sandbox="docker",
        intercept_url="http://proxy",
        session_id="sess",
        model="m",
        trial_name="t",
        trials_dir=tmp_path,
    )
    agent, commands = _agent(
        tmp_path, monkeypatch, version=config.agent.kwargs["version"]
    )
    await agent.install(environment=None)
    assert "hermes-agent/v0.22.5/scripts/install.sh" in commands[-1]
    assert "--branch v0.22.5 " in commands[-1]
