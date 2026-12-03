# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The deepseek-harness seam and `InterceptDeepSeekHarness`."""

from __future__ import annotations

import pytest

pytest.importorskip("harbor")

from openenv.harbor import deepseek_harness as dsh, seams  # noqa: E402


@pytest.fixture(autouse=True)
def _no_overrides(monkeypatch):
    for name in (
        "OPENENV_DSH_EFFORT",
        "OPENENV_DSH_CONTEXT_WINDOW",
        "OPENENV_DSH_MAX_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)


def _config(**resolve):
    seam = seams.get("deepseek-harness")
    _, kwargs, agent_env, proc_env = seam.resolve(
        base_url="http://proxy", session="sess", model="m", **resolve
    )
    assert not agent_env and not proc_env, "the key travels in the profile, not the env"
    return kwargs["intercept_config"]


def test_seam_defaults():
    config = _config()
    assert config == {"base_url": "http://proxy", "api_key": "sess", "model": "m"}


def test_agent_defaults_fill_what_the_server_does_not_set(tmp_path):
    agent = dsh.InterceptDeepSeekHarness(
        logs_dir=tmp_path, model_name="m", intercept_config=_config()
    )
    route = agent._patch()[0]["config"]["providers"][dsh.DSH_PROVIDER]
    assert route["reasoning"] == dsh.DEFAULT_EFFORT
    assert route["models"][0]["contextWindow"] == dsh.DEFAULT_CONTEXT_WINDOW
    assert route["models"][0]["maxTokens"] == dsh.DEFAULT_MAX_TOKENS


def test_seam_reads_the_servers_settings(monkeypatch):
    monkeypatch.setenv("OPENENV_DSH_EFFORT", "none")
    monkeypatch.setenv("OPENENV_DSH_CONTEXT_WINDOW", "131072")
    monkeypatch.setenv("OPENENV_DSH_MAX_TOKENS", "16384")
    config = _config()
    assert (config["effort"], config["context_window"], config["max_tokens"]) == (
        "none",
        131072,
        16384,
    )


def test_training_turns_web_fetch_off():
    assert _config(training=True)["web_fetch"] is False
    assert "web_fetch" not in _config()


def test_profile_routes_the_model_to_the_proxy():
    patch = dsh.profile_patch("m", "http://proxy/", "high", 65536, 32768)
    by_id = {entry["id"]: entry["config"] for entry in patch}
    route = by_id["llm-pi-ai"]["providers"][dsh.DSH_PROVIDER]
    assert route["baseURL"] == "http://proxy/v1"
    assert route["apiKeyEnv"] == dsh.DSH_KEY_ENV
    assert route["models"][0]["maxTokens"] == 32768
    assert route["models"][0]["input"] == ["text"]
    assert by_id["agent-default-model"] == {"provider": dsh.DSH_PROVIDER, "model": "m"}
    assert by_id["tool-web"]["search"] is False


def test_compaction_waits_for_the_window():
    # dsh compacts at min(0.8 x window, window - maxTokens - headroomTokens); its default headroom (65536) put that at
    # 32768 of a 131072 window, so it compacted on nearly every step. Headroom 0: only when a full reply no longer fits.
    for window, max_tokens in ((131072, 32768), (65536, 32768)):
        patch = dsh.profile_patch("m", "http://proxy", "high", window, max_tokens)
        by_id = {entry["id"]: entry["config"] for entry in patch}
        assert by_id["compaction-basic"] == {"headroomTokens": 0}


def test_effort_none_is_dsh_off():
    patch = dsh.profile_patch("m", "http://proxy", "none", 65536, 32768)
    route = patch[0]["config"]["providers"][dsh.DSH_PROVIDER]
    assert route["reasoning"] == "off"
    assert route["models"][0]["reasoningEfforts"]["off"] == "none"


def test_refuses_to_run_without_the_route(tmp_path):
    agent = dsh.InterceptDeepSeekHarness(
        logs_dir=tmp_path, model_name="m", intercept_config={"model": "m"}
    )
    with pytest.raises(ValueError, match="base_url"):
        agent._patch()


async def test_install_prefers_the_checked_bundle(tmp_path, monkeypatch):
    commands: list[str] = []

    async def exec_as_agent(self, environment, command, **kwargs):
        commands.append(command)

    async def ensure_system_dependencies(self, environment, packages):
        return None

    monkeypatch.setattr(dsh.InterceptDeepSeekHarness, "exec_as_agent", exec_as_agent)
    monkeypatch.setattr(
        dsh.InterceptDeepSeekHarness,
        "ensure_system_dependencies",
        ensure_system_dependencies,
    )
    agent = dsh.InterceptDeepSeekHarness(logs_dir=tmp_path, model_name="m")
    await agent.install(environment=None)
    (command,) = commands
    assert dsh.DSH_BUNDLE_URL in command and dsh.DSH_BUNDLE_SHA256 in command
    assert f"npm install -g {dsh.DSH_PACKAGE}@{dsh.DSH_VERSION}" in command
