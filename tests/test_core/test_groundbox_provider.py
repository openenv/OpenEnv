# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for GroundboxProvider. All tests use a fake groundbox SDK."""

from __future__ import annotations

import json
import sys
import types
from unittest.mock import MagicMock, patch

import pytest


class _FakeGroundboxError(Exception):
    def __init__(self, code, message, status, details=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.details = details


_YAML = "spec_version: 1\nname: echo_env\napp: server.app:app\nport: 8000\n"


class _FakeGroundbox:
    """Records calls; answers like the Groundbox API."""

    def __init__(self, api_key=None):
        self.api_key = api_key
        self.created = []
        self.commands = []
        self.deleted = []
        self.create_errors = []
        self.status = "running"
        self.alive = True

    def create_sandbox(self, **kwargs):
        self.created.append(kwargs)
        if self.create_errors:
            raise self.create_errors.pop(0)
        return {"id": "sbx_1", "status": "queued"}

    def wait_for_sandbox(self, sandbox_id, timeout_s=1800.0):
        return {"id": sandbox_id, "status": self.status, "error": "pull failed"}

    def run_command(self, sandbox_id, cmd, timeout_s=None):
        self.commands.append(cmd)
        if "openenv.yaml" in cmd:
            return {"exit_code": 0, "stdout": "/app/env/openenv.yaml\n" + _YAML}
        if cmd.startswith("kill -0"):
            out = "" if self.alive else "Traceback: boom"
            return {"exit_code": 0, "stdout": out}
        return {"exit_code": 0, "stdout": ""}

    def expose_port(self, sandbox_id, port, public=None):
        self.exposed = (port, public)
        return {"url": f"https://slug-{port}.groundbox.page/"}

    def delete_sandbox(self, sandbox_id):
        self.deleted.append(sandbox_id)
        return {}


@pytest.fixture
def fake_sdk(monkeypatch):
    module = types.ModuleType("groundbox")
    module.Groundbox = _FakeGroundbox
    module.GroundboxError = _FakeGroundboxError
    monkeypatch.setitem(sys.modules, "groundbox", module)
    monkeypatch.setenv("GROUNDBOX_API_KEY", "gbx_env")
    return module


@pytest.fixture
def provider_cls(fake_sdk):
    from openenv.core.containers.runtime.groundbox_provider import GroundboxProvider

    return GroundboxProvider


class TestApiKey:
    def test_argument_wins(self, provider_cls):
        assert provider_cls(image="img", api_key="gbx_arg")._client.api_key == "gbx_arg"

    def test_env_var(self, provider_cls):
        assert provider_cls(image="img")._client.api_key == "gbx_env"

    def test_saved_credentials(self, provider_cls, monkeypatch, tmp_path):
        monkeypatch.delenv("GROUNDBOX_API_KEY")
        monkeypatch.setenv("GROUNDBOX_CONFIG_DIR", str(tmp_path))
        (tmp_path / "credentials.json").write_text(json.dumps({"api_key": "gbx_saved"}))
        assert provider_cls(image="img")._client.api_key == "gbx_saved"

    def test_missing_key_says_how_to_sign_in(self, provider_cls, monkeypatch, tmp_path):
        monkeypatch.delenv("GROUNDBOX_API_KEY")
        monkeypatch.setenv("GROUNDBOX_CONFIG_DIR", str(tmp_path))
        with pytest.raises(RuntimeError, match="openenv groundbox login"):
            provider_cls(image="img")

    def test_xdg_config_home(self, fake_sdk, monkeypatch, tmp_path):
        from openenv.core.containers.runtime.groundbox_provider import (
            groundbox_credentials_path,
        )

        monkeypatch.delenv("GROUNDBOX_CONFIG_DIR", raising=False)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        assert (
            groundbox_credentials_path() == tmp_path / "groundbox" / "credentials.json"
        )


class TestStart:
    def test_image_discovers_server_and_exposes_port(self, provider_cls):
        provider = provider_cls(image="registry.hf.space/openenv-echo-env:latest")
        url = provider.start_container()

        assert url == "https://slug-8000.groundbox.page"
        client = provider._client
        assert client.created[0]["image"] == "registry.hf.space/openenv-echo-env:latest"
        assert client.created[0]["timeout_minutes"] == 60
        assert client.created[0]["metadata"] == {"created_by": "openenv"}
        assert (
            "python -m uvicorn server.app:app --host 0.0.0.0 --port 8000"
            in (client.commands[1])
        )
        assert "cd /app/env &&" in client.commands[1]
        assert client.exposed == (8000, True)
        assert provider.sandbox_id == "sbx_1"

    def test_template_and_explicit_cmd(self, provider_cls):
        provider = provider_cls(template="echo", cmd="serve", cpus=4, memory_gb=8)
        provider.start_container(port=9000, env_vars={"A": "1"})

        created = provider._client.created[0]
        assert created["template"] == "echo"
        assert "image" not in created
        assert (created["cpus"], created["memory_gb"], created["env"]) == (
            4,
            8,
            {"A": "1"},
        )
        assert len(provider._client.commands) == 1
        assert "nohup sh -c serve" in provider._client.commands[0]
        assert provider._client.exposed == (9000, True)

    def test_template_prefix_in_start_container(self, provider_cls):
        provider = provider_cls()
        provider.start_container("template:echo:3", cmd="serve")
        assert provider._client.created[0]["template"] == "echo:3"

    def test_requires_a_source(self, provider_cls):
        with pytest.raises(ValueError, match="image or template"):
            provider_cls().start_container()

    def test_image_and_template_conflict(self, provider_cls):
        with pytest.raises(ValueError, match="not both"):
            provider_cls(image="img", template="tpl")

    def test_unknown_kwargs_rejected(self, provider_cls):
        with pytest.raises(ValueError, match="volumes"):
            provider_cls(image="img").start_container(volumes={})

    def test_second_start_refused(self, provider_cls):
        provider = provider_cls(image="img")
        provider.start_container()
        with pytest.raises(RuntimeError, match="already has a sandbox"):
            provider.start_container()

    def test_failed_sandbox_is_deleted(self, provider_cls):
        provider = provider_cls(image="img")
        provider._client.status = "failed"
        with pytest.raises(RuntimeError, match="pull failed"):
            provider.start_container()
        assert provider._client.deleted == ["sbx_1"]
        assert provider.sandbox_id is None

    def test_missing_openenv_yaml(self, provider_cls):
        provider = provider_cls(image="img")
        provider._client.run_command = MagicMock(
            return_value={"exit_code": 1, "stdout": "\n"}
        )
        with pytest.raises(ValueError, match="cmd="):
            provider.start_container()
        assert provider.sandbox_id is None

    def test_retries_while_rate_limited(self, provider_cls):
        provider = provider_cls(image="img")
        provider._client.create_errors = [
            _FakeGroundboxError("concurrency_limit", "Too many", 429)
        ]
        with patch("time.sleep") as sleep:
            provider.start_container()
        sleep.assert_called_once_with(5)
        assert len(provider._client.created) == 2

    @pytest.mark.parametrize(
        ("code", "details", "match"),
        [
            ("trial_credit_exhausted", None, "free credit is used up"),
            (
                "trial_limit",
                {"limit": "sandbox_lifetime", "max_sandbox_minutes": 60},
                "at most 60 minutes",
            ),
            ("trial_limit", {"limit": "sandbox_size"}, "smaller cpus/memory_gb"),
        ],
    )
    def test_trial_refusals_are_readable(self, provider_cls, code, details, match):
        provider = provider_cls(image="img")
        provider._client.create_errors = [
            _FakeGroundboxError(code, "refused", 402, details)
        ]
        with pytest.raises(RuntimeError, match=match):
            provider.start_container()


class TestStopAndReady:
    def test_stop_deletes_once(self, provider_cls):
        provider = provider_cls(image="img")
        provider.start_container()
        provider.stop_container()
        provider.stop_container()
        assert provider._client.deleted == ["sbx_1"]

    def test_ready_when_health_answers(self, provider_cls):
        provider = provider_cls(image="img")
        provider.start_container()
        ok = MagicMock(status_code=200)
        with patch("requests.get", return_value=ok) as get:
            provider.wait_for_ready("https://slug-8000.groundbox.page")
        get.assert_called_once_with(
            "https://slug-8000.groundbox.page/health", timeout=5.0
        )

    def test_dead_server_raises_with_log(self, provider_cls):
        provider = provider_cls(image="img")
        provider.start_container()
        provider._client.alive = False
        with patch("requests.get", return_value=MagicMock(status_code=502)):
            with pytest.raises(RuntimeError, match="Traceback: boom"):
                provider.wait_for_ready("https://x", timeout_s=5)

    def test_times_out(self, provider_cls):
        provider = provider_cls(image="img")
        provider.start_container()
        with (
            patch("requests.get", return_value=MagicMock(status_code=502)),
            patch("time.sleep"),
            patch("time.time", side_effect=[0, 0, 10]),
        ):
            with pytest.raises(TimeoutError):
                provider.wait_for_ready("https://x", timeout_s=5)
