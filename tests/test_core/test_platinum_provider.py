# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for PlatinumProvider.

The provider takes a duck-typed fake client (``_client=``), so these tests run
without network access. Tests that need the real ``platinum`` SDK (its error
types, or the signatures the fake stands in for) skip when it is not installed.
"""

from __future__ import annotations

import inspect
from unittest.mock import MagicMock, patch

import pytest
import requests
from openenv.core.containers.runtime.platinum_provider import PlatinumProvider
from openenv.core.env_client import _required_start_container_parameters

IMAGE = "ghcr.io/openenv/openenv-echo-env:sha-568032f"
HOST = "8000-01kexample.eu-west.sbx.platinum.dev"
URL = f"https://{HOST}/"


class _FakeProcess:
    def __init__(self, argv):
        self.argv = argv
        self.handle = "p_1"
        self.running = True
        self.exit_code = None

    def refresh(self):
        return self


class _FakeProcesses:
    def __init__(self, sandbox):
        self._sandbox = sandbox
        self.started: list[_FakeProcess] = []

    def start(self, argv):
        if self._sandbox.fail_process:
            raise RuntimeError("process start failed")
        proc = _FakeProcess(argv)
        self.started.append(proc)
        return proc


class _FakeSandbox:
    def __init__(self, url):
        self.id = "sbx_1"
        self.url = url
        self.deleted = 0
        self.fail_process = False
        self.process = _FakeProcesses(self)

    def exposed_url(self, port):
        return self.url

    def delete(self):
        self.deleted += 1


class _FakeSandboxes:
    def __init__(self):
        self.created: list[dict] = []
        self.deleted_ids: list[str] = []
        self.url = URL
        self.error: Exception | None = None
        self.last: _FakeSandbox | None = None

    def create(self, **kwargs):
        if self.error is not None:
            raise self.error
        self.created.append(kwargs)
        self.last = _FakeSandbox(self.url)
        return self.last

    def delete(self, sandbox_id):
        self.deleted_ids.append(sandbox_id)


class _FakeClient:
    def __init__(self):
        self.sandboxes = _FakeSandboxes()


@pytest.fixture()
def client():
    return _FakeClient()


@pytest.fixture()
def provider(client):
    return PlatinumProvider(_client=client)


@pytest.fixture(autouse=True)
def _no_sleep():
    with patch("openenv.core.containers.runtime.platinum_provider.time.sleep"):
        yield


class TestStartContainer:
    def test_registry_image_is_built_inline_and_exposed(self, provider, client):
        assert provider.start_container(IMAGE) == URL
        assert client.sandboxes.created == [
            {
                "image": {"base_image": IMAGE},
                "expose": [{"port": 8000, "public": True}],
                "ttl_seconds": 3600,
                "wait_for_running": True,
                "wait_timeout_ms": 600_000,
            }
        ]

    def test_template_source_boots_existing_template(self, provider, client):
        provider.start_container("template:echo-env")
        created = client.sandboxes.created[0]
        assert created["template"] == "echo-env"
        assert "image" not in created

    def test_image_from_constructor(self, client):
        PlatinumProvider(image=IMAGE, _client=client).start_container()
        assert client.sandboxes.created[0]["image"] == {"base_image": IMAGE}

    def test_requires_image(self, provider):
        with pytest.raises(ValueError, match="requires an image"):
            provider.start_container()

    def test_custom_port_is_exposed(self, provider, client):
        provider.start_container(IMAGE, port=7860)
        assert client.sandboxes.created[0]["expose"][0]["port"] == 7860

    def test_env_resources_and_extra_kwargs_are_forwarded(self, client):
        provider = PlatinumProvider(
            env_vars={"A": "1"}, cpu=2, ram_mb=2048, ttl_seconds=600, _client=client
        )
        provider.start_container(IMAGE, region="us-east", allow_internet_access=False)
        created = client.sandboxes.created[0]
        assert created["env"] == {"A": "1"}
        assert created["cpu"] == 2
        assert created["ram_mb"] == 2048
        assert created["ttl_seconds"] == 600
        assert created["region"] == "us-east"
        assert created["allow_internet_access"] is False

    def test_explicit_env_vars_replace_constructor_env(self, client):
        provider = PlatinumProvider(env_vars={"A": "1"}, _client=client)
        provider.start_container(IMAGE, env_vars={"B": "2"})
        assert client.sandboxes.created[0]["env"] == {"B": "2"}

    def test_cmd_replaces_image_command(self, client):
        provider = PlatinumProvider(cmd="python -m server", _client=client)
        provider.start_container(IMAGE)
        assert client.sandboxes.created[0]["image"] == {
            "base_image": IMAGE,
            "entrypoint": "none",
        }
        started = client.sandboxes.last.process.started
        assert [p.argv for p in started] == [["sh", "-c", "python -m server"]]

    def test_cmd_kwarg_overrides_constructor_cmd(self, client):
        provider = PlatinumProvider(cmd="old", _client=client)
        provider.start_container("template:base", cmd="new")
        assert "cmd" not in client.sandboxes.created[0]
        assert client.sandboxes.last.process.started[0].argv == ["sh", "-c", "new"]

    def test_second_start_raises_instead_of_orphaning(self, provider, client):
        provider.start_container(IMAGE)
        with pytest.raises(RuntimeError, match="already has an active sandbox"):
            provider.start_container(IMAGE)
        assert len(client.sandboxes.created) == 1

    def test_plaintext_url_is_refused_and_sandbox_deleted(self, provider, client):
        client.sandboxes.url = f"http://{HOST}/"
        with pytest.raises(RuntimeError, match="HTTPS") as exc_info:
            provider.start_container(IMAGE)
        assert HOST not in str(exc_info.value)
        assert client.sandboxes.last.deleted == 1
        assert provider._sandbox is None

    def test_failed_process_start_deletes_sandbox(self, client):
        provider = PlatinumProvider(cmd="serve", _client=client)
        client.sandboxes.url = URL
        original_create = client.sandboxes.create

        def create(**kwargs):
            sandbox = original_create(**kwargs)
            sandbox.fail_process = True
            return sandbox

        client.sandboxes.create = create
        with pytest.raises(RuntimeError, match="process start failed"):
            provider.start_container(IMAGE)
        assert client.sandboxes.last.deleted == 1

    def test_sandbox_still_booting_at_deadline_is_deleted(self, provider, client):
        platinum = pytest.importorskip("platinum")
        client.sandboxes.error = platinum.PlatinumTimeoutError(
            {"id": "sbx_late", "state": "provisioning"}, "timeout"
        )
        with pytest.raises(platinum.PlatinumTimeoutError):
            provider.start_container(IMAGE)
        assert client.sandboxes.deleted_ids == ["sbx_late"]

    def test_sandbox_that_failed_to_start_is_deleted(self, provider, client):
        platinum = pytest.importorskip("platinum")
        client.sandboxes.error = platinum.PlatinumError(
            0, {"id": "sbx_bad", "state": "failed-start"}, "failed", "terminal_state"
        )
        with pytest.raises(platinum.PlatinumError):
            provider.start_container(IMAGE)
        assert client.sandboxes.deleted_ids == ["sbx_bad"]

    @pytest.mark.parametrize(
        "make_error",
        [
            lambda pt: pt.ValidationError(400, {"code": "floating_tag_rejected"}, "x"),
            # A refusal can name another resource; it is never deleted.
            lambda pt: pt.ConflictError(
                409, {"code": "name_taken", "id": "sbx_2"}, "x"
            ),
        ],
    )
    def test_refused_create_deletes_nothing(self, provider, client, make_error):
        error = make_error(pytest.importorskip("platinum"))
        client.sandboxes.error = error
        with pytest.raises(type(error)):
            provider.start_container(IMAGE)
        assert client.sandboxes.deleted_ids == []


class TestLifecycle:
    def test_stop_deletes_once(self, provider, client):
        provider.start_container(IMAGE)
        sandbox = client.sandboxes.last
        provider.stop_container()
        provider.stop_container()
        assert sandbox.deleted == 1

    def test_restart_after_stop(self, provider, client):
        provider.start_container(IMAGE)
        provider.stop_container()
        provider.start_container(IMAGE)
        assert len(client.sandboxes.created) == 2

    def test_context_manager_deletes_sandbox(self, client):
        with PlatinumProvider(image=IMAGE, _client=client) as provider:
            provider.start_container()
        assert client.sandboxes.last.deleted == 1

    def test_supports_provider_owned_startup(self, provider):
        assert _required_start_container_parameters(provider) == []


class TestWaitForReady:
    def test_polls_health_through_preview_url(self, provider):
        provider.start_container(IMAGE)
        with patch("requests.get", return_value=MagicMock(status_code=200)) as get:
            provider.wait_for_ready(URL, timeout_s=5)
        assert get.call_args.args[0] == (f"https://{HOST}/health")

    def test_exited_server_command_fails_fast(self, client):
        provider = PlatinumProvider(cmd="serve", _client=client)
        provider.start_container(IMAGE)
        proc = client.sandboxes.last.process.started[0]
        proc.running = False
        proc.exit_code = 1
        with patch("requests.get", side_effect=requests.ConnectionError("refused")):
            with pytest.raises(RuntimeError, match="exited with code 1") as exc_info:
                provider.wait_for_ready(URL, timeout_s=60)
        assert HOST not in str(exc_info.value)

    def test_timeout_does_not_leak_url(self, provider):
        provider.start_container(IMAGE)
        with (
            patch("requests.get", side_effect=requests.ConnectionError("refused")),
            patch(
                "openenv.core.containers.runtime.platinum_provider.time.time"
            ) as mock_time,
        ):
            mock_time.side_effect = [0, 1, 100]
            with pytest.raises(TimeoutError) as exc_info:
                provider.wait_for_ready(URL, timeout_s=5)
        assert HOST not in str(exc_info.value)


class TestSdkShape:
    """Pin the real SDK names the fake client stands in for."""

    def test_create_accepts_the_provider_kwargs(self, client):
        platinum = pytest.importorskip("platinum")
        provider = PlatinumProvider(
            cpu=1, ram_mb=1024, env_vars={"A": "1"}, _client=client
        )
        provider.start_container(IMAGE, region="eu-west")
        signature = inspect.signature(platinum.Platinum(token="t").sandboxes.create)
        signature.bind(**client.sandboxes.created[0])

    def test_sandbox_handle_methods(self):
        platinum = pytest.importorskip("platinum")
        sandbox = platinum.Sandbox(platinum.Platinum(token="t"), "sbx_1")
        inspect.signature(sandbox.exposed_url).bind(8000)
        inspect.signature(sandbox.delete).bind()
        inspect.signature(sandbox.process.start).bind(["sh", "-c", "serve"])
        inspect.signature(platinum.Process.refresh).bind(object())
