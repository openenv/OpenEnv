# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for DaytonaProvider. All tests except ``TestRealSdkContract`` fake the daytona SDK."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import multiprocessing
import os
import pathlib
import sys
import threading
import time
import types
import typing
from unittest.mock import MagicMock, patch

import pytest
from openenv.core.containers.runtime import daytona_provider as daytona_provider_mod
from openenv.core.containers.runtime.daytona_provider import (
    _build_context_lock_path,
    _locked_build_context,
    DaytonaProvider,
)

# The real SDK, captured before any test swaps in the fake below.
try:
    import daytona as _real_daytona
    from daytona import v2 as _real_v2
except ImportError:
    _real_daytona = None
    _real_v2 = None


# ---------------------------------------------------------------------------
# Fake daytona SDK (so tests run without ``pip install daytona``).
# Each fake method takes a subset of the real v2 method's parameters, so a
# provider call that the real SDK would reject fails here with TypeError.
# TestRealSdkContract checks the fakes against the installed SDK.
# ---------------------------------------------------------------------------
SIGNED_URL = "https://8000-signed-tok.proxy.daytona.works"


def _refuse_event_loop():
    """Fail inside a running event loop, as the real synchronous client does."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise AssertionError("the synchronous client was called from an event loop")


@dataclasses.dataclass
class _FakeImage:
    id: str
    status: str = "ready"
    error: str | None = None


@dataclasses.dataclass
class _FakeProcessResult:
    stdout: str
    stderr: str = ""
    exit_code: int | None = 0
    reason: str = "exited"


@dataclasses.dataclass
class _FakeWaitResult:
    reason: str
    exit_code: int | None = None


@dataclasses.dataclass
class _FakeProcessInfo:
    state: str
    exit_code: int | None = None


@dataclasses.dataclass
class _FakeLogFrame:
    data: str


@dataclasses.dataclass
class _FakeLogPage:
    items: tuple


@dataclasses.dataclass
class _FakeSignedPreviewLink:
    url: str
    token: str


def _default_exec(command):
    """Answer the openenv.yaml discovery commands with the modern layout."""
    if "test -f /app/env/openenv.yaml" in command:
        return "found\n"
    if command.startswith("cat /app/env/openenv.yaml"):
        return "spec_version: 1\nname: test\napp: server.app:app\nport: 8000\n"
    return ""


class _FakeProcessHandle:
    def __init__(self, process_id, service):
        self.id = process_id
        self._service = service

    def wait(self, *, timeout=None):
        waits = self._service.wait_calls
        waits.append((self.id, timeout))
        exits_after = self._service.entrypoint_exits_after
        running = exits_after is None or len(waits) <= exits_after
        return _FakeWaitResult(reason="timed_out" if running else "exited")

    def logs(self, *, cursor=None, limit=None, encoding="text"):
        frames = self._service.logs.get(self.id, [])
        return _FakeLogPage(items=tuple(_FakeLogFrame(data=d) for d in frames))


class _FakeProcessService:
    def __init__(self):
        self.started = []
        self.wait_calls = []
        # Waits that time out before the image CMD exits; None: it never does.
        self.entrypoint_exits_after = 0
        self.states = {}
        self.logs = {}

    def start(self, command=None, *, cwd=None, env=None):
        self.started.append(command)
        return _FakeProcessHandle(f"proc_{len(self.started)}", self)

    def connect(self, process, /):
        return _FakeProcessHandle(process, self)

    def get(self, process_id, /):
        _refuse_event_loop()
        return _FakeProcessInfo(state=self.states.get(process_id, "running"))


class _FakePortsService:
    def __init__(self):
        self.url = SIGNED_URL
        self.signed_calls = []
        self.exposed = []
        # Checks that find port 8000 free before it is taken; None: it stays free.
        self.taken_after = None
        self.checked = []

    def is_in_use(self, port, /):
        self.checked.append(port)
        return self.taken_after is not None and len(self.checked) > self.taken_after

    def signed_preview_link(self, port, /, *, expires_in_seconds=None):
        _refuse_event_loop()
        self.signed_calls.append((port, expires_in_seconds))
        return _FakeSignedPreviewLink(url=self.url, token="signed-tok")

    def expose(self, port, /, *, public=False):
        self.exposed.append((port, public))


class _FakeSandbox:
    def __init__(self):
        self.id = "sbx_fake"
        self.state = "started"
        self.process = _FakeProcessService()
        self.ports = _FakePortsService()
        self.exec_fn = _default_exec
        self.exec_calls = []
        self.deleted = False

    def exec(self, command=None, *, cwd=None, env=None, execution_timeout=None):
        self.exec_calls.append(command)
        return _FakeProcessResult(stdout=self.exec_fn(command))

    def delete(self, *, timeout=60):
        _refuse_event_loop()
        self.deleted = True


class _FakeImagesService:
    def __init__(self):
        self.calls = []
        self.build_status = "ready"

    def pull(
        self,
        image,
        /,
        *,
        region=None,
        timeout=None,
        create_timeout_seconds=None,
    ):
        options = {
            "region": region,
            "timeout": timeout,
            "create_timeout_seconds": create_timeout_seconds,
        }
        self.calls.append(("pull", image, options))
        return _FakeImage(id="img_pulled")

    def build_from_context(
        self,
        context,
        /,
        *,
        dockerfile="Dockerfile",
        region=None,
        create_timeout_seconds=None,
    ):
        options = {
            "dockerfile": dockerfile,
            "region": region,
            "create_timeout_seconds": create_timeout_seconds,
        }
        self.calls.append(("build", context, options))
        # Captured at call time: the provider removes the file afterwards.
        context_path = pathlib.Path(context)
        self.uploaded_dockerfile = (context_path / dockerfile).read_text()
        ignore_path = context_path / f"{dockerfile}.dockerignore"
        self.uploaded_dockerignore = (
            ignore_path.read_text() if ignore_path.is_file() else None
        )
        root_ignore = context_path / ".dockerignore"
        self.uploaded_root_dockerignore = (
            root_ignore.read_text() if root_ignore.is_file() else None
        )
        return _FakeImage(id="img_built", status="building")

    def follow_build_logs(self, image_id, /, *, on_logs, timeout=None):
        self.calls.append(("follow", image_id, {"timeout": timeout}))
        on_logs("#1 [1/2] FROM python:3.11\n")

    def get(self, image_id, /, *, wait=None, timeout=None):
        self.calls.append(("get", image_id, {"wait": wait, "timeout": timeout}))
        error = None if self.build_status == "ready" else "step 2 failed"
        return _FakeImage(id=image_id, status=self.build_status, error=error)


class _FakeV2Client:
    def __init__(self, config):
        self.config = config
        self.images = _FakeImagesService()
        self.sandbox = _FakeSandbox()
        self.create_calls = []
        self.create_error = None
        self.deleted = []

    def create(
        self,
        image=None,
        /,
        *,
        name=None,
        env=None,
        labels=None,
        resources=None,
        lifecycle_policy=None,
        region=None,
        wait_seconds=60,
        create_timeout_seconds=None,
    ):
        _refuse_event_loop()
        call = dict(locals())
        del call["self"]
        self.create_calls.append(call)
        if self.create_error is not None:
            raise self.create_error
        return self.sandbox

    def delete(self, sandbox, /, *, timeout=60):
        self.deleted.append(sandbox)


class _FakeConfig:
    def __init__(self, *, api_key=None):
        self.api_key = api_key


class _FakeDaytona:
    def __init__(self, config=None):
        self._v2 = _FakeV2Client(config)

    @property
    def v2(self):
        return self._v2


@dataclasses.dataclass
class _FakeResources:
    cpu: float | None = None
    memory_mib: int | None = None


_fake_daytona = types.ModuleType("daytona")
_fake_daytona.Daytona = _FakeDaytona
_fake_daytona.DaytonaConfig = _FakeConfig

# start_container imports these error types. Tests that raise them use the real ones.
_fake_v2 = types.ModuleType("daytona.v2")
for _error in ("ImageNotFoundError", "SandboxTerminalStateError"):
    setattr(
        _fake_v2,
        _error,
        getattr(_real_v2, _error) if _real_v2 else type(_error, (Exception,), {}),
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _install_fake_daytona(monkeypatch):
    monkeypatch.setitem(sys.modules, "daytona", _fake_daytona)
    monkeypatch.setitem(sys.modules, "daytona.v2", _fake_v2)


@pytest.fixture()
def provider():
    """Return a DaytonaProvider with default settings."""
    return DaytonaProvider(api_key="test-key")


@pytest.fixture()
def public_provider():
    """Return a DaytonaProvider with public=True."""
    return DaytonaProvider(api_key="test-key", public=True)


@pytest.fixture(autouse=True)
def _fast_provider_sleep():
    """Avoid real sleeps in DaytonaProvider (start_container and wait_for_ready)."""
    with patch("openenv.core.containers.runtime.daytona_provider.time.sleep"):
        yield


@pytest.fixture(autouse=True)
def _clean_dockerfile_registry():
    """Clear the Dockerfile registry between tests."""
    DaytonaProvider._dockerfile_registry.clear()
    yield
    DaytonaProvider._dockerfile_registry.clear()


def _create_call(provider) -> dict:
    """Return the kwargs of the single v2 create() call."""
    assert len(provider._daytona.create_calls) == 1
    return provider._daytona.create_calls[0]


def _assert_started_with_fragment(provider, expected_fragment: str) -> str:
    """Assert process.start was called with a command containing a fragment."""
    commands = provider._daytona.sandbox.process.started
    assert any(expected_fragment in cmd for cmd in commands), (
        f"Expected process.start command containing: {expected_fragment!r}\n"
        f"Observed commands: {commands}"
    )
    return next(cmd for cmd in commands if expected_fragment in cmd)


# ---------------------------------------------------------------------------
# Tests: start_container — image string parsing
# ---------------------------------------------------------------------------
class TestStartContainer:
    def test_registry_image_is_pulled_then_created(self, provider):
        """A registry reference is imported with images.pull and created by id."""
        url = provider.start_container("echo-env:latest")
        assert url.startswith("https://")
        assert provider._daytona.images.calls[0][:2] == ("pull", "echo-env:latest")
        assert _create_call(provider)["image"] == "img_pulled"

    def test_snapshot_prefix_creates_from_image_name(self, provider):
        """'snapshot:<name>' creates from the project image of that name."""
        url = provider.start_container("snapshot:my-snap")
        assert url.startswith("https://")
        assert provider._daytona.images.calls == []
        assert _create_call(provider)["image"] == "my-snap"

    def test_signed_preview_link_requested(self, provider):
        """start_container requests a 24h signed preview link for port 8000."""
        provider.start_container("echo-env:latest")
        assert provider._daytona.sandbox.ports.signed_calls == [(8000, 86400)]

    def test_returns_signed_preview_url(self, provider):
        """start_container returns the signed preview URL."""
        url = provider.start_container("echo-env:latest")
        assert url == SIGNED_URL

    def test_constructor_image_used_when_start_omits_image(self):
        """A provider-owned image lets the outer client call start_container()."""
        provider = DaytonaProvider(
            api_key="test-key",
            image="constructor-env:latest",
            env_vars={"DEBUG": "1"},
        )
        url = provider.start_container()
        assert url.startswith("https://")
        assert provider._daytona.images.calls[0][1] == "constructor-env:latest"
        assert _create_call(provider)["env"] == {"DEBUG": "1"}

    def test_start_image_overrides_constructor_image(self):
        """Explicit start_container image takes precedence."""
        provider = DaytonaProvider(api_key="test-key", image="constructor-env:latest")
        provider.start_container("explicit-env:latest")
        assert provider._daytona.images.calls[0][1] == "explicit-env:latest"

    def test_requires_image_from_constructor_or_start(self, provider):
        with pytest.raises(ValueError, match="requires an image"):
            provider.start_container()

    def test_extra_kwargs_forwarded_to_create(self, provider):
        provider.start_container("echo-env:latest", labels={"team": "rl"})
        assert _create_call(provider)["labels"] == {"team": "rl"}

    def test_target_sets_region(self):
        """target selects the region of the sandbox and its image."""
        p = DaytonaProvider(api_key="k", target="eu")
        p.start_container("echo-env:latest")
        assert p._daytona.images.calls[0][2]["region"] == "eu"
        assert _create_call(p)["region"] == "eu"


# ---------------------------------------------------------------------------
# Tests: create_timeout and Daytona's capacity queue
# ---------------------------------------------------------------------------
class TestCreateTimeout:
    def test_bounds_the_pull_and_the_sandbox(self):
        """create_timeout limits Daytona's queue as well as the client's wait."""
        p = DaytonaProvider(api_key="k", create_timeout=600)
        p.start_container("echo-env:latest")
        options = p._daytona.images.calls[0][2]
        assert options["timeout"] == options["create_timeout_seconds"] == 600
        assert _create_call(p)["create_timeout_seconds"] == 600

    def test_bounds_the_image_build(self, tmp_path):
        p = DaytonaProvider(api_key="k", create_timeout=600)
        p.start_container(_dockerfile_image(tmp_path), cmd="python serve.py")
        assert p._daytona.images.calls[0][2]["create_timeout_seconds"] == 600

    def test_client_outwaits_the_daytona_deadline(self, provider):
        """Daytona's own error reaches the caller only if the client waits longer."""
        provider.start_container("echo-env:latest")
        call = _create_call(provider)
        assert call["wait_seconds"] > call["create_timeout_seconds"] == 300

    def test_queued_sandbox_raises_and_is_deleted(self, provider):
        """create() returns the handle of a sandbox that is still waiting."""
        sandbox = provider._daytona.sandbox
        sandbox.state = "queued"
        with pytest.raises(RuntimeError, match=r"within 300 s \(state: queued\)"):
            provider.start_container("echo-env:latest")
        assert sandbox.deleted
        assert provider._sandbox is None

    def test_failed_cleanup_keeps_the_start_error(self, provider):
        sandbox = provider._daytona.sandbox
        sandbox.state = "queued"
        sandbox.delete = MagicMock(side_effect=ConnectionError("API unreachable"))
        with pytest.raises(RuntimeError, match="did not start"):
            provider.start_container("echo-env:latest")
        sandbox.delete.assert_called_once()


@pytest.mark.skipif(_real_v2 is None, reason="daytona SDK is not installed")
class TestCreateErrors:
    """What create() raises, with the real SDK's error types."""

    @staticmethod
    def _queue_timeout():
        return _real_v2.QueueTimeoutError(
            "sbx_queued",
            "error",
            raw_state="failed",
            reason="queue_timed_out",
            operation="create",
        )

    def test_queue_timeout_surfaces_and_is_not_retried(self, provider):
        error = provider._daytona.create_error = self._queue_timeout()
        with pytest.raises(_real_v2.QueueTimeoutError, match="timed out in the queue"):
            provider.start_container("echo-env:latest")
        assert len(provider._daytona.create_calls) == 1
        assert provider._daytona.deleted == [error.sandbox_id]
        assert provider._sandbox is None

    def test_boot_timeout_surfaces_and_deletes_the_sandbox(self, provider):
        provider._daytona.create_error = _real_v2.SandboxTerminalStateError(
            "sbx_slow", "error", reason="boot_timed_out", operation="create"
        )
        with pytest.raises(
            _real_v2.SandboxTerminalStateError, match="boot_timed_out"
        ) as exc_info:
            provider.start_container("echo-env:latest")
        assert not isinstance(exc_info.value, _real_v2.QueueTimeoutError)
        assert provider._daytona.deleted == ["sbx_slow"]

    def test_failed_cleanup_keeps_the_queue_timeout(self, provider):
        provider._daytona.create_error = self._queue_timeout()
        provider._daytona.delete = MagicMock(
            side_effect=_real_v2.RequestTimeoutError("delete timed out")
        )
        with pytest.raises(_real_v2.QueueTimeoutError):
            provider.start_container("echo-env:latest")
        provider._daytona.delete.assert_called_once_with("sbx_queued")

    def test_unknown_snapshot_name_says_what_to_do(self, provider):
        """v2 lists a snapshot copied from v0 as ready, but starting it answers 404."""
        error = provider._daytona.create_error = _real_v2.ImageNotFoundError(
            "image 'my-snap' not found", status_code=404, code="IMAGE_NOT_FOUND"
        )
        with pytest.raises(ValueError, match="pulled or built on v2") as exc_info:
            provider.start_container("snapshot:my-snap")
        assert "'my-snap'" in str(exc_info.value)
        assert exc_info.value.__cause__ is error

    def test_other_missing_images_keep_the_sdk_error(self, provider):
        provider._daytona.create_error = _real_v2.ImageNotFoundError(
            "image 'img_pulled' not found", status_code=404, code="IMAGE_NOT_FOUND"
        )
        with pytest.raises(_real_v2.ImageNotFoundError):
            provider.start_container("echo-env:latest")

    def test_limit_exceeded_is_not_retried(self, provider):
        """A refused create made no sandbox, so there is nothing to delete."""
        provider._daytona.create_error = _real_v2.LimitExceededError(
            "running quota reached", status_code=429, code="LIMIT_EXCEEDED"
        )
        with pytest.raises(_real_v2.LimitExceededError):
            provider.start_container("echo-env:latest")
        assert len(provider._daytona.create_calls) == 1
        assert provider._daytona.deleted == []


# ---------------------------------------------------------------------------
# Tests: port validation
# ---------------------------------------------------------------------------
class TestPortValidation:
    def test_port_none_accepted(self, provider):
        """port=None is fine (default)."""
        url = provider.start_container("echo-env:latest", port=None)
        assert url is not None

    def test_port_8000_accepted(self, provider):
        """port=8000 is explicitly accepted."""
        url = provider.start_container("echo-env:latest", port=8000)
        assert url is not None

    def test_other_port_raises(self, provider):
        """Any port other than None/8000 raises ValueError."""
        with pytest.raises(ValueError, match="only supports port 8000"):
            provider.start_container("echo-env:latest", port=3000)


# ---------------------------------------------------------------------------
# Tests: env_vars forwarding
# ---------------------------------------------------------------------------
class TestEnvVars:
    def test_env_vars_passed_through(self, provider):
        """env_vars are forwarded as the v2 create env."""
        provider.start_container(
            "echo-env:latest", env_vars={"DEBUG": "1", "FOO": "bar"}
        )
        assert _create_call(provider)["env"] == {"DEBUG": "1", "FOO": "bar"}

    def test_no_env_vars(self, provider):
        provider.start_container("echo-env:latest")
        assert _create_call(provider)["env"] is None


# ---------------------------------------------------------------------------
# Tests: public flag
# ---------------------------------------------------------------------------
class TestPublicFlag:
    def test_public_true_exposes_port(self, public_provider):
        """public=True makes port 8000 public."""
        public_provider.start_container("echo-env:latest")
        assert public_provider._daytona.sandbox.ports.exposed == [(8000, True)]

    def test_public_false_by_default(self, provider):
        provider.start_container("echo-env:latest")
        assert provider._daytona.sandbox.ports.exposed == []


# ---------------------------------------------------------------------------
# Tests: lifecycle policy (auto_stop_interval, max_lifetime_seconds)
# ---------------------------------------------------------------------------
class TestLifecyclePolicy:
    def test_default_policy(self, provider):
        """Defaults: deleted after 15 idle minutes or 24 hours."""
        provider.start_container("echo-env:latest")
        assert _create_call(provider)["lifecycle_policy"] == {
            "timeout_seconds": 86400,
            "on_timeout": "delete",
            "idle_expiry_seconds": 900,
            "on_idle_timeout": "delete",
        }

    def test_auto_stop_interval_in_minutes(self):
        p = DaytonaProvider(api_key="k", auto_stop_interval=30)
        p.start_container("echo-env:latest")
        assert _create_call(p)["lifecycle_policy"]["idle_expiry_seconds"] == 1800

    def test_zero_auto_stop_disables_idle_timeout(self):
        p = DaytonaProvider(api_key="k", auto_stop_interval=0)
        p.start_container("echo-env:latest")
        assert _create_call(p)["lifecycle_policy"] == {
            "timeout_seconds": 86400,
            "on_timeout": "delete",
            "idle_expiry_seconds": -1,
        }

    def test_max_lifetime_seconds(self):
        p = DaytonaProvider(api_key="k", max_lifetime_seconds=3600)
        p.start_container("echo-env:latest")
        assert _create_call(p)["lifecycle_policy"]["timeout_seconds"] == 3600


# ---------------------------------------------------------------------------
# Tests: stop_container
# ---------------------------------------------------------------------------
class TestStopContainer:
    def test_delete_called(self, provider):
        """stop_container deletes the sandbox."""
        provider.start_container("echo-env:latest")
        sandbox = provider._sandbox
        provider.stop_container()
        assert sandbox.deleted

    def test_stop_clears_state(self, provider):
        """After stop, internal state is cleared."""
        provider.start_container("echo-env:latest")
        provider.stop_container()
        assert provider._sandbox is None
        assert provider._server_process is None
        assert provider._preview_url is None

    def test_stop_noop_when_no_sandbox(self, provider):
        """stop_container is a no-op if no sandbox was started."""
        provider.stop_container()  # Should not raise


# ---------------------------------------------------------------------------
# Tests: use from inside an event loop (EnvClient, notebooks)
# ---------------------------------------------------------------------------
class TestInsideEventLoop:
    def test_whole_lifecycle(self, provider):
        """EnvClient calls its provider from its own event loop."""
        sandbox = provider._daytona.sandbox
        unhealthy, healthy = MagicMock(status_code=503), MagicMock(status_code=200)

        async def main():
            url = provider.start_container("echo-env:latest")
            with patch("requests.get", side_effect=[unhealthy, healthy]):
                provider.wait_for_ready(url)
            assert provider.refresh_preview_url() == url
            provider.stop_container()

        asyncio.run(main())
        assert sandbox.deleted
        assert provider._sandbox is None

    def test_errors_reach_the_caller(self, provider):
        async def main():
            provider.start_container("echo-env:latest", port=3000)

        with pytest.raises(ValueError, match="only supports port 8000"):
            asyncio.run(main())

    def test_plain_callers_stay_on_their_thread(self, provider):
        """Without an event loop no thread is involved, so Ctrl-C works as usual."""
        threads = []
        provider._daytona.sandbox.delete = lambda: threads.append(
            threading.current_thread()
        )
        provider.start_container("echo-env:latest")
        provider.stop_container()
        assert threads == [threading.current_thread()]


# ---------------------------------------------------------------------------
# Tests: refresh_preview_url
# ---------------------------------------------------------------------------
class TestRefreshPreviewUrl:
    def test_returns_new_signed_url(self, provider):
        """refresh_preview_url returns a fresh signed URL."""
        provider.start_container("echo-env:latest")
        ports = provider._sandbox.ports
        ports.url = "https://8000-refreshed.proxy.daytona.works"
        url = provider.refresh_preview_url()
        assert url == "https://8000-refreshed.proxy.daytona.works"
        assert ports.signed_calls[-1] == (8000, 86400)

    def test_updates_internal_state(self, provider):
        """refresh_preview_url updates _preview_url."""
        provider.start_container("echo-env:latest")
        provider._sandbox.ports.url = "https://8000-refreshed.proxy.daytona.works"
        provider.refresh_preview_url()
        assert provider._preview_url == "https://8000-refreshed.proxy.daytona.works"

    def test_no_sandbox_raises(self, provider):
        """refresh_preview_url raises RuntimeError if no sandbox is active."""
        with pytest.raises(RuntimeError, match="No active sandbox"):
            provider.refresh_preview_url()


# ---------------------------------------------------------------------------
# Tests: wait_for_ready
# ---------------------------------------------------------------------------
class TestWaitForReady:
    def test_health_polling(self, provider):
        """wait_for_ready polls /health until 200."""
        provider.start_container("echo-env:latest")
        url = provider._preview_url

        mock_response = MagicMock()
        mock_response.status_code = 200

        with patch("requests.get", return_value=mock_response) as mock_get:
            provider.wait_for_ready(url)
            mock_get.assert_called()
            assert f"{url}/health" == mock_get.call_args.args[0]

    def test_timeout_raises(self, provider):
        """wait_for_ready raises TimeoutError if health never returns 200."""
        provider.start_container("echo-env:latest")
        url = provider._preview_url

        import requests

        with patch("requests.get", side_effect=requests.ConnectionError("nope")):
            with pytest.raises(TimeoutError, match="did not become ready"):
                provider.wait_for_ready(url, timeout_s=0.1)


# ---------------------------------------------------------------------------
# Tests: API key from env var
# ---------------------------------------------------------------------------
class TestApiKeyFromEnv:
    def test_fallback_to_env_var(self):
        """When no api_key is passed, falls back to DAYTONA_API_KEY."""
        with patch.dict(os.environ, {"DAYTONA_API_KEY": "env-key-123"}):
            p = DaytonaProvider()
            assert p._daytona.config.api_key == "env-key-123"

    def test_explicit_key_overrides_env(self):
        """Explicit api_key takes precedence over env var."""
        with patch.dict(os.environ, {"DAYTONA_API_KEY": "env-key"}):
            p = DaytonaProvider(api_key="explicit-key")
            assert p._daytona.config.api_key == "explicit-key"


# ---------------------------------------------------------------------------
# Tests: resources forwarding
# ---------------------------------------------------------------------------
class TestResources:
    def test_resources_passed_to_create(self):
        resources = _FakeResources(cpu=4, memory_mib=8192)
        p = DaytonaProvider(api_key="k", resources=resources)
        p.start_container("echo-env:latest")
        assert _create_call(p)["resources"] is resources

    def test_resources_passed_for_snapshot(self):
        """v2 sizes sandboxes created from any image, snapshots included."""
        resources = _FakeResources(cpu=4, memory_mib=8192)
        p = DaytonaProvider(api_key="k", resources=resources)
        p.start_container("snapshot:my-snap")
        assert _create_call(p)["resources"] is resources


# ---------------------------------------------------------------------------
# Tests: _discover_server_cmd
# ---------------------------------------------------------------------------
class TestDiscoverServerCmd:
    def test_modern_layout_discovered(self):
        """openenv.yaml found at /app/env/ on the fast path."""
        p = DaytonaProvider(api_key="k")
        p.start_container("echo-env:latest")
        _assert_started_with_fragment(
            p, "cd /app/env && python -m uvicorn server.app:app"
        )

    def test_fallback_find(self):
        """Fast path misses, find locates openenv.yaml in old layout."""
        p = DaytonaProvider(api_key="k")

        def _exec(cmd):
            if cmd.startswith("find /app"):
                return "/app/envs/atari_env/openenv.yaml\n"
            if cmd.startswith("cat /app/envs/atari_env/openenv.yaml"):
                return "spec_version: 1\napp: server.app:app\n"
            return ""

        p._daytona.sandbox.exec_fn = _exec
        p.start_container("some-image:latest")
        _assert_started_with_fragment(
            p, "cd /app/envs/atari_env && python -m uvicorn server.app:app"
        )

    def test_no_yaml_raises(self):
        """No openenv.yaml anywhere raises ValueError."""
        p = DaytonaProvider(api_key="k")
        p._daytona.sandbox.exec_fn = lambda cmd: ""
        with pytest.raises(ValueError, match="Could not find openenv.yaml"):
            p.start_container("no-yaml-image:latest")

    def test_yaml_without_app_field_raises(self):
        """openenv.yaml found but no app key raises ValueError."""
        p = DaytonaProvider(api_key="k")

        def _exec(cmd):
            if "test -f /app/env/openenv.yaml" in cmd:
                return "found\n"
            if cmd.startswith("cat /app/env/openenv.yaml"):
                return "spec_version: 1\nname: test\nport: 8000\n"
            return ""

        p._daytona.sandbox.exec_fn = _exec
        with pytest.raises(ValueError, match="does not contain an 'app' field"):
            p.start_container("bad-yaml-image:latest")


# ---------------------------------------------------------------------------
# Tests: _parse_app_field
# ---------------------------------------------------------------------------
class TestParseAppField:
    def test_standard_format(self):
        content = "spec_version: 1\napp: server.app:app\nport: 8000\n"
        assert DaytonaProvider._parse_app_field(content) == "server.app:app"

    def test_double_quoted_value(self):
        content = 'app: "server.app:app"\n'
        assert DaytonaProvider._parse_app_field(content) == "server.app:app"

    def test_single_quoted_value(self):
        content = "app: 'server.app:app'\n"
        assert DaytonaProvider._parse_app_field(content) == "server.app:app"

    def test_missing_field(self):
        content = "spec_version: 1\nname: test\nport: 8000\n"
        assert DaytonaProvider._parse_app_field(content) is None

    def test_empty_value(self):
        content = "app:\n"
        assert DaytonaProvider._parse_app_field(content) is None

    def test_inline_comment_stripped(self):
        content = "app: server.app:app  # the ASGI app\n"
        assert DaytonaProvider._parse_app_field(content) == "server.app:app"

    def test_inline_comment_only_returns_none(self):
        content = "app: # comment only\n"
        assert DaytonaProvider._parse_app_field(content) is None

    def test_quoted_value_with_inline_comment(self):
        content = 'app: "server.app:app"  # comment\n'
        assert DaytonaProvider._parse_app_field(content) == "server.app:app"

    def test_nested_app_key_ignored(self):
        content = "server:\n  app: nested\napp: top_level\n"
        assert DaytonaProvider._parse_app_field(content) == "top_level"

    def test_nested_app_key_only_returns_none(self):
        content = "server:\n  app: nested\n"
        assert DaytonaProvider._parse_app_field(content) is None


# ---------------------------------------------------------------------------
# Tests: _parse_dockerfile_cmd
# ---------------------------------------------------------------------------
class TestParseDockerfileCmd:
    def test_shell_form(self):
        content = "FROM python:3.11\nCMD uvicorn app:app\n"
        assert DaytonaProvider._parse_dockerfile_cmd(content) == "uvicorn app:app"

    def test_exec_form(self):
        content = 'FROM python:3.11\nCMD ["uvicorn", "app:app", "--port", "8000"]\n'
        assert (
            DaytonaProvider._parse_dockerfile_cmd(content)
            == "uvicorn app:app --port 8000"
        )

    def test_last_cmd_wins(self):
        content = "FROM python:3.11\nCMD first\nCMD second\n"
        assert DaytonaProvider._parse_dockerfile_cmd(content) == "second"

    def test_comment_ignored(self):
        content = "FROM python:3.11\n# CMD fake\nCMD real\n"
        assert DaytonaProvider._parse_dockerfile_cmd(content) == "real"

    def test_no_cmd_returns_none(self):
        content = "FROM python:3.11\nRUN pip install flask\n"
        assert DaytonaProvider._parse_dockerfile_cmd(content) is None

    def test_case_insensitive(self):
        content = "FROM python:3.11\ncmd uvicorn app:app\n"
        assert DaytonaProvider._parse_dockerfile_cmd(content) == "uvicorn app:app"

    def test_exec_form_invalid_json(self):
        content = "FROM python:3.11\nCMD [not valid json\n"
        assert DaytonaProvider._parse_dockerfile_cmd(content) == "[not valid json"

    def test_empty_cmd(self):
        content = "FROM python:3.11\nCMD \n"
        assert DaytonaProvider._parse_dockerfile_cmd(content) is None


# ---------------------------------------------------------------------------
# Tests: strip_buildkit_syntax
# ---------------------------------------------------------------------------
class TestStripBuildkitSyntax:
    def test_strips_single_mount(self):
        """A single --mount=... flag is removed from a RUN line."""
        line = "RUN --mount=type=cache,target=/root/.cache/uv uv sync"
        result = DaytonaProvider.strip_buildkit_syntax(line)
        assert result == "RUN uv sync"

    def test_strips_multiple_mounts(self):
        """Multiple --mount flags on one RUN line are all removed."""
        line = "RUN --mount=type=cache,target=/a --mount=type=bind,src=/b pip install"
        result = DaytonaProvider.strip_buildkit_syntax(line)
        assert result == "RUN pip install"

    def test_preserves_run_without_mount(self):
        """A RUN line without --mount is returned unchanged."""
        line = "RUN apt-get update"
        assert DaytonaProvider.strip_buildkit_syntax(line) == line

    def test_preserves_non_run_lines(self):
        """Non-RUN lines (FROM, COPY, etc.) are untouched."""
        content = "FROM python:3.11\nCOPY . /app"
        assert DaytonaProvider.strip_buildkit_syntax(content) == content

    def test_multiline_mount_continuation(self):
        """--mount on a continuation line after RUN is stripped."""
        content = (
            "FROM python:3.12-slim\n"
            "RUN --mount=type=cache,target=/root/.cache/pip \\\n"
            "    pip install requests\n"
        )
        result = DaytonaProvider.strip_buildkit_syntax(content)
        assert "--mount=" not in result
        assert "pip install requests" in result

    def test_multi_mount_across_continuations(self):
        """Multiple --mount flags on separate continuation lines are all stripped."""
        content = (
            "FROM python:3.12-slim\n"
            "RUN --mount=type=cache,target=/root/.cache/pip \\\n"
            "    --mount=type=bind,source=req.txt,target=/tmp/req.txt \\\n"
            "    pip install -r /tmp/req.txt\n"
        )
        result = DaytonaProvider.strip_buildkit_syntax(content)
        assert "--mount=" not in result
        assert "pip install -r /tmp/req.txt" in result
        # The FROM line must survive
        assert "FROM python:3.12-slim" in result

    def test_real_echo_env_dockerfile(self):
        """Stripping the echo_env Dockerfile removes --mount but keeps everything else."""
        import pathlib

        dockerfile = (
            pathlib.Path(__file__).resolve().parents[2]
            / "envs/echo_env/server/Dockerfile"
        )
        if not dockerfile.exists():
            pytest.skip("echo_env Dockerfile not found")
        original = dockerfile.read_text()
        stripped = DaytonaProvider.strip_buildkit_syntax(original)
        assert "--mount=" not in stripped
        # All non-mount lines should still be present
        for line in original.splitlines():
            if "--mount=" not in line:
                assert line in stripped

    def test_empty_string(self):
        """Empty input returns empty output."""
        assert DaytonaProvider.strip_buildkit_syntax("") == ""


# ---------------------------------------------------------------------------
# Tests: cmd / server start
# ---------------------------------------------------------------------------
class TestServerCmd:
    def test_explicit_cmd_used(self):
        """Constructor cmd is started with process.start."""
        p = DaytonaProvider(api_key="k", cmd="python -m myserver")
        p.start_container("some-image:latest")
        assert p._daytona.sandbox.process.started == ["python -m myserver"]
        assert p._server_process == "proc_1"

    def test_kwargs_cmd_overrides(self):
        """cmd passed via kwargs takes precedence."""
        p = DaytonaProvider(api_key="k", cmd="default-cmd")
        p.start_container("img:latest", cmd="override-cmd")
        assert p._daytona.sandbox.process.started == ["override-cmd"]

    def test_auto_detected_cmd(self):
        """Without explicit cmd, discovery produces correct command."""
        p = DaytonaProvider(api_key="k")
        p.start_container("lovrepesut/openenv-connect4:latest")
        _assert_started_with_fragment(
            p, "cd /app/env && python -m uvicorn server.app:app"
        )


# ---------------------------------------------------------------------------
# Tests: the image CMD (Daytona's "entrypoint" process)
# ---------------------------------------------------------------------------
class TestImageEntrypoint:
    def test_running_entrypoint_is_the_server(self):
        """An image CMD that keeps running serves the env; nothing else starts."""
        p = DaytonaProvider(api_key="k")
        p._daytona.sandbox.process.entrypoint_exits_after = None
        p.start_container("echo-env:latest")
        assert p._daytona.sandbox.process.started == []
        assert p._daytona.sandbox.exec_calls == []
        assert p._server_process == "entrypoint"

    def test_entrypoint_gets_a_grace_period(self, provider):
        provider.start_container("echo-env:latest")
        assert provider._daytona.sandbox.process.wait_calls == [("entrypoint", 3.0)]

    @pytest.mark.parametrize("exits_after", [0, 4])
    def test_explicit_cmd_starts_once_the_image_cmd_exits(self, exits_after):
        """An image CMD that takes longer than the grace period is waited for."""
        p = DaytonaProvider(api_key="k", cmd="python -m myserver")
        process = p._daytona.sandbox.process
        process.entrypoint_exits_after = exits_after
        p.start_container("img:latest")
        assert process.wait_calls == [("entrypoint", 3.0)] * (exits_after + 1)
        assert process.started == ["python -m myserver"]

    def test_explicit_cmd_starts_next_to_an_idle_image_cmd(self):
        """`sleep infinity` or a server on another port does not block cmd."""
        p = DaytonaProvider(api_key="k", cmd="python -m myserver")
        process = p._daytona.sandbox.process
        process.entrypoint_exits_after = None
        p.start_container("img:latest")
        assert process.wait_calls == [("entrypoint", 3.0)] * 10
        assert process.started == ["python -m myserver"]
        assert p._server_process == "proc_1"

    @pytest.mark.parametrize(
        "exits_after, taken_after",
        [
            pytest.param(None, 0, id="image server"),
            pytest.param(None, 3, id="slow image server"),
            pytest.param(0, 0, id="daemon left by an exited image CMD"),
        ],
    )
    def test_explicit_cmd_fails_when_port_8000_is_taken(self, exits_after, taken_after):
        """The image CMD cannot be stopped, so cmd cannot replace its server."""
        p = DaytonaProvider(api_key="k", cmd="python -m myserver")
        sandbox = p._daytona.sandbox
        sandbox.process.entrypoint_exits_after = exits_after
        sandbox.ports.taken_after = taken_after
        with pytest.raises(RuntimeError, match="Port 8000 is already in use"):
            p.start_container("img:latest")
        assert sandbox.ports.checked == [8000] * (taken_after + 1)
        assert sandbox.process.started == []
        assert sandbox.deleted
        assert p._sandbox is None

    def test_kwargs_cmd_fails_when_port_8000_is_taken(self, provider):
        provider._daytona.sandbox.ports.taken_after = 0
        with pytest.raises(RuntimeError, match="Port 8000 is already in use"):
            provider.start_container("img:latest", cmd="python -m myserver")
        assert provider._daytona.sandbox.process.started == []


# ---------------------------------------------------------------------------
# Tests: image_from_dockerfile
# ---------------------------------------------------------------------------
class TestImageFromDockerfile:
    def test_returns_dockerfile_uri(self, tmp_path):
        """Returns a 'dockerfile:' prefixed string with absolute path."""
        df = tmp_path / "Dockerfile"
        df.write_text("FROM python:3.11\nRUN pip install flask\n")
        result = DaytonaProvider.image_from_dockerfile(str(df), context_dir=tmp_path)
        assert isinstance(result, str)
        assert result.startswith("dockerfile:")
        assert result == f"dockerfile:{df.resolve()}"

    def test_from_args_resolved_in_registry(self, tmp_path):
        """Global ARG defaults are substituted into FROM; BuildKit syntax is kept."""
        df = tmp_path / "Dockerfile"
        df.write_text(
            "ARG BASE_IMAGE=ghcr.io/openenv/openenv-base:latest\n"
            "FROM ${BASE_IMAGE} AS builder\n"
            "RUN --mount=type=cache,target=/x pip install flask\n"
            "FROM $BASE_IMAGE\n"
        )
        result = DaytonaProvider.image_from_dockerfile(str(df), context_dir=tmp_path)
        content = DaytonaProvider._dockerfile_registry[result[len("dockerfile:") :]][
            "dockerfile_content"
        ]
        assert content == (
            "ARG BASE_IMAGE=ghcr.io/openenv/openenv-base:latest\n"
            "FROM ghcr.io/openenv/openenv-base:latest AS builder\n"
            "RUN --mount=type=cache,target=/x pip install flask\n"
            "FROM ghcr.io/openenv/openenv-base:latest\n"
        )

    def test_from_args_longest_name_wins(self, tmp_path):
        """`$BASE` does not rewrite part of `$BASE_IMAGE`; unknown ARGs stay."""
        df = tmp_path / "Dockerfile"
        df.write_text(
            "ARG BASE=python\nARG BASE_IMAGE=python:3.12\n"
            "FROM $BASE_IMAGE\nFROM ${OTHER}\nRUN echo $BASE\n"
        )
        result = DaytonaProvider.image_from_dockerfile(str(df), context_dir=tmp_path)
        content = DaytonaProvider._dockerfile_registry[result[len("dockerfile:") :]][
            "dockerfile_content"
        ]
        assert content.splitlines()[2:] == [
            "FROM python:3.12",
            "FROM ${OTHER}",
            "RUN echo $BASE",
        ]

    def test_context_dir_same_as_parent(self, tmp_path):
        """Explicit context_dir pointing to Dockerfile's parent works."""
        df = tmp_path / "Dockerfile"
        df.write_text("FROM python:3.11\n")
        result = DaytonaProvider.image_from_dockerfile(
            str(df), context_dir=str(tmp_path)
        )
        assert result.startswith("dockerfile:")

    def test_context_dir_different(self, tmp_path):
        """Dockerfile in a subdirectory, context_dir is the parent."""
        server = tmp_path / "server"
        server.mkdir()
        df = server / "Dockerfile"
        df.write_text("FROM python:3.11\nCOPY . /app\n")
        result = DaytonaProvider.image_from_dockerfile(
            str(df), context_dir=str(tmp_path)
        )
        assert result.startswith("dockerfile:")

    def test_context_dir_stored_in_registry(self, tmp_path):
        """The resolved context_dir is stored in the registry."""
        server = tmp_path / "server"
        server.mkdir()
        df = server / "Dockerfile"
        df.write_text("FROM python:3.11\nCOPY . /app\n")
        result = DaytonaProvider.image_from_dockerfile(
            str(df), context_dir=str(tmp_path)
        )
        key = result[len("dockerfile:") :]
        assert DaytonaProvider._dockerfile_registry[key]["context_dir"] == str(tmp_path)

    def test_file_not_found(self, tmp_path):
        """Nonexistent Dockerfile raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            DaytonaProvider.image_from_dockerfile(str(tmp_path / "nope"))

    def test_context_dir_not_found(self, tmp_path):
        """Valid Dockerfile + nonexistent context_dir raises ValueError."""
        df = tmp_path / "Dockerfile"
        df.write_text("FROM python:3.11\n")
        with pytest.raises(ValueError, match="context_dir"):
            DaytonaProvider.image_from_dockerfile(str(df), context_dir="/no/such/dir")

    def test_no_temp_files_created(self, tmp_path):
        """image_from_dockerfile does not create temp files."""
        df = tmp_path / "Dockerfile"
        df.write_text(
            "FROM python:3.11\nRUN --mount=type=cache,target=/x pip install\n"
        )
        DaytonaProvider.image_from_dockerfile(str(df), context_dir=str(tmp_path))
        assert [p.name for p in tmp_path.iterdir()] == ["Dockerfile"]

    def test_copy_source_not_found_raises(self, tmp_path):
        """COPY source missing under context_dir raises ValueError."""
        server = tmp_path / "server"
        server.mkdir()
        df = server / "Dockerfile"
        df.write_text("FROM python:3.11\nCOPY nonexistent_dir /app\n")
        with pytest.raises(ValueError, match="COPY source.*not found"):
            DaytonaProvider.image_from_dockerfile(str(df), context_dir=str(tmp_path))

    def test_cmd_stored_in_registry(self, tmp_path):
        """Parsed CMD is stored as server_cmd in the registry."""
        df = tmp_path / "Dockerfile"
        df.write_text("FROM python:3.11\nCMD uvicorn app:app --port 8000\n")
        result = DaytonaProvider.image_from_dockerfile(str(df), context_dir=tmp_path)
        key = result[len("dockerfile:") :]
        assert (
            DaytonaProvider._dockerfile_registry[key]["server_cmd"]
            == "uvicorn app:app --port 8000"
        )

    def test_no_cmd_means_none_in_registry(self, tmp_path):
        """Without CMD in Dockerfile, server_cmd is None in the registry."""
        df = tmp_path / "Dockerfile"
        df.write_text("FROM python:3.11\nRUN pip install flask\n")
        result = DaytonaProvider.image_from_dockerfile(str(df), context_dir=tmp_path)
        key = result[len("dockerfile:") :]
        assert DaytonaProvider._dockerfile_registry[key]["server_cmd"] is None


# ---------------------------------------------------------------------------
# Tests: start_container with "dockerfile:" prefix
# ---------------------------------------------------------------------------
def _dockerfile_image(tmp_path, content="FROM python:3.11\n") -> str:
    server = tmp_path / "server"
    server.mkdir()
    (server / "Dockerfile").write_text(content)
    return DaytonaProvider.image_from_dockerfile(str(server / "Dockerfile"))


class TestStartContainerWithDockerfilePrefix:
    def test_builds_from_context_then_creates(self, provider, tmp_path):
        """A 'dockerfile:' image is built from its context, waited on, then created."""
        image = _dockerfile_image(tmp_path)
        provider.start_container(image, cmd="python serve.py")
        assert provider._daytona.images.calls == [
            (
                "build",
                str(tmp_path),
                {
                    "dockerfile": ".openenv-daytona.Dockerfile",
                    "region": None,
                    "create_timeout_seconds": 300,
                },
            ),
            ("get", "img_built", {"wait": "ready", "timeout": 300}),
        ]
        assert provider._daytona.images.uploaded_dockerfile == "FROM python:3.11\n"
        assert _create_call(provider)["image"] == "img_built"

    def test_build_logs_forwarded(self, tmp_path):
        """on_snapshot_create_logs receives the build output."""
        log_fn = MagicMock()
        p = DaytonaProvider(api_key="k", on_snapshot_create_logs=log_fn)
        p.start_container(_dockerfile_image(tmp_path), cmd="python serve.py")
        log_fn.assert_called_once_with("#1 [1/2] FROM python:3.11\n")
        assert ("follow", "img_built", {"timeout": 300}) in p._daytona.images.calls

    def test_registry_image_does_not_follow_build_logs(self):
        log_fn = MagicMock()
        p = DaytonaProvider(api_key="k", on_snapshot_create_logs=log_fn)
        p.start_container("echo-env:latest")
        log_fn.assert_not_called()

    def test_failed_build_raises_without_sandbox(self, provider, tmp_path):
        image = _dockerfile_image(tmp_path)
        provider._daytona.images.build_status = "failed"
        with pytest.raises(RuntimeError, match="img_built is failed: step 2 failed"):
            provider.start_container(image, cmd="python serve.py")
        assert provider._daytona.create_calls == []

    def test_string_image_still_works(self, provider):
        """Backward compat: plain string images still work."""
        url = provider.start_container("echo-env:latest")
        assert url.startswith("https://")

    def test_dockerfile_prefix_with_resources(self, tmp_path):
        """dockerfile: + resources are both forwarded."""
        resources = _FakeResources(cpu=4, memory_mib=8192)
        p = DaytonaProvider(api_key="k", resources=resources)
        p.start_container(_dockerfile_image(tmp_path), cmd="python serve.py")
        assert _create_call(p)["resources"] is resources

    def test_dockerfile_prefix_cmd_discovery(self, tmp_path):
        """dockerfile: triggers same openenv.yaml auto-discovery."""
        p = DaytonaProvider(api_key="k")
        p.start_container(_dockerfile_image(tmp_path))
        _assert_started_with_fragment(
            p, "cd /app/env && python -m uvicorn server.app:app"
        )

    def test_dockerfile_prefix_without_registry_raises(self, provider):
        """Passing 'dockerfile:...' without calling image_from_dockerfile raises."""
        with pytest.raises(ValueError, match="No registered Dockerfile metadata"):
            provider.start_container("dockerfile:/no/such/path")

    def test_temp_dockerfile_removed_after_start(self, provider, tmp_path):
        """The Dockerfile written into the build context is removed again."""
        image = _dockerfile_image(tmp_path)
        provider.start_container(image, cmd="python serve.py")
        assert sorted(p.name for p in tmp_path.rglob("*")) == ["Dockerfile", "server"]

    def test_temp_dockerfile_removed_when_upload_fails(self, provider, tmp_path):
        image = _dockerfile_image(tmp_path)
        provider._daytona.images.build_from_context = MagicMock(
            side_effect=ConnectionError("upload failed")
        )
        with pytest.raises(ConnectionError):
            provider.start_container(image, cmd="python serve.py")
        assert sorted(p.name for p in tmp_path.rglob("*")) == ["Dockerfile", "server"]

    def test_companion_dockerignore_is_copied_for_renamed_dockerfile(
        self, provider, tmp_path
    ):
        """Dockerfile-specific ignore rules follow the renamed upload name."""
        image = _dockerfile_image(tmp_path)
        companion = tmp_path / "server" / "Dockerfile.dockerignore"
        companion.write_text("secret.txt\n")
        (tmp_path / "secret.txt").write_text("nope")
        provider.start_container(image, cmd="python serve.py")
        assert provider._daytona.images.uploaded_dockerignore == "secret.txt\n"
        assert companion.read_text() == "secret.txt\n"
        assert not (tmp_path / ".openenv-daytona.Dockerfile.dockerignore").exists()

    def test_root_dockerignore_used_when_no_companion(self, provider, tmp_path):
        """Without a companion file, the context-root .dockerignore still applies."""
        image = _dockerfile_image(tmp_path)
        (tmp_path / ".dockerignore").write_text("*.pyc\n")
        provider.start_container(image, cmd="python serve.py")
        assert provider._daytona.images.uploaded_dockerignore is None
        assert provider._daytona.images.uploaded_root_dockerignore == "*.pyc\n"
        assert (tmp_path / ".dockerignore").read_text() == "*.pyc\n"

    def test_companion_dockerignore_removed_when_upload_fails(self, provider, tmp_path):
        image = _dockerfile_image(tmp_path)
        (tmp_path / "server" / "Dockerfile.dockerignore").write_text("*.log\n")
        provider._daytona.images.build_from_context = MagicMock(
            side_effect=ConnectionError("upload failed")
        )
        with pytest.raises(ConnectionError):
            provider.start_container(image, cmd="python serve.py")
        assert not (tmp_path / ".openenv-daytona.Dockerfile.dockerignore").exists()
        assert (
            tmp_path / "server" / "Dockerfile.dockerignore"
        ).read_text() == "*.log\n"


def _hold_build_context_lock(context_dir, ready, release):
    """Hold the cross-process build lock until *release* is set."""
    with _locked_build_context(context_dir):
        ready.set()
        release.wait(timeout=10)


class TestBuildContextLock:
    def test_lock_file_is_outside_the_build_context(self, provider, tmp_path):
        """The lock file must not change the uploaded context hash."""
        image = _dockerfile_image(tmp_path)
        provider.start_container(image, cmd="python serve.py")
        leftovers = [
            p.name
            for p in tmp_path.rglob("*")
            if p.name.startswith("openenv-daytona-") or p.suffix == ".lock"
        ]
        assert leftovers == []

    def test_cross_process_lock_blocks_another_builder(self, tmp_path):
        """A second process waits until the first releases the context lock."""
        context_dir = str(tmp_path)
        ready = multiprocessing.Event()
        release = multiprocessing.Event()
        holder = multiprocessing.Process(
            target=_hold_build_context_lock,
            args=(context_dir, ready, release),
        )
        holder.start()
        try:
            assert ready.wait(timeout=5)
            acquired_at = []

            def acquire():
                with _locked_build_context(context_dir):
                    acquired_at.append(time.monotonic())

            waiter = threading.Thread(target=acquire)
            waiter.start()
            time.sleep(0.3)
            assert acquired_at == []
            released_at = time.monotonic()
            release.set()
            waiter.join(timeout=5)
            assert acquired_at, "waiter never acquired the lock"
            assert acquired_at[0] >= released_at
        finally:
            release.set()
            holder.join(timeout=5)
            if holder.is_alive():
                holder.terminate()
                holder.join(timeout=5)

    def test_lock_file_is_scoped_to_the_current_user(self, tmp_path):
        """Lock files in the shared temp dir include the current user id."""
        lock_path = _build_context_lock_path(str(tmp_path))
        owner = daytona_provider_mod._lock_owner_id()
        assert lock_path.name.startswith(f"openenv-daytona-{owner}-")

    def test_fallback_lock_when_fcntl_unavailable(self, monkeypatch, tmp_path):
        """Without fcntl or msvcrt, the per-context thread lock still serializes."""
        monkeypatch.setattr(daytona_provider_mod, "fcntl", None)
        monkeypatch.setattr(daytona_provider_mod, "msvcrt", None)
        context_dir = str(tmp_path)
        entered = []
        release = threading.Event()

        def holder():
            with _locked_build_context(context_dir):
                entered.append("holder")
                release.wait(timeout=5)

        def waiter():
            with _locked_build_context(context_dir):
                entered.append("waiter")

        holder_thread = threading.Thread(target=holder)
        holder_thread.start()
        deadline = time.monotonic() + 5
        while "holder" not in entered and time.monotonic() < deadline:
            time.sleep(0.01)
        waiter_thread = threading.Thread(target=waiter)
        waiter_thread.start()
        time.sleep(0.2)
        assert entered == ["holder"]
        release.set()
        holder_thread.join(timeout=5)
        waiter_thread.join(timeout=5)
        assert entered == ["holder", "waiter"]

    def test_unrelated_contexts_do_not_share_a_thread_lock(self, tmp_path):
        """A build of one context must not wait on a different context's lock."""
        context_a = tmp_path / "a"
        context_b = tmp_path / "b"
        context_a.mkdir()
        context_b.mkdir()
        release_a = threading.Event()
        holding_a = threading.Event()

        def hold_a():
            with _locked_build_context(str(context_a)):
                holding_a.set()
                release_a.wait(timeout=5)

        holder = threading.Thread(target=hold_a)
        holder.start()
        try:
            assert holding_a.wait(timeout=5)
            acquired_b = []

            def acquire_b():
                with _locked_build_context(str(context_b)):
                    acquired_b.append(True)

            waiter = threading.Thread(target=acquire_b)
            waiter.start()
            waiter.join(timeout=2)
            assert acquired_b == [True]
        finally:
            release_a.set()
            holder.join(timeout=5)

    def test_failed_acquire_skips_unlock_and_closes_fd(self, monkeypatch, tmp_path):
        """A failed lock attempt must not unlock, and must still close the fd."""
        closed = []
        released = []
        real_close = os.close

        def fail_acquire(fd):
            raise OSError("lock failed")

        def track_release(fd):
            released.append(fd)

        def track_close(fd):
            closed.append(fd)
            return real_close(fd)

        monkeypatch.setattr(daytona_provider_mod, "_acquire_file_lock", fail_acquire)
        monkeypatch.setattr(daytona_provider_mod, "_release_file_lock", track_release)
        monkeypatch.setattr(daytona_provider_mod.os, "close", track_close)

        with pytest.raises(OSError, match="lock failed"):
            with _locked_build_context(str(tmp_path)):
                pass

        assert released == []
        assert len(closed) == 1

    def test_unlock_error_still_closes_fd(self, monkeypatch, tmp_path):
        """An unlock failure must not skip closing the lock file descriptor."""
        closed = []
        real_close = os.close

        def fail_release(fd):
            raise OSError("unlock failed")

        def track_close(fd):
            closed.append(fd)
            return real_close(fd)

        monkeypatch.setattr(daytona_provider_mod, "_release_file_lock", fail_release)
        monkeypatch.setattr(daytona_provider_mod.os, "close", track_close)

        with pytest.raises(OSError, match="unlock failed"):
            with _locked_build_context(str(tmp_path)):
                pass

        assert len(closed) == 1

    def test_msvcrt_lock_does_not_write_before_locking(self, monkeypatch, tmp_path):
        """Windows locking must not write the lock file before owning byte 0."""
        events = []

        class _FakeMsvcrt:
            LK_NBLCK = 2
            LK_UNLCK = 0

            def locking(self, fd, mode, nbytes):
                events.append(("lock", mode, nbytes, os.lseek(fd, 0, os.SEEK_CUR)))

        real_write = os.write

        def track_write(fd, data):
            events.append(("write", data))
            return real_write(fd, data)

        monkeypatch.setattr(daytona_provider_mod, "fcntl", None)
        monkeypatch.setattr(daytona_provider_mod, "msvcrt", _FakeMsvcrt())
        monkeypatch.setattr(daytona_provider_mod.os, "write", track_write)

        with _locked_build_context(str(tmp_path)):
            events.append(("held",))

        assert ("write", b"\0") not in events
        assert not any(event[0] == "write" for event in events)
        lock_events = [event for event in events if event[0] == "lock"]
        assert lock_events[0][1:] == (_FakeMsvcrt.LK_NBLCK, 1, 0)
        assert events.index(("held",)) > events.index(lock_events[0])
        assert lock_events[-1][1] == _FakeMsvcrt.LK_UNLCK


# ---------------------------------------------------------------------------
# Tests: server process crash detection
# ---------------------------------------------------------------------------
class TestServerCrashDetection:
    def _crashed_provider(self, process_id="proc_1", **provider_kwargs):
        p = DaytonaProvider(api_key="k", **provider_kwargs)
        process = p._daytona.sandbox.process
        process.states[process_id] = "terminal"
        process.logs[process_id] = [
            "Traceback (most recent call last):\n",
            "ModuleNotFoundError: No module named 'broken_server'\n",
        ]
        return p

    def test_dead_process_raises_with_log(self):
        """wait_for_ready raises RuntimeError with log when server process is dead."""
        import requests

        p = self._crashed_provider(cmd="python -m broken_server")
        url = p.start_container("img:latest")
        with patch("requests.get", side_effect=requests.ConnectionError("refused")):
            with pytest.raises(RuntimeError, match="Server process died") as exc_info:
                p.wait_for_ready(url)
        assert "broken_server" in str(exc_info.value)

    def test_dead_entrypoint_raises_with_log(self):
        """When the image CMD is the server, its exit is detected too."""
        import requests

        p = self._crashed_provider(process_id="entrypoint")
        p._daytona.sandbox.process.entrypoint_exits_after = None
        url = p.start_container("img:latest")
        with patch("requests.get", side_effect=requests.ConnectionError("refused")):
            with pytest.raises(RuntimeError, match="broken_server"):
                p.wait_for_ready(url)

    def test_dead_process_cleans_up_sandbox(self):
        """Sandbox can be cleaned up after wait_for_ready detects a crash."""
        import requests

        p = self._crashed_provider(cmd="python -m broken")
        url = p.start_container("img:latest")
        assert p._sandbox is not None
        with patch("requests.get", side_effect=requests.ConnectionError("refused")):
            with pytest.raises(RuntimeError):
                p.wait_for_ready(url)
        # Caller is responsible for cleanup
        p.stop_container()
        assert p._sandbox is None


# ---------------------------------------------------------------------------
# Tests: Dockerfile CMD fallback when openenv.yaml is missing
# ---------------------------------------------------------------------------
class TestDockerfileCmdFallback:
    def test_fallback_to_dockerfile_cmd(self, tmp_path):
        """When openenv.yaml is missing, falls back to CMD parsed from Dockerfile."""
        image = _dockerfile_image(
            tmp_path,
            "FROM python:3.11\nCMD uvicorn myapp:app --host 0.0.0.0 --port 8000\n",
        )
        p = DaytonaProvider(api_key="k")
        p._daytona.sandbox.exec_fn = lambda cmd: ""  # No openenv.yaml anywhere
        url = p.start_container(image)
        assert url.startswith("https://")
        _assert_started_with_fragment(p, "uvicorn myapp:app")

    def test_no_yaml_no_dockerfile_cmd_raises(self, tmp_path):
        """When neither openenv.yaml nor Dockerfile CMD is available, raises."""
        image = _dockerfile_image(tmp_path, "FROM python:3.11\nRUN pip install flask\n")
        p = DaytonaProvider(api_key="k")
        p._daytona.sandbox.exec_fn = lambda cmd: ""
        with pytest.raises(ValueError, match="Could not find openenv.yaml"):
            p.start_container(image)


# ---------------------------------------------------------------------------
# Tests: the fakes match the installed daytona SDK
# ---------------------------------------------------------------------------
def _real_sdk_pairs():
    """Pair each fake with the real SDK class whose API it stands in for."""
    v2_client = typing.get_type_hints(_real_daytona.Daytona.v2.fget)["return"]
    return [
        (_FakeDaytona, _real_daytona.Daytona),
        (_FakeConfig, _real_daytona.DaytonaConfig),
        (_FakeV2Client, v2_client),
        (_FakeImagesService, _real_v2.ImagesService),
        (_FakeSandbox, _real_v2.Sandbox),
        (_FakeProcessService, _real_v2.ProcessService),
        (_FakeProcessHandle, _real_v2.ProcessHandle),
        (_FakePortsService, _real_v2.PortsService),
        (_FakeImage, _real_v2.Image),
        (_FakeProcessResult, _real_v2.ProcessResult),
        (_FakeWaitResult, _real_v2.WaitResult),
        (_FakeProcessInfo, _real_v2.ProcessInfo),
        (_FakeLogPage, _real_v2.LogPage),
        (_FakeLogFrame, _real_v2.LogFrame),
        (_FakeSignedPreviewLink, _real_v2.SignedPreviewLink),
        (_FakeResources, _real_v2.Resources),
    ]


# Attributes the provider reads that the fakes set in __init__.
_FAKE_INSTANCE_ATTRIBUTES = {
    _FakeV2Client: ["images"],
    _FakeSandbox: ["id", "state", "process", "ports"],
    _FakeProcessHandle: ["id"],
}


@pytest.mark.skipif(_real_daytona is None, reason="daytona SDK is not installed")
class TestRealSdkContract:
    """Fail when a daytona release drops or changes an API the provider calls."""

    def test_v2_namespace_is_reached_through_the_root_client(self):
        assert isinstance(_real_daytona.Daytona.v2, property)

    def test_sync_client_refuses_a_running_event_loop(self):
        """Why the provider's methods leave the event loop. No request is sent."""
        client = _real_daytona.Daytona(_real_daytona.DaytonaConfig(api_key="k")).v2

        async def main():
            client.get("sbx_x")

        with pytest.raises(_real_v2.DaytonaError, match="running event loop"):
            asyncio.run(main())

    def test_attributes_exist(self):
        pairs = dict(_real_sdk_pairs())
        for fake, names in _FAKE_INSTANCE_ATTRIBUTES.items():
            for name in names:
                real = pairs[fake]
                assert hasattr(real, name), f"{real.__qualname__}.{name}"

    def test_dataclass_fields_exist(self):
        for fake, real in _real_sdk_pairs():
            if not dataclasses.is_dataclass(fake):
                continue
            real_fields = {f.name for f in dataclasses.fields(real)}
            for field in dataclasses.fields(fake):
                assert field.name in real_fields, f"{real.__qualname__}.{field.name}"

    def test_method_signatures_match(self):
        """Every fake method's parameters exist on the real method, of the same kind."""
        for fake, real in _real_sdk_pairs():
            if dataclasses.is_dataclass(fake):
                continue
            for name, fake_fn in vars(fake).items():
                if not inspect.isfunction(fake_fn) or (
                    name.startswith("_") and name != "__init__"
                ):
                    continue
                if name == "__init__" and fake not in (_FakeDaytona, _FakeConfig):
                    continue  # constructed by the SDK, not by the provider
                real_fn = getattr(real, name, None)
                assert callable(real_fn), f"{real.__qualname__}.{name} is missing"
                real_params = inspect.signature(real_fn).parameters
                for param in inspect.signature(fake_fn).parameters.values():
                    where = f"{real.__qualname__}.{name}({param.name})"
                    assert param.name in real_params, f"{where} is missing"
                    assert real_params[param.name].kind == param.kind, where
