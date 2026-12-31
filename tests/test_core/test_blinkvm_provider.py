# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for BlinkVMProvider.

Provider-behavior tests inject a duck-typed fake adapter (``_adapter=``) and a
fake loopback proxy, so they run without ``pip install blinkvm`` or network. A
separate test installs a minimal fake ``blinkvm`` module and a mock HTTP
transport to pin the real ``_DefaultBlinkVMAdapter`` SDK and REST shapes.
"""

from __future__ import annotations

import gzip
import io
import json
import sys
import tarfile
import types
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openenv.core.containers.runtime import hf_sandbox_provider
from openenv.core.containers.runtime.blinkvm_provider import (
    _build_context_archive,
    _DefaultBlinkVMAdapter,
    _split_preview_url,
    BlinkVMProvider,
)
from openenv.core.containers.runtime.providers import ContainerProvider

PREVIEW = "https://8000-sbx-abc.blinkvm.dev/?odr_preview=tok%2B123"


# ---------------------------------------------------------------------------
# Fakes (duck-typed to _DefaultBlinkVMAdapter and _LocalAuthProxy)
# ---------------------------------------------------------------------------
class _FakeAdapter:
    def __init__(self):
        self.created: list[dict] = []
        self.builds: list[dict] = []
        self.waits: list[dict] = []
        self.exec_calls: list[tuple[str, str]] = []
        self.preview_calls: list[tuple[int, int]] = []
        self.killed = 0
        self.templates: dict[str, str] = {}
        self.preview = PREVIEW
        self.fail_create = False
        self.fail_kill = False
        self.fail_preview = False
        self.dead_process = False
        self.log = "server crashed"
        self.has_yaml = True

    @property
    def exec_commands(self):
        return [command for command, _ in self.exec_calls]

    def template_status(self, name):
        return self.templates.get(name)

    def build_template(self, **kwargs):
        self.builds.append(kwargs)
        self.templates[kwargs["name"]] = "ready"

    def wait_for_template(self, **kwargs):
        self.waits.append(kwargs)
        self.templates[kwargs["name"]] = "ready"

    def create_sandbox(self, *, template, timeout, envs, extra):
        if self.fail_create:
            raise RuntimeError("create failed")
        sandbox = object()
        self.created.append(
            {
                "template": template,
                "timeout": timeout,
                "envs": envs,
                "extra": extra,
                "sandbox": sandbox,
            }
        )
        return sandbox

    def exec(self, sandbox, command, *, user, timeout=10):
        self.exec_calls.append((command, user))
        if "test -f /app/env/openenv.yaml" in command:
            return "found" if self.has_yaml else ""
        if command.startswith("cat /app/env/openenv.yaml"):
            return "spec_version: 1\nname: test\napp: server.app:app\nport: 8000\n"
        if "find /app" in command:
            return ""
        if "kill -0" in command:
            return "DEAD" if self.dead_process else "RUNNING"
        if "cat /tmp/openenv-server.log" in command:
            return self.log
        return ""

    def preview_url(self, sandbox, port, ttl_seconds):
        if self.fail_preview:
            raise RuntimeError("preview failed")
        self.preview_calls.append((port, ttl_seconds))
        return self.preview

    def kill(self, sandbox):
        self.killed += 1
        if self.fail_kill:
            raise RuntimeError("kill failed")


class _FakeProxy:
    instances: list["_FakeProxy"] = []

    def __init__(self, *, target_url, headers):
        self.target_url = target_url
        self.headers = headers
        self.stopped = 0
        _FakeProxy.instances.append(self)

    def start(self):
        return "http://127.0.0.1:12345"

    def stop(self):
        self.stopped += 1


@pytest.fixture()
def adapter():
    return _FakeAdapter()


@pytest.fixture()
def provider(adapter):
    return BlinkVMProvider(_adapter=adapter)


@pytest.fixture(autouse=True)
def _fake_proxy(monkeypatch):
    _FakeProxy.instances = []
    monkeypatch.setattr(hf_sandbox_provider, "_LocalAuthProxy", _FakeProxy)


@pytest.fixture(autouse=True)
def _fast_provider_sleep():
    """Avoid real sleeps in BlinkVMProvider (wait_for_ready)."""
    with patch("openenv.core.containers.runtime.blinkvm_provider.time.sleep"):
        yield


@pytest.fixture(autouse=True)
def _clean_dockerfile_registry():
    """Clear the Dockerfile registry between tests."""
    BlinkVMProvider._dockerfile_registry.clear()
    yield
    BlinkVMProvider._dockerfile_registry.clear()


def _write_dockerfile(tmp_path, body):
    server = tmp_path / "server"
    server.mkdir(exist_ok=True)
    df = server / "Dockerfile"
    df.write_text(body)
    return df


def _archive_names(archive: bytes) -> list[str]:
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        return tar.getnames()


# ---------------------------------------------------------------------------
# Tests: start_container
# ---------------------------------------------------------------------------
class TestStartContainer:
    def test_returns_loopback_proxy_url(self, provider):
        assert provider.start_container("echo-env:latest") == "http://127.0.0.1:12345"

    def test_proxy_targets_origin_with_token_cookie(self, provider):
        provider.start_container("echo-env:latest")
        proxy = _FakeProxy.instances[0]
        assert proxy.target_url == "https://8000-sbx-abc.blinkvm.dev"
        assert proxy.headers == {"Cookie": "odr_preview=tok+123"}

    def test_preview_token_lives_as_long_as_the_sandbox(self, adapter):
        provider = BlinkVMProvider(_adapter=adapter, timeout=900)
        provider.start_container("echo-env:latest")
        assert adapter.preview_calls == [(8000, 900)]
        assert adapter.created[0]["timeout"] == 900

    def test_rejects_non_8000_port(self, provider):
        with pytest.raises(ValueError, match="only supports port 8000"):
            provider.start_container("echo-env:latest", port=9000)

    def test_port_8000_allowed(self, provider):
        assert provider.start_container("echo-env:latest", port=8000)

    def test_env_vars_forwarded(self, provider, adapter):
        provider.start_container("echo-env:latest", env_vars={"FOO": "bar"})
        assert adapter.created[0]["envs"] == {"FOO": "bar"}

    def test_constructor_image_used_when_start_omits_image(self, adapter):
        provider = BlinkVMProvider(
            _adapter=adapter, image="template:my-env", env_vars={"FOO": "bar"}
        )
        provider.start_container()
        assert adapter.created[0]["template"] == "my-env"
        assert adapter.created[0]["envs"] == {"FOO": "bar"}

    def test_requires_image_from_constructor_or_start(self, adapter):
        provider = BlinkVMProvider(_adapter=adapter)
        with pytest.raises(ValueError, match="requires an image"):
            provider.start_container()

    def test_server_started_in_background_as_root(self, provider, adapter):
        provider.start_container("echo-env:latest")
        launches = [
            (c, u) for c, u in adapter.exec_calls if "nohup" in c and "uvicorn" in c
        ]
        assert len(launches) == 1
        assert "uvicorn server.app:app" in launches[0][0]
        assert all(user == "root" for _, user in adapter.exec_calls)

    def test_user_override(self, adapter):
        provider = BlinkVMProvider(_adapter=adapter, user="browser")
        provider.start_container("echo-env:latest")
        assert all(user == "browser" for _, user in adapter.exec_calls)

    def test_extra_kwargs_forwarded(self, provider, adapter):
        provider.start_container("echo-env:latest", metadata={"run": "1"})
        assert adapter.created[0]["extra"] == {"metadata": {"run": "1"}}

    def test_rejects_non_https_preview(self, adapter):
        adapter.preview = "http://8000-sbx-abc.blinkvm.dev/?odr_preview=tok"
        provider = BlinkVMProvider(_adapter=adapter)
        with pytest.raises(RuntimeError, match="non-HTTPS") as exc_info:
            provider.start_container("echo-env:latest")
        assert "tok" not in str(exc_info.value)
        # Failed start cleans up the sandbox it created.
        assert adapter.killed == 1


# ---------------------------------------------------------------------------
# Tests: template resolution
# ---------------------------------------------------------------------------
class TestTemplates:
    def test_registry_image_builds_from_image(self, provider, adapter):
        provider.start_container("ghcr.io/org/echo-env:latest")
        build = adapter.builds[0]
        assert build["dockerfile"] == "FROM ghcr.io/org/echo-env:latest\n"
        assert build["context"] is None
        assert build["name"].startswith("openenv-echo-env-")
        assert adapter.created[0]["template"] == build["name"]

    def test_ready_template_is_reused(self, provider, adapter):
        provider.start_container("echo-env:latest")
        provider.stop_container()
        provider.start_container("echo-env:latest")
        assert len(adapter.builds) == 1
        assert adapter.created[0]["template"] == adapter.created[1]["template"]

    def test_failed_template_is_rebuilt(self, provider, adapter):
        provider.start_container("echo-env:latest")
        provider.stop_container()
        adapter.templates[adapter.builds[0]["name"]] = "failed"
        provider.start_container("echo-env:latest")
        assert len(adapter.builds) == 2

    def test_build_in_progress_is_awaited_not_restarted(self, provider, adapter):
        provider.start_container("echo-env:latest")
        provider.stop_container()
        name = adapter.builds[0]["name"]
        adapter.templates[name] = "building"  # e.g. another process's build
        provider.start_container("echo-env:latest")
        assert len(adapter.builds) == 1
        assert [w["name"] for w in adapter.waits] == [name]

    def test_existing_template_reference_skips_build(self, provider, adapter):
        provider.start_container("template:my-team-env")
        assert adapter.builds == []
        assert adapter.created[0]["template"] == "my-team-env"

    def test_resources_set_on_template_and_name(self, adapter):
        BlinkVMProvider(_adapter=adapter).start_container("echo-env:latest")
        sized = _FakeAdapter()
        BlinkVMProvider(_adapter=sized, cpu_count=2, memory_mb=4096).start_container(
            "echo-env:latest"
        )
        assert sized.builds[0]["cpu_count"] == 2
        assert sized.builds[0]["memory_mb"] == 4096
        assert sized.builds[0]["name"] != adapter.builds[0]["name"]

    def test_build_options_forwarded(self, adapter):
        logs = []
        provider = BlinkVMProvider(
            _adapter=adapter, build_timeout=60, on_build_logs=logs.append
        )
        provider.start_container("echo-env:latest")
        assert adapter.builds[0]["timeout"] == 60
        assert adapter.builds[0]["on_build_logs"] == logs.append

    def test_dockerfile_builds_with_context(self, provider, adapter, tmp_path):
        df = _write_dockerfile(
            tmp_path, "FROM python:3.11\nCOPY . /app/env\nCMD uvicorn app:app\n"
        )
        (tmp_path / "app.py").write_text("app = None\n")
        provider.start_container(BlinkVMProvider.image_from_dockerfile(str(df)))
        build = adapter.builds[0]
        assert build["dockerfile"] is None
        names = _archive_names(build["context"])
        assert "app.py" in names
        assert "server/Dockerfile" in names
        assert ".openenv.Dockerfile" in names

    def test_dockerfile_change_gets_new_template(self, provider, adapter, tmp_path):
        df = _write_dockerfile(tmp_path, "FROM python:3.11\nCOPY . /app\n")
        image = BlinkVMProvider.image_from_dockerfile(str(df))
        provider.start_container(image)
        provider.stop_container()
        (tmp_path / "new.py").write_text("x = 1\n")
        provider.start_container(image)
        assert len(adapter.builds) == 2
        assert adapter.builds[0]["name"] != adapter.builds[1]["name"]


class TestContextArchive:
    def test_deterministic(self, tmp_path):
        (tmp_path / "a.py").write_text("a\n")
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "b.py").write_text("b\n")
        first = _build_context_archive(tmp_path, "FROM x\n")
        second = _build_context_archive(tmp_path, "FROM x\n")
        assert first == second
        assert gzip.decompress(first)  # a valid gzip stream

    def test_honors_dockerignore(self, tmp_path):
        (tmp_path / ".dockerignore").write_text("# comment\n.venv\n*.log\n")
        (tmp_path / ".venv").mkdir()
        (tmp_path / ".venv" / "big.bin").write_text("x")
        (tmp_path / "run.log").write_text("x")
        (tmp_path / "keep.py").write_text("x")
        names = _archive_names(_build_context_archive(tmp_path, "FROM x\n"))
        assert "keep.py" in names
        assert ".venv/big.bin" not in names
        assert "run.log" not in names

    def test_generated_files_do_not_change_the_archive(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "mod.py").write_text("x = 1\n")
        before = _build_context_archive(tmp_path, "FROM x\n")
        (tmp_path / "pkg" / "__pycache__").mkdir()
        (tmp_path / "pkg" / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"x")
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "HEAD").write_text("ref\n")
        assert _build_context_archive(tmp_path, "FROM x\n") == before

    def test_stores_dockerfile_content(self, tmp_path):
        archive = _build_context_archive(tmp_path, "FROM python:3.12\n")
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            member = tar.extractfile(".openenv.Dockerfile")
            assert member is not None
            assert member.read() == b"FROM python:3.12\n"


class TestSplitPreviewUrl:
    def test_splits_origin_and_token(self):
        assert _split_preview_url(PREVIEW) == (
            "https://8000-sbx-abc.blinkvm.dev",
            "tok+123",
        )

    def test_missing_token_raises(self):
        with pytest.raises(RuntimeError, match="without an access token"):
            _split_preview_url("https://8000-sbx-abc.blinkvm.dev/")


# ---------------------------------------------------------------------------
# Tests: server command resolution
# ---------------------------------------------------------------------------
class TestServerCmd:
    def test_explicit_cmd_constructor(self, adapter):
        provider = BlinkVMProvider(_adapter=adapter, cmd="python -m myserver")
        provider.start_container("echo-env:latest")
        assert any("python -m myserver" in c for c in adapter.exec_commands)

    def test_kwarg_cmd_overrides(self, provider, adapter):
        provider.start_container("echo-env:latest", cmd="custom-cmd")
        assert any("custom-cmd" in c for c in adapter.exec_commands)
        assert "cmd" not in adapter.created[0]["extra"]

    def test_discovers_from_yaml(self, provider, adapter):
        provider.start_container("echo-env:latest")
        assert any(
            "cd /app/env && python -m uvicorn server.app:app" in c
            for c in adapter.exec_commands
        )

    def test_no_yaml_raises(self, adapter):
        adapter.has_yaml = False
        provider = BlinkVMProvider(_adapter=adapter)
        with pytest.raises(ValueError, match="Could not find openenv.yaml"):
            provider.start_container("no-yaml:latest")
        # The created sandbox is cleaned up after the discovery failure.
        assert adapter.killed == 1

    def test_falls_back_to_dockerfile_cmd(self, adapter, tmp_path):
        adapter.has_yaml = False
        df = _write_dockerfile(
            tmp_path,
            'FROM python:3.11\nCOPY . /app\nCMD ["uvicorn", "fallback:app"]\n',
        )
        image = BlinkVMProvider.image_from_dockerfile(str(df))
        provider = BlinkVMProvider(_adapter=adapter)
        provider.start_container(image)
        assert any("uvicorn fallback:app" in c for c in adapter.exec_commands)


# ---------------------------------------------------------------------------
# Tests: image_from_dockerfile
# ---------------------------------------------------------------------------
class TestImageFromDockerfile:
    def test_returns_dockerfile_uri(self, tmp_path):
        df = _write_dockerfile(tmp_path, "FROM python:3.11\nCMD uvicorn app:app\n")
        result = BlinkVMProvider.image_from_dockerfile(str(df))
        assert result == f"dockerfile:{df.resolve()}"

    def test_missing_dockerfile_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            BlinkVMProvider.image_from_dockerfile(str(tmp_path / "nope"))

    def test_bad_context_dir_raises(self, tmp_path):
        df = _write_dockerfile(tmp_path, "FROM python:3.11\n")
        with pytest.raises(ValueError, match="context_dir does not exist"):
            BlinkVMProvider.image_from_dockerfile(str(df), context_dir="/no/such/dir")

    def test_missing_copy_source_raises(self, tmp_path):
        df = _write_dockerfile(tmp_path, "FROM python:3.11\nCOPY missing.txt /app\n")
        with pytest.raises(ValueError, match="COPY source 'missing.txt'"):
            BlinkVMProvider.image_from_dockerfile(str(df))

    def test_parses_cmd_into_registry(self, tmp_path):
        df = _write_dockerfile(
            tmp_path, 'FROM python:3.11\nCMD ["uvicorn", "app:app"]\n'
        )
        BlinkVMProvider.image_from_dockerfile(str(df))
        key = str(df.resolve())
        assert (
            BlinkVMProvider._dockerfile_registry[key]["server_cmd"] == "uvicorn app:app"
        )

    def test_unregistered_dockerfile_raises(self, provider):
        with pytest.raises(ValueError, match="No registered Dockerfile metadata"):
            provider.start_container("dockerfile:/tmp/never-registered")


# ---------------------------------------------------------------------------
# Tests: _parse_app_field
# ---------------------------------------------------------------------------
class TestParseAppField:
    def test_simple(self):
        assert (
            BlinkVMProvider._parse_app_field("app: server.app:app") == "server.app:app"
        )

    def test_missing(self):
        assert BlinkVMProvider._parse_app_field("name: test\nport: 8000") is None


# ---------------------------------------------------------------------------
# Tests: lifecycle (double-start, stop, close, context manager)
# ---------------------------------------------------------------------------
class TestLifecycle:
    def test_double_start_raises_and_preserves_existing_sandbox(
        self, provider, adapter
    ):
        provider.start_container("echo-env:latest")
        first = provider._sandbox

        with pytest.raises(RuntimeError, match="already has an active sandbox"):
            provider.start_container("other:latest")

        assert adapter.killed == 0  # existing sandbox untouched
        assert len(adapter.created) == 1  # guard fired before a second create
        assert provider._sandbox is first

    def test_stop_kills_sandbox_and_stops_proxy(self, provider, adapter):
        provider.start_container("echo-env:latest")
        provider.stop_container()
        assert adapter.killed == 1
        assert _FakeProxy.instances[0].stopped == 1
        assert provider._sandbox is None
        with pytest.raises(RuntimeError, match="no active base_url"):
            provider.base_url

    def test_stop_without_start_is_noop(self, provider, adapter):
        provider.stop_container()
        assert adapter.killed == 0

    def test_base_url_property(self, provider):
        url = provider.start_container("echo-env:latest")
        assert provider.base_url == url

    def test_context_manager_kills_on_exit(self, adapter):
        with BlinkVMProvider(_adapter=adapter) as p:
            p.start_container("echo-env:latest")
        assert adapter.killed == 1

    def test_context_manager_kills_on_exception(self, adapter):
        with pytest.raises(RuntimeError, match="boom"):
            with BlinkVMProvider(_adapter=adapter) as p:
                p.start_container("echo-env:latest")
                raise RuntimeError("boom")
        assert adapter.killed == 1

    def test_is_container_provider(self, provider):
        assert isinstance(provider, ContainerProvider)


# ---------------------------------------------------------------------------
# Tests: cleanup does not mask the original error
# ---------------------------------------------------------------------------
class TestCleanup:
    def test_cleanup_failure_does_not_mask_original_error(self, adapter):
        adapter.fail_preview = True  # original failure (after sandbox exists)
        adapter.fail_kill = True  # secondary failure during cleanup
        provider = BlinkVMProvider(_adapter=adapter)

        with pytest.raises(RuntimeError, match="preview failed"):
            provider.start_container("echo-env:latest")

        assert adapter.killed == 1  # cleanup was still attempted

    def test_create_failure_clears_secrets_without_killing(self, adapter):
        adapter.fail_create = True
        provider = BlinkVMProvider(_adapter=adapter)

        with pytest.raises(RuntimeError, match="create failed"):
            provider.start_container("echo-env:latest", env_vars={"TOKEN": "secret"})

        assert provider._redact_values == set()
        assert adapter.killed == 0  # created nothing -> deleted nothing


# ---------------------------------------------------------------------------
# Tests: wait_for_ready (health, secrets, URL non-leak)
# ---------------------------------------------------------------------------
class TestWaitForReady:
    def test_ready_when_health_200(self, provider):
        url = provider.start_container("echo-env:latest")
        with patch("requests.get", return_value=MagicMock(status_code=200)) as get:
            provider.wait_for_ready(url, timeout_s=5)
        assert get.call_args.args[0] == f"{url}/health"

    def test_dead_process_raises_without_log_by_default(self, provider, adapter):
        import requests

        adapter.dead_process = True
        adapter.log = "TOKEN=topsecret traceback"
        url = provider.start_container(
            "echo-env:latest", env_vars={"TOKEN": "topsecret"}
        )
        with patch("requests.get", side_effect=requests.ConnectionError("refused")):
            with pytest.raises(RuntimeError, match="not surfaced") as exc_info:
                provider.wait_for_ready(url, timeout_s=5)
        assert "topsecret" not in str(exc_info.value)
        assert "traceback" not in str(exc_info.value)

    def test_dead_process_surfaces_redacted_log_when_opted_in(self, adapter):
        import requests

        adapter.dead_process = True
        adapter.log = "Traceback: TOKEN=supersecret123 failed"
        provider = BlinkVMProvider(_adapter=adapter, surface_server_logs=True)
        url = provider.start_container(
            "echo-env:latest", env_vars={"TOKEN": "supersecret123"}
        )

        with patch("requests.get", side_effect=requests.ConnectionError("refused")):
            with pytest.raises(RuntimeError) as exc_info:
                provider.wait_for_ready(url, timeout_s=5)

        msg = str(exc_info.value)
        assert "supersecret123" not in msg
        assert "***" in msg

    def test_timeout_does_not_leak_url(self, provider):
        import requests

        provider.start_container("echo-env:latest")
        provider._sandbox = None  # skip the in-loop death check entirely
        url = "http://127.0.0.1:12345"
        with (
            patch("requests.get", side_effect=requests.ConnectionError("refused")),
            patch(
                "openenv.core.containers.runtime.blinkvm_provider.time.time"
            ) as mock_time,
        ):
            mock_time.side_effect = [0, 1, 100]
            with pytest.raises(TimeoutError) as exc_info:
                provider.wait_for_ready(url, timeout_s=5)
        assert url not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Tests: _DefaultBlinkVMAdapter SDK and REST shape
# ---------------------------------------------------------------------------
def _install_fake_blinkvm(monkeypatch):
    """Install a minimal fake ``blinkvm`` module pinned to the SDK shape used by
    ``_DefaultBlinkVMAdapter`` and return it for introspection."""
    blinkvm_mod = types.ModuleType("blinkvm")
    calls: dict = {"create": None}

    class CommandExitException(Exception):
        def __init__(self, stdout, stderr, exit_code):
            super().__init__("command exited")
            self.stdout = stdout
            self.stderr = stderr
            self.exit_code = exit_code

    class _FakeCommands:
        def __init__(self):
            self.calls = []

        def run(self, cmd, *, user=None, timeout=None):
            self.calls.append((cmd, user, timeout))
            if cmd == "false":
                raise CommandExitException("partial", "", 1)
            return types.SimpleNamespace(stdout="ok", stderr="", exit_code=0)

    class _FakePorts:
        def preview_url(self, port, ttl_seconds=3600):
            return f"https://{port}-sbx-xyz.blinkvm.dev/?odr_preview=t{ttl_seconds}"

    class _FakeSandboxInstance:
        def __init__(self):
            self.commands = _FakeCommands()
            self.ports = _FakePorts()
            self.killed = False

        def kill(self):
            self.killed = True

    class Sandbox:
        @staticmethod
        def create(**kwargs):
            calls["create"] = kwargs
            return _FakeSandboxInstance()

    blinkvm_mod.Sandbox = Sandbox
    blinkvm_mod.CommandExitException = CommandExitException
    blinkvm_mod._calls = calls
    monkeypatch.setitem(sys.modules, "blinkvm", blinkvm_mod)
    return blinkvm_mod


def _mock_api(monkeypatch, adapter, statuses):
    """Route the adapter's REST calls to an in-memory BlinkVM API."""
    requests_seen: list[tuple[str, str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        requests_seen.append((request.method, request.url.path, body))
        assert request.headers["authorization"] == "Bearer test-key"
        path = request.url.path
        if request.method == "POST" and path == "/v1/templates/uploads":
            return httpx.Response(
                200, json={"uploadId": "up-1", "url": "https://upload.example/x"}
            )
        if request.method == "POST" and path == "/v1/templates":
            return httpx.Response(202, json={"status": "building"})
        if path.endswith("/logs"):
            return httpx.Response(200, json={"logs": ["step 1", "step 2"]})
        if request.method == "GET" and path.startswith("/v1/templates/"):
            status = statuses.pop(0) if statuses else None
            if status is None:
                return httpx.Response(404, json={"error": "not_found"})
            return httpx.Response(200, json={"status": status})
        return httpx.Response(500)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        adapter,
        "_http",
        lambda: httpx.Client(
            base_url="https://api.test/v1",
            headers={"Authorization": "Bearer test-key"},
            transport=transport,
        ),
    )
    return requests_seen


class TestDefaultAdapter:
    def test_requires_api_key(self, monkeypatch):
        _install_fake_blinkvm(monkeypatch)
        monkeypatch.delenv("BLINK_SANDBOX_API_KEY", raising=False)
        with pytest.raises(ValueError, match="BLINK_SANDBOX_API_KEY"):
            _DefaultBlinkVMAdapter(api_key=None, api_url=None)

    def test_reads_key_and_url_from_env(self, monkeypatch):
        _install_fake_blinkvm(monkeypatch)
        monkeypatch.setenv("BLINK_SANDBOX_API_KEY", "env-key")
        monkeypatch.setenv("BLINK_SANDBOX_URL", "https://api.example/")
        adapter = _DefaultBlinkVMAdapter(api_key=None, api_url=None)
        assert adapter._api_key == "env-key"
        assert adapter._api_url == "https://api.example"

    def test_matches_sdk_shape(self, monkeypatch):
        blinkvm_mod = _install_fake_blinkvm(monkeypatch)
        adapter = _DefaultBlinkVMAdapter(api_key="k", api_url=None)

        sandbox = adapter.create_sandbox(
            template="openenv-echo-env-abc",
            timeout=600,
            envs={"A": "B"},
            extra={"metadata": {"run": "1"}},
        )
        kwargs = blinkvm_mod._calls["create"]
        assert kwargs["template"] == "openenv-echo-env-abc"
        assert kwargs["timeout"] == 600
        assert kwargs["envs"] == {"A": "B"}
        assert kwargs["api_key"] == "k"
        assert kwargs["api_url"] == "https://api.blinkvm.dev"
        assert kwargs["metadata"] == {"run": "1"}

        assert adapter.exec(sandbox, "echo hi", user="root") == "ok"
        assert sandbox.commands.calls[-1] == ("echo hi", "root", 10)
        # A non-zero exit still returns what the command printed.
        assert adapter.exec(sandbox, "false", user="root") == "partial"
        assert adapter.preview_url(sandbox, 8000, 900) == (
            "https://8000-sbx-xyz.blinkvm.dev/?odr_preview=t900"
        )
        adapter.kill(sandbox)
        assert sandbox.killed is True

    def test_template_status(self, monkeypatch):
        _install_fake_blinkvm(monkeypatch)
        adapter = _DefaultBlinkVMAdapter(api_key="test-key", api_url=None)
        _mock_api(monkeypatch, adapter, [None, "ready"])
        assert adapter.template_status("missing") is None
        assert adapter.template_status("present") == "ready"

    def test_build_from_dockerfile_text(self, monkeypatch):
        _install_fake_blinkvm(monkeypatch)
        adapter = _DefaultBlinkVMAdapter(api_key="test-key", api_url=None)
        seen = _mock_api(monkeypatch, adapter, ["building", "ready"])
        logs: list[str] = []
        with patch("openenv.core.containers.runtime.blinkvm_provider.time.sleep"):
            adapter.build_template(
                name="openenv-x-1",
                dockerfile="FROM echo-env:latest\n",
                context=None,
                cpu_count=2,
                memory_mb=2048,
                timeout=60,
                on_build_logs=logs.append,
            )
        create = [b for m, p, b in seen if m == "POST" and p == "/v1/templates"]
        assert create == [
            {
                "name": "openenv-x-1",
                "dockerfile": "FROM echo-env:latest\n",
                "cpuCount": 2,
                "memoryMB": 2048,
            }
        ]
        assert logs == ["step 1", "step 2"]  # each line forwarded once

    def test_build_uploads_context(self, monkeypatch):
        _install_fake_blinkvm(monkeypatch)
        adapter = _DefaultBlinkVMAdapter(api_key="test-key", api_url=None)
        seen = _mock_api(monkeypatch, adapter, ["ready"])
        with (
            patch("httpx.put", return_value=MagicMock(status_code=200)) as put,
            patch("openenv.core.containers.runtime.blinkvm_provider.time.sleep"),
        ):
            adapter.build_template(
                name="openenv-x-2",
                dockerfile=None,
                context=b"archive",
                cpu_count=None,
                memory_mb=None,
                timeout=60,
                on_build_logs=None,
            )
        assert put.call_args.args[0] == "https://upload.example/x"
        assert put.call_args.kwargs["content"] == b"archive"
        create = [b for m, p, b in seen if m == "POST" and p == "/v1/templates"]
        assert create == [
            {
                "name": "openenv-x-2",
                "contextUploadId": "up-1",
                "dockerfilePath": ".openenv.Dockerfile",
            }
        ]

    def test_failed_upload_does_not_leak_presigned_url(self, monkeypatch):
        _install_fake_blinkvm(monkeypatch)
        adapter = _DefaultBlinkVMAdapter(api_key="test-key", api_url=None)
        _mock_api(monkeypatch, adapter, [])
        with patch("httpx.put", return_value=MagicMock(status_code=403)):
            with pytest.raises(RuntimeError, match="HTTP 403") as exc_info:
                adapter.build_template(
                    name="openenv-x-5",
                    dockerfile=None,
                    context=b"archive",
                    cpu_count=None,
                    memory_mb=None,
                    timeout=60,
                    on_build_logs=None,
                )
        assert "upload.example" not in str(exc_info.value)

    def test_wait_for_template(self, monkeypatch):
        _install_fake_blinkvm(monkeypatch)
        adapter = _DefaultBlinkVMAdapter(api_key="test-key", api_url=None)
        seen = _mock_api(monkeypatch, adapter, ["building", "ready"])
        with patch("openenv.core.containers.runtime.blinkvm_provider.time.sleep"):
            adapter.wait_for_template(
                name="openenv-x-4", timeout=60, on_build_logs=None
            )
        assert not [p for m, p, _ in seen if m == "POST"]  # never starts a build

    def test_failed_build_raises(self, monkeypatch):
        _install_fake_blinkvm(monkeypatch)
        adapter = _DefaultBlinkVMAdapter(api_key="test-key", api_url=None)
        _mock_api(monkeypatch, adapter, ["failed"])
        with patch("openenv.core.containers.runtime.blinkvm_provider.time.sleep"):
            with pytest.raises(RuntimeError, match="failed to build"):
                adapter.build_template(
                    name="openenv-x-3",
                    dockerfile="FROM bad\n",
                    context=None,
                    cpu_count=None,
                    memory_mb=None,
                    timeout=60,
                    on_build_logs=None,
                )
