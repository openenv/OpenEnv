# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for Kosa8Provider.

Provider-behavior tests inject a duck-typed fake adapter (``_adapter=``), so
they run without ``pip install openenv[kosa8]``. ``TestDefaultAdapter``
installs a fake ``kosa8`` module that records the calls the real
``_DefaultKosa8Adapter`` makes, and ``TestRealSdkShape`` checks those method
names and keyword arguments against the installed ``kosa8`` SDK, so SDK churn
shows up as a test failure.
"""

from __future__ import annotations

import inspect
import sys
import types
from unittest.mock import patch

import pytest
import requests
from openenv.core.containers.runtime.kosa8_provider import (
    _DefaultKosa8Adapter,
    _LocalAuthProxy,
    _preview_host,
    Kosa8Provider,
)
from openenv.core.containers.runtime.providers import ContainerProvider

_HOST = "p-abc123def456.preview.kosa8.test"
_TOKEN = "kpt_secret_token"
_YAML = "spec_version: 1\nname: echo_env\napp: server.app:app\nport: 8000\n"


class _FakeJob:
    def __init__(self, cmd: str):
        self.cmd = cmd


class _FakeSandbox:
    def __init__(self, n: int):
        self.id = f"sbx_fake{n}"


class _FakeAdapter:
    def __init__(self):
        self.created: list[dict] = []
        self.execs: list[str] = []
        self.background: list[str] = []
        self.previews: list[dict] = []
        self.deleted: list[str] = []
        self.has_yaml = True
        self.yaml_path = "/app/env/openenv.yaml"
        self.yaml = _YAML
        self.preview = {"host": _HOST, "token": _TOKEN, "port": 8000}
        self.job = {"state": "running", "exit": None, "output": ""}
        self.fail_create = False
        self.fail_preview = False
        self.fail_delete = False

    def create_sandbox(self, *, image, size, ttl_s, env, labels, egress, extra):
        if self.fail_create:
            raise RuntimeError("create failed")
        box = _FakeSandbox(len(self.created))
        self.created.append(
            {
                "image": image,
                "size": size,
                "ttl_s": ttl_s,
                "env": env,
                "labels": labels,
                "egress": egress,
                "extra": extra,
                "sandbox": box,
            }
        )
        return box

    def exec(self, sandbox, command, *, timeout_s=30):
        self.execs.append(command)
        if command.startswith("test -f /app/env/openenv.yaml"):
            found = self.has_yaml and self.yaml_path == "/app/env/openenv.yaml"
            return "found\n" if found else ""
        if command.startswith("find /app"):
            return f"{self.yaml_path}\n" if self.has_yaml else ""
        if command.startswith("cat "):
            return self.yaml
        return ""

    def start_background(self, sandbox, command):
        self.background.append(command)
        return _FakeJob(command)

    def job_state(self, job):
        return dict(self.job)

    def open_preview(self, sandbox, port, *, public, expires_in_s):
        if self.fail_preview:
            raise RuntimeError("preview failed")
        self.previews.append(
            {"port": port, "public": public, "expires_in_s": expires_in_s}
        )
        return dict(self.preview)

    def delete(self, sandbox):
        if self.fail_delete:
            raise RuntimeError("delete failed")
        self.deleted.append(sandbox.id)


class _FakeProxy:
    started: list["_FakeProxy"] = []

    def __init__(self, *, host, headers):
        self.host = host
        self.headers = headers
        self.stopped = False
        _FakeProxy.started.append(self)

    def start(self):
        return "http://127.0.0.1:4242"

    def stop(self):
        self.stopped = True


@pytest.fixture
def adapter():
    return _FakeAdapter()


@pytest.fixture(autouse=True)
def fake_proxy():
    _FakeProxy.started = []
    with patch(
        "openenv.core.containers.runtime.kosa8_provider._LocalAuthProxy", _FakeProxy
    ):
        yield _FakeProxy


@pytest.fixture
def provider(adapter):
    return Kosa8Provider(image="registry.example/echo-env:latest", _adapter=adapter)


class TestConstruction:
    def test_is_container_provider(self, provider):
        assert isinstance(provider, ContainerProvider)

    def test_default_adapter_not_built_when_injected(self, adapter):
        with patch(
            "openenv.core.containers.runtime.kosa8_provider._DefaultKosa8Adapter"
        ) as default:
            Kosa8Provider(_adapter=adapter)
        default.assert_not_called()

    def test_missing_sdk_raises_at_construction(self):
        with patch.dict(sys.modules, {"kosa8": None}):
            with pytest.raises(ImportError):
                Kosa8Provider()


class TestStartContainer:
    def test_private_preview_returns_loopback_proxy(self, provider, adapter):
        url = provider.start_container()
        assert url == "http://127.0.0.1:4242"
        proxy = _FakeProxy.started[0]
        assert proxy.host == _HOST
        assert proxy.headers == {"X-Kosa8-Preview-Token": _TOKEN}
        assert adapter.previews[0]["public"] is False

    def test_public_preview_returns_https_url(self, adapter):
        provider = Kosa8Provider(image="img", public=True, _adapter=adapter)
        assert provider.start_container() == f"https://{_HOST}"
        assert adapter.previews[0]["public"] is True
        assert _FakeProxy.started == []

    def test_create_arguments(self, adapter):
        provider = Kosa8Provider(
            image="img",
            size="2x4",
            ttl_s=900,
            egress={"internet": False},
            labels={"run": "r1"},
            _adapter=adapter,
        )
        provider.start_container(env_vars={"A": "1"}, region="eu")
        created = adapter.created[0]
        assert created["image"] == "img"
        assert created["size"] == "2x4"
        assert created["ttl_s"] == 900
        assert created["egress"] == {"internet": False}
        assert created["env"] == {"A": "1"}
        assert created["labels"] == {"run": "r1", "openenv": "1"}
        assert created["extra"] == {"region": "eu"}

    def test_defaults(self, provider, adapter):
        provider.start_container()
        created = adapter.created[0]
        assert created["size"] == "1x2"
        assert created["ttl_s"] == 3600
        assert created["egress"] is None
        assert created["env"] is None
        assert created["labels"] == {"openenv": "1"}

    def test_start_image_overrides_constructor_image(self, provider, adapter):
        provider.start_container("other:latest")
        assert adapter.created[0]["image"] == "other:latest"

    def test_constructor_env_vars_used_when_start_omits_them(self, adapter):
        provider = Kosa8Provider(image="img", env_vars={"K": "v"}, _adapter=adapter)
        provider.start_container()
        assert adapter.created[0]["env"] == {"K": "v"}

    def test_requires_image(self, adapter):
        with pytest.raises(ValueError, match="requires an image"):
            Kosa8Provider(_adapter=adapter).start_container()
        assert adapter.created == []

    @pytest.mark.parametrize("port", [0, 70000, True, "8000"])
    def test_bad_port_rejected(self, provider, adapter, port):
        with pytest.raises(ValueError, match="port"):
            provider.start_container(port=port)
        assert adapter.created == []

    def test_custom_port_used_for_server_and_preview(self, provider, adapter):
        provider.start_container(port=9000)
        assert "--port 9000" in adapter.background[0]
        assert adapter.previews[0]["port"] == 9000

    def test_preview_expiry_follows_ttl(self, adapter):
        Kosa8Provider(image="i", ttl_s=900, _adapter=adapter).start_container()
        Kosa8Provider(image="i", ttl_s=30 * 86400, _adapter=adapter).start_container()
        Kosa8Provider(image="i", ttl_s=None, _adapter=adapter).start_container()
        expiries = [p["expires_in_s"] for p in adapter.previews]
        assert expiries == [900, 7 * 86400, 3600]

    def test_second_start_raises(self, provider, adapter):
        provider.start_container()
        with pytest.raises(RuntimeError, match="already has an active sandbox"):
            provider.start_container()
        assert len(adapter.created) == 1

    def test_sandbox_id(self, provider):
        assert provider.sandbox_id is None
        provider.start_container()
        assert provider.sandbox_id == "sbx_fake0"


class TestServerCommand:
    def test_discovered_from_openenv_yaml(self, provider, adapter):
        provider.start_container()
        assert adapter.background == [
            "cd /app/env && exec python -m uvicorn server.app:app "
            "--host 0.0.0.0 --port 8000"
        ]

    def test_found_outside_modern_layout(self, provider, adapter):
        adapter.yaml_path = "/app/my env/openenv.yaml"
        provider.start_container()
        assert adapter.background[0].startswith("cd '/app/my env' && ")

    def test_app_is_quoted(self, provider, adapter):
        adapter.yaml = "app: 'server.app:app; rm -rf /'\n"
        provider.start_container()
        assert "'server.app:app; rm -rf /'" in adapter.background[0]

    def test_explicit_cmd_skips_discovery(self, adapter):
        provider = Kosa8Provider(image="i", cmd="server --port 8000", _adapter=adapter)
        provider.start_container()
        assert adapter.background == ["server --port 8000"]
        assert adapter.execs == []

    def test_kwargs_cmd_overrides_constructor(self, adapter):
        provider = Kosa8Provider(image="i", cmd="a", _adapter=adapter)
        provider.start_container(cmd="b")
        assert adapter.background == ["b"]
        assert "cmd" not in adapter.created[0]["extra"]

    def test_no_yaml_raises_and_cleans_up(self, provider, adapter):
        adapter.has_yaml = False
        with pytest.raises(ValueError, match="openenv.yaml"):
            provider.start_container()
        assert adapter.deleted == ["sbx_fake0"]

    def test_yaml_without_app_raises(self, provider, adapter):
        adapter.yaml = "name: x\n"
        with pytest.raises(ValueError, match="'app'"):
            provider.start_container()
        assert adapter.deleted == ["sbx_fake0"]


class TestPreviewChecks:
    @pytest.mark.parametrize(
        "host",
        [
            None,
            "",
            "https://h.example",
            "h.example/path",
            "h.example?kosa8_preview=x",
            "user@h.example",
            "h.example:80",
            "127.0.0.1",
            "localhost",
        ],
    )
    def test_bad_host_rejected_without_echoing_it(self, host):
        with pytest.raises(RuntimeError) as err:
            _preview_host({"host": host})
        if host:
            assert host not in str(err.value)

    def test_bad_host_cleans_up(self, provider, adapter):
        adapter.preview = {"host": "evil.example/x", "token": _TOKEN}
        with pytest.raises(RuntimeError):
            provider.start_container()
        assert adapter.deleted == ["sbx_fake0"]

    def test_private_preview_without_token_cleans_up(self, provider, adapter):
        adapter.preview = {"host": _HOST}
        with pytest.raises(RuntimeError, match="without a token"):
            provider.start_container()
        assert adapter.deleted == ["sbx_fake0"]

    def test_token_not_in_errors(self, provider, adapter):
        adapter.preview = {"host": "x/y", "token": _TOKEN}
        with pytest.raises(RuntimeError) as err:
            provider.start_container()
        assert _TOKEN not in str(err.value)


class TestCleanup:
    def test_create_failure_deletes_nothing(self, provider, adapter):
        adapter.fail_create = True
        with pytest.raises(RuntimeError, match="create failed"):
            provider.start_container()
        assert adapter.deleted == []
        assert provider.sandbox_id is None

    def test_preview_failure_deletes_sandbox(self, provider, adapter):
        adapter.fail_preview = True
        with pytest.raises(RuntimeError, match="preview failed"):
            provider.start_container()
        assert adapter.deleted == ["sbx_fake0"]

    def test_cleanup_failure_does_not_mask_root_cause(self, provider, adapter):
        adapter.fail_preview = True
        adapter.fail_delete = True
        with pytest.raises(RuntimeError, match="preview failed"):
            provider.start_container()

    def test_stop_deletes_sandbox_and_stops_proxy(self, provider, adapter):
        provider.start_container()
        provider.stop_container()
        assert adapter.deleted == ["sbx_fake0"]
        assert _FakeProxy.started[0].stopped
        assert provider.sandbox_id is None
        with pytest.raises(RuntimeError, match="no active base_url"):
            provider.base_url

    def test_stop_is_idempotent(self, provider, adapter):
        provider.stop_container()
        provider.start_container()
        provider.stop_container()
        provider.stop_container()
        assert adapter.deleted == ["sbx_fake0"]

    def test_restart_after_stop(self, provider, adapter):
        provider.start_container()
        provider.stop_container()
        provider.start_container()
        assert len(adapter.created) == 2

    def test_context_manager_deletes(self, adapter):
        with Kosa8Provider(image="i", _adapter=adapter) as provider:
            provider.start_container()
        assert adapter.deleted == ["sbx_fake0"]

    def test_close_deletes(self, provider, adapter):
        provider.start_container()
        provider.close()
        assert adapter.deleted == ["sbx_fake0"]


class TestWaitForReady:
    def test_returns_on_health_200(self, provider):
        url = provider.start_container()
        ok = types.SimpleNamespace(status_code=200)
        with patch("requests.get", return_value=ok) as get:
            provider.wait_for_ready(url, timeout_s=5)
        get.assert_called_once_with(
            f"{url}/health", timeout=5.0, proxies={"http": None, "https": None}
        )

    def test_non_loopback_url_uses_environment_proxies(self, provider):
        ok = types.SimpleNamespace(status_code=200)
        with patch("requests.get", return_value=ok) as get:
            provider.wait_for_ready("https://p-1.example.dev", timeout_s=5)
        get.assert_called_once_with(
            "https://p-1.example.dev/health", timeout=5.0, proxies=None
        )

    def test_dead_server_raises_without_log(self, provider, adapter):
        url = provider.start_container(env_vars={"TOKEN": "s3cret"})
        adapter.job = {"state": "exited", "exit": 1, "output": "boom s3cret"}
        with patch("requests.get", side_effect=requests.ConnectionError()):
            with pytest.raises(RuntimeError, match="exited during startup") as err:
                provider.wait_for_ready(url, timeout_s=5)
        assert "boom" not in str(err.value)

    def test_dead_server_log_surfaced_redacted_when_opted_in(self, adapter):
        provider = Kosa8Provider(image="i", surface_server_logs=True, _adapter=adapter)
        url = provider.start_container(env_vars={"TOKEN": "s3cret"})
        adapter.job = {"state": "exited", "exit": 1, "output": "boom s3cret"}
        with patch("requests.get", side_effect=requests.ConnectionError()):
            with pytest.raises(RuntimeError) as err:
                provider.wait_for_ready(url, timeout_s=5)
        assert "boom ***" in str(err.value)
        assert "s3cret" not in str(err.value)

    def test_timeout_does_not_include_url(self, adapter):
        provider = Kosa8Provider(image="i", public=True, _adapter=adapter)
        url = provider.start_container()
        bad = types.SimpleNamespace(status_code=502)
        with patch("requests.get", return_value=bad), patch("time.sleep"):
            with pytest.raises(TimeoutError) as err:
                provider.wait_for_ready(url, timeout_s=0.01)
        assert _HOST not in str(err.value)


def _install_fake_kosa8() -> dict:
    """A fake ``kosa8`` module recording what ``_DefaultKosa8Adapter`` calls."""
    calls: dict = {}

    class _Previews:
        def create(self, port, *, public=None, expires_in_s=None, **kw):
            calls["preview"] = {"port": port, "public": public, "expires": expires_in_s}
            return {"host": _HOST, "token": _TOKEN}

    class _Job:
        def status(self):
            calls["status"] = True
            return {"state": "running"}

    class _Box:
        id = "sbx_1"
        previews = _Previews()

        def exec(self, cmd, *, timeout_s=None):
            calls["exec"] = (cmd, timeout_s)
            return types.SimpleNamespace(stdout="out", stderr="", exit_code=0)

        def exec_background(self, cmd):
            calls["background"] = cmd
            return _Job()

        def delete(self):
            calls["delete"] = True

    class _Sandboxes:
        def create(self, **kwargs):
            calls["create"] = kwargs
            return _Box()

    class _Cloud:
        def __init__(self, api_key=None, *, base_url=None):
            calls["cloud"] = {"api_key": api_key, "base_url": base_url}
            self.sandboxes = _Sandboxes()

    module = types.ModuleType("kosa8")
    module.Cloud = _Cloud
    sys.modules["kosa8"] = module
    return calls


@pytest.fixture
def fake_kosa8():
    saved = sys.modules.get("kosa8")
    calls = _install_fake_kosa8()
    yield calls
    if saved is None:
        sys.modules.pop("kosa8", None)
    else:
        sys.modules["kosa8"] = saved


class TestDefaultAdapter:
    def test_credentials_passed_through(self, fake_kosa8):
        _DefaultKosa8Adapter(api_key="k8_x", cloud_url="https://api.example")
        assert fake_kosa8["cloud"] == {
            "api_key": "k8_x",
            "base_url": "https://api.example",
        }

    def test_none_credentials_left_to_sdk(self, fake_kosa8):
        _DefaultKosa8Adapter(api_key=None, cloud_url=None)
        assert fake_kosa8["cloud"] == {"api_key": None, "base_url": None}

    def test_create_kwargs(self, fake_kosa8):
        adapter = _DefaultKosa8Adapter(api_key=None, cloud_url=None)
        adapter.create_sandbox(
            image="img",
            size="1x2",
            ttl_s=900,
            env={"A": "1"},
            labels={"openenv": "1"},
            egress={"internet": False},
            extra={"region": "eu"},
        )
        assert fake_kosa8["create"] == {
            "image": "img",
            "size": "1x2",
            "ttl_s": 900,
            "env": {"A": "1"},
            "labels": {"openenv": "1"},
            "egress": {"internet": False},
            "region": "eu",
            "sleep_after_s": 0,
            "on_timeout": "delete",
        }

    def test_extra_cannot_override_safety_defaults(self, fake_kosa8):
        adapter = _DefaultKosa8Adapter(api_key=None, cloud_url=None)
        adapter.create_sandbox(
            image="img",
            size=None,
            ttl_s=None,
            env=None,
            labels={"openenv": "1"},
            egress=None,
            extra={
                "labels": {"team": "rl", "openenv": "0"},
                "sleep_after_s": 0,
                "on_timeout": "delete",
                "image": "other",
            },
        )
        create = fake_kosa8["create"]
        assert create["labels"] == {"team": "rl", "openenv": "1"}
        assert create["sleep_after_s"] == 0
        assert create["on_timeout"] == "delete"
        assert create["image"] == "img"

    @pytest.mark.parametrize("extra", [{"sleep_after_s": 300}, {"on_timeout": "sleep"}])
    def test_extra_enabling_sleep_rejected(self, fake_kosa8, extra):
        adapter = _DefaultKosa8Adapter(api_key=None, cloud_url=None)
        with pytest.raises(ValueError, match="mid-episode"):
            adapter.create_sandbox(
                image="img",
                size=None,
                ttl_s=None,
                env=None,
                labels={"openenv": "1"},
                egress=None,
                extra=extra,
            )
        assert "create" not in fake_kosa8

    def test_create_omits_unset_options(self, fake_kosa8):
        adapter = _DefaultKosa8Adapter(api_key=None, cloud_url=None)
        adapter.create_sandbox(
            image="img",
            size=None,
            ttl_s=None,
            env=None,
            labels={"openenv": "1"},
            egress=None,
            extra={},
        )
        assert set(fake_kosa8["create"]) == {
            "image",
            "labels",
            "sleep_after_s",
            "on_timeout",
        }

    def test_exec_background_preview_delete(self, fake_kosa8):
        adapter = _DefaultKosa8Adapter(api_key=None, cloud_url=None)
        box = adapter.create_sandbox(
            image="i", size=None, ttl_s=None, env=None, labels={}, egress=None, extra={}
        )
        assert adapter.exec(box, "echo hi", timeout_s=10) == "out"
        assert fake_kosa8["exec"] == ("echo hi", 10)
        job = adapter.start_background(box, "server")
        assert fake_kosa8["background"] == "server"
        assert adapter.job_state(job) == {"state": "running"}
        preview = adapter.open_preview(box, 8000, public=False, expires_in_s=900)
        assert preview["host"] == _HOST
        assert fake_kosa8["preview"] == {"port": 8000, "public": False, "expires": 900}
        adapter.delete(box)
        assert fake_kosa8["delete"] is True


class TestRealSdkShape:
    """Pin the method names and keyword arguments against the installed SDK."""

    @pytest.fixture
    def sdk(self):
        return pytest.importorskip("kosa8")

    @staticmethod
    def _params(func) -> set[str]:
        return set(inspect.signature(func).parameters)

    def test_cloud_constructor(self, sdk):
        assert {"api_key", "base_url"} <= self._params(sdk.Cloud.__init__)

    def test_sandboxes_create(self, sdk):
        from kosa8.cloud import CloudSandboxes

        assert {
            "image",
            "size",
            "ttl_s",
            "env",
            "labels",
            "egress",
            "sleep_after_s",
            "on_timeout",
        } <= self._params(CloudSandboxes.create)

    def test_sandbox_methods(self, sdk):
        from kosa8.cloud import CloudSandbox

        assert "timeout_s" in self._params(CloudSandbox.exec)
        assert "cmd" in self._params(CloudSandbox.exec_background)
        assert callable(CloudSandbox.delete)
        assert isinstance(inspect.getattr_static(CloudSandbox, "previews"), property)

    def test_previews_create(self, sdk):
        from kosa8.cloud_features import CloudBackgroundExec, CloudPreviews

        assert {"port", "public", "expires_in_s"} <= self._params(CloudPreviews.create)
        assert callable(CloudBackgroundExec.status)


class TestLocalAuthProxy:
    def test_adds_token_and_strips_hop_headers(self, fake_proxy):
        seen = {}

        def fake_request(method, url, **kwargs):
            seen.update(method=method, url=url, **kwargs)
            resp = requests.Response()
            resp.status_code = 200
            resp._content = b'{"status":"healthy"}'
            resp.headers["Content-Type"] = "application/json"
            resp.headers["Connection"] = "close"
            return resp

        proxy = _LocalAuthProxy(host=_HOST, headers={"X-Kosa8-Preview-Token": _TOKEN})
        base = proxy.start()
        try:
            assert base.startswith("http://127.0.0.1:")
            with patch("requests.request", side_effect=fake_request):
                r = requests.get(f"{base}/health?x=1", timeout=5)
            assert r.status_code == 200
            assert r.json() == {"status": "healthy"}
            assert seen["url"] == f"https://{_HOST}/health?x=1"
            assert seen["headers"]["X-Kosa8-Preview-Token"] == _TOKEN
            assert seen["allow_redirects"] is False
        finally:
            proxy.stop()

    def test_upstream_redirect_rejected(self, fake_proxy):
        def redirect(method, url, **kwargs):
            resp = requests.Response()
            resp.status_code = 302
            resp._content = b""
            resp.headers["Location"] = "http://elsewhere.example/"
            return resp

        proxy = _LocalAuthProxy(host=_HOST, headers={"X-Kosa8-Preview-Token": _TOKEN})
        base = proxy.start()
        try:
            with patch("requests.request", side_effect=redirect):
                r = requests.get(f"{base}/health", timeout=5)
            assert r.status_code == 502
        finally:
            proxy.stop()
