# SPDX-License-Identifier: BSD-3-Clause

"""kosa8 Cloud provider for running OpenEnv environments in kosa8 sandboxes.

Requires the ``kosa8`` SDK: ``pip install openenv[kosa8]``.

The provider boots an OpenEnv environment image as a kosa8 Cloud sandbox (a
microVM), starts the server inside it, and opens the server port as a kosa8
preview: an ``https://`` URL that proxies HTTP and the ``/ws`` WebSocket
upgrade.

A preview is private by default: every request needs the preview token in an
``X-Kosa8-Preview-Token`` header. ``EnvClient`` sends no such header, so for a
private preview ``start_container()`` returns the URL of a loopback proxy
(``http://127.0.0.1:<port>``) that adds the header and forwards HTTP and
WebSocket traffic to the ``https``/``wss`` preview, the same way
``HFSandboxProvider`` handles its auth headers. With ``public=True`` the
preview needs no token and the ``https://`` URL is returned directly; anyone
who holds that URL can drive the environment.
"""

from __future__ import annotations

import asyncio
import logging
import shlex
import socket
import threading
import time
from contextlib import suppress
from typing import Any, Dict
from urllib.parse import urlparse

import requests
import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

from ._server_config import parse_openenv_app_field
from .providers import ContainerProvider

logger = logging.getLogger(__name__)

_DEFAULT_PORT = 8000
_DEFAULT_SIZE = "1x2"
_DEFAULT_TTL_S = 3600
_PREVIEW_MIN_S = 60
_PREVIEW_MAX_S = 7 * 24 * 3600
_TOKEN_HEADER = "X-Kosa8-Preview-Token"
_LABEL_KEY = "openenv"
_MAX_WS_MESSAGE_SIZE = 100 * 1024 * 1024
_HOP_BY_HOP_HEADERS = {
    "connection",
    "content-encoding",
    "content-length",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def _preview_host(preview: Dict[str, Any]) -> str:
    """Return the preview's bare host name, refusing anything else.

    The URL kosa8 returns for a private preview carries the token in its query
    string, so the provider builds its own URL from ``host`` instead. The host
    is never included in errors: for a public preview it is the credential.
    """
    host = preview.get("host")
    if (
        not isinstance(host, str)
        or not host
        or any(c in host for c in "/?#@: \t\r\n")
        or host.startswith(("127.", "localhost"))
    ):
        raise RuntimeError(
            "kosa8 returned a preview without a usable host name. Refusing to "
            "build a base_url from it."
        )
    return host


def _require_secure_url(url: str) -> str:
    """Enforce https/wss transport (RFC 002 security invariant S1)."""
    if not isinstance(url, str) or not url.lower().startswith("https://"):
        raise RuntimeError(
            "kosa8 preview URL is not https. OpenEnv requires an https/wss "
            "base_url so EnvClient traffic is encrypted. Refusing to connect "
            "over plaintext."
        )
    return url


def _find_available_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return sock.getsockname()[1]


class _LocalAuthProxy:
    """Loopback proxy that adds the kosa8 preview token to every request.

    Adapted from ``hf_sandbox_provider._LocalAuthProxy``; keep the copies
    aligned. Only the upstream (``https``/``wss``) leg leaves the machine; the
    loopback leg is plaintext on ``127.0.0.1``.

    Limitations: bodies are buffered (a streamed upstream response such as
    SSE is withheld until it ends), only text frames are relayed upstream
    (binary client frames and close codes are not forwarded), and upstream
    redirects are rejected. EnvClient uses none of these.
    """

    def __init__(self, *, host: str, headers: dict[str, str]):
        self._host = host
        self._headers = headers
        self.port = _find_available_port()
        self._server: Any = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> str:
        app = FastAPI()
        target_http = f"https://{self._host}"
        target_ws = f"wss://{self._host}"

        @app.api_route(
            "/{path:path}",
            methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        )
        async def proxy_http(path: str, request: Request) -> Response:
            target = f"{target_http}/{path}"
            if request.url.query:
                target = f"{target}?{request.url.query}"
            headers = dict(self._headers)
            content_type = request.headers.get("content-type")
            if content_type is not None:
                headers["Content-Type"] = content_type
            body = await request.body()
            try:
                upstream = await asyncio.to_thread(
                    requests.request,
                    request.method,
                    target,
                    data=body,
                    headers=headers,
                    timeout=60.0,
                    allow_redirects=False,
                )
            except requests.RequestException:
                return Response(
                    content=b"upstream kosa8 preview unreachable", status_code=502
                )
            if 300 <= upstream.status_code < 400:
                # Following a redirect would replay the body and the token to
                # another origin and could downgrade https to http.
                return Response(
                    content=b"upstream kosa8 preview redirected; rejected",
                    status_code=502,
                )
            response_headers = {
                key: value
                for key, value in upstream.headers.items()
                if key.lower() not in _HOP_BY_HOP_HEADERS
            }
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                headers=response_headers,
            )

        @app.websocket("/{path:path}")
        async def proxy_websocket(path: str, websocket: WebSocket) -> None:
            target = f"{target_ws}/{path}"
            if websocket.url.query:
                target = f"{target}?{websocket.url.query}"
            try:
                upstream = await self._connect_upstream_websocket(target)
            except Exception:
                # Never propagate the upstream exception: it can embed the
                # target URL. Deny generically instead.
                logger.warning("kosa8 preview WebSocket upstream handshake failed")
                with suppress(Exception):
                    await websocket.close(code=1011)
                return
            await websocket.accept()
            try:
                to_upstream = asyncio.create_task(
                    self._client_to_upstream(websocket, upstream)
                )
                to_client = asyncio.create_task(
                    self._upstream_to_client(websocket, upstream)
                )
                done, pending = await asyncio.wait(
                    {to_upstream, to_client}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                for task in done:
                    with suppress(ConnectionClosed, WebSocketDisconnect):
                        task.result()
            finally:
                with suppress(Exception):
                    await upstream.close()

        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        while not self._server.started:
            if not self._thread.is_alive():
                raise RuntimeError("kosa8 preview auth proxy failed to start")
            time.sleep(0.05)
        return self.base_url

    async def _connect_upstream_websocket(self, target: str) -> Any:
        last_error: Exception | None = None
        for _ in range(5):
            connector = ws_connect(
                target,
                additional_headers=dict(self._headers),
                max_size=_MAX_WS_MESSAGE_SIZE,
                compression=None,
            )
            # Never follow handshake redirects: websockets replays
            # additional_headers to the redirect target, which would leak the
            # token to another origin.
            connector.process_redirect = lambda exc: exc
            try:
                return await connector
            except Exception as exc:
                last_error = exc
                await asyncio.sleep(0.5)
        assert last_error is not None
        raise last_error

    async def _client_to_upstream(self, websocket: Any, upstream: Any) -> None:
        async for message in websocket.iter_text():
            await upstream.send(message)

    async def _upstream_to_client(self, websocket: Any, upstream: Any) -> None:
        async for message in upstream:
            if isinstance(message, bytes):
                await websocket.send_bytes(message)
            else:
                await websocket.send_text(message)

    def stop(self) -> None:
        """Shut the proxy down. Raises `RuntimeError` if the thread will not
        exit; the handles are then kept so a later call can retry."""
        if self._server is None or self._thread is None:
            return
        self._server.should_exit = True
        self._server.force_exit = True
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            raise RuntimeError("kosa8 preview auth proxy did not stop")
        self._server = None
        self._thread = None


class _DefaultKosa8Adapter:
    """Thin adapter over the ``kosa8`` SDK (``kosa8.Cloud``).

    The provider talks to this private adapter instead of spreading SDK details
    through its own logic; tests inject a duck-typed fake in its place, and a
    fake ``kosa8`` module pins the SDK method names and keyword arguments used
    here.
    """

    def __init__(self, *, api_key: str | None, cloud_url: str | None):
        import kosa8

        # None lets the SDK read KOSA8_API_KEY / KOSA8_CLOUD_URL (or the key
        # `kosa8 login` saved) itself.
        self._cloud = kosa8.Cloud(api_key=api_key, base_url=cloud_url)

    def create_sandbox(
        self,
        *,
        image: str,
        size: str | None,
        ttl_s: int | None,
        env: dict[str, str] | None,
        labels: dict[str, str],
        egress: dict[str, Any] | None,
        extra: dict[str, Any],
    ) -> Any:
        extra = dict(extra)
        # Never auto-sleep: a sleeping sandbox drops the live /ws transport
        # mid-episode, so the timeout deletes rather than sleeps. A caller's
        # kwargs cannot turn these off.
        for key, required in (("sleep_after_s", 0), ("on_timeout", "delete")):
            if key in extra and extra[key] != required:
                raise ValueError(
                    f"Kosa8Provider sets {key}={required!r}: a sleeping sandbox "
                    f"would drop the live /ws transport mid-episode"
                )
            extra.pop(key, None)
        # The caller's labels are kept; the provider's own (openenv=1) win.
        merged_labels = {**dict(extra.pop("labels", None) or {}), **labels}
        kwargs: Dict[str, Any] = {
            **extra,
            "image": image,
            "labels": merged_labels,
            "sleep_after_s": 0,
            "on_timeout": "delete",
        }
        if size is not None:
            kwargs["size"] = size
        if ttl_s is not None:
            kwargs["ttl_s"] = ttl_s
        if env:
            kwargs["env"] = dict(env)
        if egress is not None:
            kwargs["egress"] = dict(egress)
        return self._cloud.sandboxes.create(**kwargs)

    def exec(self, sandbox: Any, command: str, *, timeout_s: int = 30) -> str:
        """Run *command* through ``sh -c`` inside *sandbox*; return stdout."""
        return sandbox.exec(command, timeout_s=timeout_s).stdout or ""

    def start_background(self, sandbox: Any, command: str) -> Any:
        """Start *command* through ``sh -c``; it keeps running after return."""
        return sandbox.exec_background(command)

    def job_state(self, job: Any) -> Dict[str, Any]:
        """``state`` (``running`` or ``exited``), ``exit`` and ``output``."""
        return job.status()

    def open_preview(
        self, sandbox: Any, port: int, *, public: bool, expires_in_s: int
    ) -> Dict[str, Any]:
        return sandbox.previews.create(port, public=public, expires_in_s=expires_in_s)

    def delete(self, sandbox: Any) -> None:
        sandbox.delete()


class Kosa8Provider(ContainerProvider):
    """
    Container provider that runs environments in kosa8 Cloud sandboxes.

    ``start_container``'s ``image`` is an OCI registry image (for example
    ``"ghcr.io/openenv/openenv-echo-env:latest"``) that kosa8 Cloud pulls and
    boots as a microVM. The image's ``CMD`` is not run: the provider starts the
    server itself, from ``openenv.yaml`` (``/app/env/openenv.yaml`` or found
    under ``/app``) unless ``cmd`` is given, and opens the server port as a
    kosa8 preview.

    The environment runs untrusted code, so the provider is secure by default:
    the preview is private (token-gated) unless ``public=True``, the token and
    preview host are never put in errors or logs, the kosa8 API key never
    enters the sandbox, server output is withheld from errors unless
    ``surface_server_logs=True``, and every sandbox gets a size and a lifetime
    (``ttl_s``) after which kosa8 deletes it.

    Only one sandbox is active per provider: calling ``start_container`` again
    before ``stop_container()``/``close()`` raises ``RuntimeError``.

    Example:
        ```python
        from echo_env import EchoEnv
        from openenv.core.containers.runtime.kosa8_provider import Kosa8Provider

        provider = Kosa8Provider(image="ghcr.io/openenv/openenv-echo-env:latest")
        base_url = provider.start_container()
        provider.wait_for_ready(base_url)
        with EchoEnv(base_url=base_url, provider=provider).sync() as env:
            env.reset()
        # sandbox deleted on exit
        ```
    """

    def __init__(
        self,
        *,
        image: str | None = None,
        env_vars: dict[str, str] | None = None,
        api_key: str | None = None,
        cloud_url: str | None = None,
        size: str | None = _DEFAULT_SIZE,
        ttl_s: int | None = _DEFAULT_TTL_S,
        egress: dict[str, Any] | None = None,
        labels: dict[str, str] | None = None,
        cmd: str | None = None,
        public: bool = False,
        surface_server_logs: bool = False,
        _adapter: Any = None,
    ):
        """
        Args:
            image (`str`, *optional*):
                OCI image to boot when ``start_container()`` is called without
                one.
            env_vars (`dict`, *optional*):
                Environment variables for the server when ``start_container()``
                is called without ``env_vars``. kosa8 never logs or returns
                them.
            api_key (`str`, *optional*):
                kosa8 Cloud API key. Defaults to ``KOSA8_API_KEY``, then the
                key ``kosa8 login`` saved. It stays in this process and never
                enters the sandbox.
            cloud_url (`str`, *optional*):
                kosa8 Cloud API address. Defaults to ``KOSA8_CLOUD_URL``, then
                ``https://api.kosa8.com``.
            size (`str`, *optional*, defaults to `"1x2"`):
                vCPUs x GiB of memory: ``0.25x0.5``, ``0.5x1``, ``1x2``,
                ``2x4``, ``4x8``, ``8x16`` or ``16x32``.
            ttl_s (`int`, *optional*, defaults to `3600`):
                Sandbox lifetime in seconds (60 s to 90 days). kosa8 deletes
                the sandbox when it runs out, so a crashed trainer cannot leave
                it running. The preview token expires at the same time (at
                most 7 days). `None` uses the organization's default.
            egress (`dict`, *optional*):
                The sandbox's network policy at boot, for example
                ``{"internet": False}`` (default-deny) or
                ``{"internet": False, "allow": ["pypi.org"]}``. `None` keeps
                the organization's policy. Cloud metadata endpoints are not
                reachable from kosa8 sandboxes whatever the policy.
            labels (`dict`, *optional*):
                Extra sandbox labels; ``openenv=1`` is always added.
            cmd (`str`, *optional*):
                Shell command that starts the server inside the sandbox. When
                omitted, it is built from ``openenv.yaml``.
            public (`bool`, *optional*, defaults to `False`):
                Open the port as a public preview and return its ``https://``
                URL directly. Anyone holding the URL can drive the
                environment, so treat it as a secret. When `False`, the
                preview is token-gated and ``start_container()`` returns a
                loopback proxy URL that adds the token.
            surface_server_logs (`bool`, *optional*, defaults to `False`):
                Include a redacted, bounded excerpt of the server output in a
                startup-crash error. Off by default because untrusted server
                code can print secrets.
        """
        self._image = image
        self._env_vars = env_vars
        self._size = size
        self._ttl_s = ttl_s
        self._egress = egress
        self._labels = dict(labels or {})
        self._cmd = cmd
        self._public = public
        self._surface_server_logs = surface_server_logs
        self._sandbox: Any = None
        self._job: Any = None
        self._proxy: _LocalAuthProxy | None = None
        self._base_url: str | None = None
        self._redact_values: set[str] = set()

        if _adapter is None:
            # Import eagerly (inside the adapter) so SDK and credential errors
            # surface at construction.
            self._adapter: Any = _DefaultKosa8Adapter(
                api_key=api_key, cloud_url=cloud_url
            )
        else:
            self._adapter = _adapter

    @property
    def sandbox_id(self) -> str | None:
        """Id of the active sandbox (``sbx_...``), or `None`."""
        return getattr(self._sandbox, "id", None)

    def _find_openenv_yaml(self) -> str | None:
        out = self._adapter.exec(
            self._sandbox, "test -f /app/env/openenv.yaml && echo found"
        )
        if "found" in (out or ""):
            return "/app/env/openenv.yaml"
        path = self._adapter.exec(
            self._sandbox,
            "find /app -maxdepth 4 -name openenv.yaml -print 2>/dev/null | head -n 1",
        ).strip()
        if path.startswith("/"):
            return path
        return None

    def _discover_server_cmd(self, port: int) -> str:
        yaml_path = self._find_openenv_yaml()
        if yaml_path is None:
            raise ValueError(
                "Could not find openenv.yaml inside the sandbox. Pass an "
                "explicit cmd= to Kosa8Provider or start_container()."
            )
        content = self._adapter.exec(self._sandbox, f"cat {shlex.quote(yaml_path)}")
        app = parse_openenv_app_field(content)
        if app is None:
            raise ValueError(
                f"openenv.yaml at {yaml_path} has no 'app' field. Pass an "
                "explicit cmd= to Kosa8Provider or start_container()."
            )
        env_root = yaml_path.rsplit("/", 1)[0]
        return (
            f"cd {shlex.quote(env_root)} && exec python -m uvicorn "
            f"{shlex.quote(app)} --host 0.0.0.0 --port {int(port)}"
        )

    def _preview_expiry(self) -> int:
        ttl = self._ttl_s if self._ttl_s is not None else _DEFAULT_TTL_S
        return max(_PREVIEW_MIN_S, min(int(ttl), _PREVIEW_MAX_S))

    def start_container(
        self,
        image: str | None = None,
        port: int | None = None,
        env_vars: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Boot *image* in a kosa8 sandbox, start the server and return its URL.

        Args:
            image (`str`, *optional*):
                OCI registry image. May be omitted when given to the
                constructor.
            port (`int`, *optional*):
                Port the server listens on inside the sandbox (default 8000).
            env_vars (`dict`, *optional*):
                Environment variables for the server.
            **kwargs:
                ``cmd`` (`str`) overrides the server command; any other keyword
                arguments go to ``kosa8.Cloud().sandboxes.create`` (for
                example ``region``, ``disk_gb`` or ``secrets``).

        Returns:
            `str`: ``http://127.0.0.1:<port>`` (loopback proxy to a private
            preview) or, with ``public=True``, the preview's ``https://`` URL.
        """
        if self._sandbox is not None or self._proxy is not None:
            raise RuntimeError(
                "Kosa8Provider already has an active sandbox. Call "
                "stop_container() (or close()) before starting another."
            )
        server_port = _DEFAULT_PORT if port is None else port
        if (
            not isinstance(server_port, int)
            or isinstance(server_port, bool)
            or not 1 <= server_port <= 65535
        ):
            raise ValueError(f"port must be 1 to 65535, got {port!r}")

        effective_image = image if image is not None else self._image
        if not effective_image:
            raise ValueError(
                "Kosa8Provider requires an image. Pass it to the constructor "
                "or start_container()."
            )
        effective_env = self._env_vars if env_vars is None else env_vars
        cmd = kwargs.pop("cmd", None) or self._cmd

        self._redact_values = {v for v in (effective_env or {}).values() if v}
        try:
            self._sandbox = self._adapter.create_sandbox(
                image=effective_image,
                size=self._size,
                ttl_s=self._ttl_s,
                env=effective_env,
                labels={**self._labels, _LABEL_KEY: "1"},
                egress=self._egress,
                extra=kwargs,
            )
        except Exception:
            # kosa8.Cloud().sandboxes.create deletes a sandbox it made but
            # could not hand back, so there is nothing to clean up here.
            self._redact_values = set()
            raise

        try:
            if cmd is None:
                cmd = self._discover_server_cmd(server_port)
            self._job = self._adapter.start_background(self._sandbox, cmd)
            preview = self._adapter.open_preview(
                self._sandbox,
                server_port,
                public=self._public,
                expires_in_s=self._preview_expiry(),
            )
            host = _preview_host(preview)
            if self._public:
                self._base_url = _require_secure_url(f"https://{host}")
            else:
                token = preview.get("token")
                if not isinstance(token, str) or not token:
                    raise RuntimeError(
                        "kosa8 returned a private preview without a token."
                    )
                self._proxy = _LocalAuthProxy(host=host, headers={_TOKEN_HEADER: token})
                self._base_url = self._proxy.start()
        except Exception:
            # A cleanup failure must not mask the original error.
            with suppress(Exception):
                self.stop_container()
            raise
        return self._base_url

    def stop_container(self) -> None:
        """Stop the loopback proxy and delete the sandbox."""
        proxy_error: RuntimeError | None = None
        if self._proxy is not None:
            try:
                self._proxy.stop()
                self._proxy = None
            except RuntimeError as exc:
                proxy_error = exc
        sandbox, self._sandbox = self._sandbox, None
        self._job = None
        self._base_url = None
        self._redact_values = set()
        if sandbox is not None:
            self._adapter.delete(sandbox)
        if proxy_error is not None:
            raise proxy_error

    def close(self) -> None:
        """Stop the active sandbox (also invoked on context-manager exit)."""
        self.stop_container()

    @property
    def base_url(self) -> str:
        """URL returned by the last ``start_container``."""
        if self._base_url is None:
            raise RuntimeError(
                "Kosa8Provider has no active base_url. Start the provider "
                "before reading base_url."
            )
        return self._base_url

    def _redact(self, text: str, *, max_chars: int = 2000) -> str:
        redacted = text or ""
        for value in self._redact_values:
            redacted = redacted.replace(value, "***")
        if len(redacted) > max_chars:
            redacted = "...(truncated)...\n" + redacted[-max_chars:]
        return redacted

    def _server_died_message(self, state: Dict[str, Any]) -> str:
        base = (
            "kosa8 sandbox server process exited during startup "
            f"(exit {state.get('exit')!r}). Server output is not surfaced to "
            "avoid leaking secrets injected into the sandbox; construct the "
            "provider with surface_server_logs=True to include a redacted "
            "excerpt."
        )
        if not self._surface_server_logs:
            return base
        log = self._redact(str(state.get("output") or ""))
        return (
            "kosa8 sandbox server process exited during startup "
            f"(exit {state.get('exit')!r}). The excerpt below is the server "
            "output with injected secret values redacted (best-effort); it may "
            f"still contain secrets the workload printed by other means.\n"
            f"Log (redacted):\n{log}"
        )

    def wait_for_ready(self, base_url: str, timeout_s: float = 120.0) -> None:
        """
        Poll ``/health`` until the server answers 200.

        Raises:
            TimeoutError: If the server is not ready within *timeout_s*.
            RuntimeError: If the server process exited.
        """
        health_url = f"{base_url}/health"
        # The local proxy listens on loopback: never send the probe through
        # HTTP_PROXY/HTTPS_PROXY, as the Docker and Kubernetes providers do.
        host = (urlparse(base_url).hostname or "").lower()
        proxies = (
            {"http": None, "https": None}
            if host in ("127.0.0.1", "localhost", "::1")
            else None
        )
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                response = requests.get(health_url, timeout=5.0, proxies=proxies)
                if response.status_code == 200:
                    return
            except requests.RequestException:
                pass
            if self._job is not None:
                state = self._adapter.job_state(self._job)
                if state.get("state") == "exited":
                    raise RuntimeError(self._server_died_message(state))
            time.sleep(1.0)
        # base_url may be the public preview URL, a bearer capability, so it
        # is not included.
        raise TimeoutError(f"kosa8 sandbox did not become ready within {timeout_s}s.")


__all__ = ["Kosa8Provider"]
