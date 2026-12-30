# SPDX-License-Identifier: BSD-3-Clause

"""
Platinum container provider for running OpenEnv environments in Platinum
sandboxes (Cloud Hypervisor microVMs).

Requires the ``platinum-sdk`` package: ``pip install openenv[platinum]``

The provider boots an environment image in a sandbox, exposes the server port
as an HTTPS preview URL, and returns that URL as the ``base_url`` that
``EnvClient`` connects to over ``wss://``.
"""

from __future__ import annotations

import time
from typing import Any

from .providers import ContainerProvider

_DEFAULT_PORT = 8000


class PlatinumProvider(ContainerProvider):
    """
    Container provider that runs environments in Platinum sandboxes.

    `image` is either a registry image reference, pinned to a tag or digest
    (`"ghcr.io/openenv/openenv-echo-env:sha-568032f"`), or `"template:<name>"`
    for a template that already exists in your Platinum organization. Platinum
    refuses floating tags such as `latest`.

    The first start from a registry image builds a template from it and caches
    it in your organization, where it counts toward your template limit; later
    starts reuse it. The provider never deletes that template.

    By default the sandbox runs the image's own `CMD`, which for an OpenEnv
    image serves the environment on port 8000. With `cmd`, the image's command
    does not run and the provider starts `cmd` as a managed process instead.

    The port is exposed as a public preview URL, because an OpenEnv client
    cannot carry Platinum's preview token. The URL names the sandbox and anyone
    who has it can drive the environment, so the provider never logs it or puts
    it in an error. It stops working when the sandbox is deleted, at the latest
    after `ttl_seconds`.

    Only one sandbox is active per provider: calling `start_container` again
    before `stop_container()` or `close()` raises `RuntimeError`.

    Examples:

    ```python
    from openenv.core.containers.runtime.platinum_provider import PlatinumProvider

    provider = PlatinumProvider(image="ghcr.io/openenv/openenv-echo-env:sha-568032f")
    base_url = provider.start_container()
    provider.wait_for_ready(base_url)
    provider.stop_container()
    ```
    """

    def __init__(
        self,
        *,
        image: str | None = None,
        env_vars: dict[str, str] | None = None,
        api_key: str | None = None,
        api_url: str | None = None,
        cmd: str | None = None,
        cpu: int | None = None,
        ram_mb: int | None = None,
        ttl_seconds: int = 3600,
        create_timeout_s: float = 600.0,
        _client: Any = None,
    ):
        """
        Args:
            image (`str`, *optional*):
                Registry image reference or `"template:<name>"` to use when
                `start_container()` is called without an image.
            env_vars (`dict`, *optional*):
                Environment variables to use when `start_container()` is called
                without explicit `env_vars`.
            api_key (`str`, *optional*):
                Platinum API key. Falls back to the `PT_TOKEN` environment
                variable.
            api_url (`str`, *optional*):
                Platinum API URL. Falls back to `PT_API_URL`, then to
                `https://api.platinum.dev`.
            cmd (`str`, *optional*):
                Shell command that serves the environment on the exposed port.
                When omitted, the image's own command serves it. A template
                used with `cmd` must not run its own server on that port.
            cpu (`int`, *optional*):
                vCPUs for the sandbox. Defaults to the template's.
            ram_mb (`int`, *optional*):
                Memory for the sandbox in MiB. Defaults to the template's.
            ttl_seconds (`int`, *optional*, defaults to `3600`):
                Hard lifetime of the sandbox, from 60 to 86400 seconds.
                Platinum deletes the sandbox at the end of it.
            create_timeout_s (`float`, *optional*, defaults to `600.0`):
                Seconds to wait for the sandbox to be running. The first start
                from a new image includes the template build.
        """
        if _client is None:
            from platinum import Platinum

            _client = Platinum(token=api_key, api_url=api_url)
        self._client = _client
        self._image = image
        self._env_vars = env_vars
        self._cmd = cmd
        self._cpu = cpu
        self._ram_mb = ram_mb
        self._ttl_seconds = ttl_seconds
        self._create_timeout_s = create_timeout_s
        self._sandbox: Any = None
        self._process: Any = None

    def start_container(
        self,
        image: str | None = None,
        port: int | None = None,
        env_vars: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Create a Platinum sandbox and expose the environment server.

        Args:
            image (`str`, *optional*):
                Registry image reference or `"template:<name>"`. May be omitted
                when supplied to the constructor.
            port (`int`, *optional*):
                Port the server listens on inside the sandbox. Defaults to `8000`.
            env_vars (`dict`, *optional*):
                Environment variables for the sandbox.
            **kwargs:
                `cmd` (`str`) to override the server command; any remaining
                keyword arguments (for example `region` or
                `allow_internet_access=False`) are forwarded to
                `Platinum.sandboxes.create`.

        Returns:
            `str`: The HTTPS preview URL of the server (base_url).
        """
        if self._sandbox is not None:
            raise RuntimeError(
                "PlatinumProvider already has an active sandbox. Call "
                "stop_container() (or close()) before starting another."
            )
        source = image if image is not None else self._image
        if source is None:
            raise ValueError(
                "PlatinumProvider requires an image. Pass it to the constructor "
                "or start_container()."
            )
        port = port or _DEFAULT_PORT
        cmd = kwargs.pop("cmd", None) or self._cmd
        env = self._env_vars if env_vars is None else env_vars

        if source.startswith("template:"):
            kwargs["template"] = source[len("template:") :]
        else:
            spec: dict[str, Any] = {"base_image": source}
            if cmd:
                # Leave the port to `cmd`: the image's own command does not run.
                spec["entrypoint"] = "none"
            kwargs["image"] = spec
        if env:
            kwargs["env"] = dict(env)
        if self._cpu is not None:
            kwargs["cpu"] = self._cpu
        if self._ram_mb is not None:
            kwargs["ram_mb"] = self._ram_mb

        try:
            self._sandbox = self._client.sandboxes.create(
                expose=[{"port": port, "public": True}],
                ttl_seconds=self._ttl_seconds,
                wait_for_running=True,
                wait_timeout_ms=int(self._create_timeout_s * 1000),
                **kwargs,
            )
        except Exception as exc:
            # The wait for `running` raises with the new sandbox's record as the
            # body when the sandbox failed or was still booting at the deadline.
            from platinum import PlatinumError, PlatinumTimeoutError

            waited = isinstance(exc, PlatinumTimeoutError) or (
                isinstance(exc, PlatinumError) and exc.code == "terminal_state"
            )
            if waited and isinstance(exc.body, dict) and exc.body.get("id"):
                try:
                    self._client.sandboxes.delete(exc.body["id"])
                except Exception:
                    pass
            raise
        try:
            if cmd:
                self._process = self._sandbox.process.start(["sh", "-c", cmd])
            url = self._sandbox.exposed_url(port)
            # The URL grants control of the environment, so it stays out of the error.
            if not url or not url.startswith("https://"):
                raise RuntimeError(
                    "Platinum did not return an HTTPS preview URL for the "
                    "sandbox port. Refusing to connect over plaintext."
                )
        except Exception:
            try:
                self.stop_container()
            except Exception:
                pass
            raise
        return url

    def stop_container(self) -> None:
        """Delete the Platinum sandbox."""
        if self._sandbox is None:
            return
        try:
            self._sandbox.delete()
        finally:
            self._sandbox = None
            self._process = None

    def close(self) -> None:
        """Delete the active sandbox, as `stop_container()` does."""
        self.stop_container()

    def wait_for_ready(self, base_url: str, timeout_s: float = 120.0) -> None:
        """
        Poll the server's /health endpoint through the preview URL.

        Args:
            base_url (`str`):
                URL returned by `start_container()`.
            timeout_s (`float`, *optional*, defaults to `120.0`):
                Maximum seconds to wait.

        Raises:
            TimeoutError: If the server is not ready in time.
            RuntimeError: If the server command started with `cmd` exited.
        """
        import requests

        health_url = f"{base_url.rstrip('/')}/health"
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                if requests.get(health_url, timeout=5.0).status_code == 200:
                    return
            except requests.RequestException:
                pass
            if self._process is not None and not self._process.refresh().running:
                raise RuntimeError(
                    f"The server command exited with code {self._process.exit_code}. "
                    "Its output is not surfaced because it may hold secrets."
                )
            time.sleep(1.0)
        raise TimeoutError(
            f"Platinum sandbox did not become ready within {timeout_s}s. The "
            "image's own command logs to /var/log/pt-app.log in the sandbox."
        )


__all__ = ["PlatinumProvider"]
