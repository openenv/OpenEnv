# SPDX-License-Identifier: BSD-3-Clause

"""
Groundbox container provider for running OpenEnv environments in Groundbox sandboxes.

Requires the ``groundbox`` SDK: ``pip install openenv[groundbox]``

Each environment runs in its own Groundbox sandbox, a Linux microVM started
from a Docker image or a Groundbox template. The server's port gets an HTTPS
preview URL that ``EnvClient`` connects to over ``wss://``.
"""

from __future__ import annotations

import json
import os
import shlex
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from ._server_config import parse_openenv_app_field
from .providers import ContainerProvider

_DEFAULT_PORT = 8000
_LOG_PATH = "/tmp/openenv-server.log"
_PID_PATH = "/tmp/openenv-server.pid"
_KEY_HELP = (
    "Groundbox needs an API key. Run `openenv groundbox login` to sign in (a new "
    "account gets free credit), set GROUNDBOX_API_KEY, or pass api_key=."
)


def groundbox_credentials_path() -> Path:
    """Where the Groundbox CLI and `openenv groundbox login` keep the API key."""
    config_dir = os.environ.get("GROUNDBOX_CONFIG_DIR")
    if config_dir:
        return Path(config_dir) / "credentials.json"
    xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(xdg) / "groundbox" / "credentials.json"


def _resolve_api_key(api_key: Optional[str]) -> str:
    if api_key:
        return api_key
    if os.environ.get("GROUNDBOX_API_KEY"):
        return os.environ["GROUNDBOX_API_KEY"]
    path = groundbox_credentials_path()
    if path.is_file():
        saved = json.loads(path.read_text()).get("api_key")
        if saved:
            return saved
    raise RuntimeError(_KEY_HELP)


def _refusal(exc: Any) -> RuntimeError:
    """A readable error for a create Groundbox refused."""
    details = exc.details or {}
    if exc.code == "trial_credit_exhausted":
        message = (
            "The Groundbox account's free credit is used up. Add a card at "
            "https://app.groundbox.dev/billing to keep starting sandboxes."
        )
    elif exc.code == "trial_limit" and details.get("limit") == "sandbox_lifetime":
        message = (
            "On free credit a Groundbox sandbox lives at most "
            f"{details.get('max_sandbox_minutes')} minutes. Pass a smaller "
            "timeout_minutes, or add a card at https://app.groundbox.dev/billing."
        )
    elif exc.code == "trial_limit":
        message = (
            "Groundbox starts sandboxes this size once the account has a card on "
            "file. Pass smaller cpus/memory_gb, or add a card at "
            "https://app.groundbox.dev/billing."
        )
    else:
        message = f"Groundbox refused to start the sandbox ({exc.code}: {exc.message})"
    return RuntimeError(message)


class GroundboxProvider(ContainerProvider):
    """
    Container provider that runs environments in Groundbox sandboxes.

    The sandbox starts from a Docker image (pulled once and kept as a disk, so
    later starts take about a second) or from a Groundbox template. Groundbox
    does not run the image's `CMD`: the server command is `cmd`, or is found
    from the image's `openenv.yaml`. The server's port gets a public HTTPS
    preview URL with an unguessable host name, which ends with the sandbox.

    Args:
        image (`str`, *optional*):
            Docker image to start from, such as
            `"registry.hf.space/openenv-echo-env:latest"`. Images must be
            `linux/amd64` and public, or in your Groundbox registry.
        template (`str`, *optional*):
            Groundbox template (id, name or `name:version`) to start from
            instead of an image.
        env_vars (`dict[str, str]`, *optional*):
            Environment variables for the server.
        api_key (`str`, *optional*):
            Groundbox API key. Falls back to `GROUNDBOX_API_KEY`, then to the
            key saved by `openenv groundbox login` or `groundbox login`.
        cpus (`int`, *optional*):
            vCPUs for the sandbox. Groundbox's default when omitted.
        memory_gb (`int`, *optional*):
            Memory in GB, at most 4 per vCPU. Groundbox's default when omitted.
        timeout_minutes (`int`, *optional*, defaults to `60`):
            Lifetime of the sandbox. It is deleted after this long even if
            `stop_container()` is never called.
        cmd (`str`, *optional*):
            Shell command that starts the server inside the sandbox.
        create_timeout (`float`, *optional*, defaults to `600`):
            Seconds to wait for the sandbox to start. The first sandbox from an
            image waits while the image is turned into a disk.

    Examples:

    ```python
    from openenv.core.containers.runtime.groundbox_provider import GroundboxProvider
    from openenv.core.generic_client import GenericEnvClient

    provider = GroundboxProvider(image="registry.hf.space/openenv-echo-env:latest")
    with GenericEnvClient(provider=provider).sync() as env:
        env.reset()
    ```
    """

    def __init__(
        self,
        *,
        image: Optional[str] = None,
        template: Optional[str] = None,
        env_vars: Optional[Dict[str, str]] = None,
        api_key: Optional[str] = None,
        cpus: Optional[int] = None,
        memory_gb: Optional[int] = None,
        timeout_minutes: int = 60,
        cmd: Optional[str] = None,
        create_timeout: float = 600,
    ):
        from groundbox import Groundbox

        if image is not None and template is not None:
            raise ValueError("Pass image or template to GroundboxProvider, not both.")
        self._client = Groundbox(api_key=_resolve_api_key(api_key))
        self._image = image
        self._template = template
        self._env_vars = env_vars
        self._cpus = cpus
        self._memory_gb = memory_gb
        self._timeout_minutes = timeout_minutes
        self._cmd = cmd
        self._create_timeout = create_timeout
        self._sandbox_id: Optional[str] = None

    @property
    def sandbox_id(self) -> Optional[str]:
        """Id of the running sandbox, or `None` when none is running."""
        return self._sandbox_id

    def start_container(
        self,
        image: Optional[str] = None,
        port: Optional[int] = None,
        env_vars: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> str:
        """
        Start a Groundbox sandbox and the environment server in it.

        Args:
            image (`str`, *optional*):
                Docker image, or `"template:<name>"` for a Groundbox template.
                Defaults to the constructor's `image` or `template`.
            port (`int`, *optional*, defaults to `8000`):
                Port the server listens on inside the sandbox.
            env_vars (`dict[str, str]`, *optional*):
                Environment variables for the server. Defaults to the
                constructor's `env_vars`.
            **kwargs:
                `cmd` (`str`) to override the server command.

        Returns:
            `str`: HTTPS URL of the server.
        """
        from groundbox import GroundboxError

        if self._sandbox_id is not None:
            raise RuntimeError(
                "GroundboxProvider already has a sandbox. Call stop_container() first."
            )
        cmd = kwargs.pop("cmd", None) or self._cmd
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise ValueError(
                f"GroundboxProvider does not support start_container kwargs: {unsupported}"
            )
        port = port or _DEFAULT_PORT
        source: Dict[str, str] = {}
        if image is not None and image.startswith("template:"):
            source["template"] = image[len("template:") :]
        elif image is not None:
            source["image"] = image
        elif self._template is not None:
            source["template"] = self._template
        elif self._image is not None:
            source["image"] = self._image
        else:
            raise ValueError(
                "GroundboxProvider requires an image or template. Pass it to the "
                "constructor or start_container()."
            )

        deadline = time.monotonic() + self._create_timeout
        while True:
            try:
                sandbox = self._client.create_sandbox(
                    **source,
                    cpus=self._cpus,
                    memory_gb=self._memory_gb,
                    timeout_minutes=self._timeout_minutes,
                    env=self._env_vars if env_vars is None else env_vars,
                    metadata={"created_by": "openenv"},
                )
                break
            except GroundboxError as exc:
                # 429: the account is at its limit of running sandboxes for now.
                if exc.status != 429 or time.monotonic() + 5 > deadline:
                    if exc.code in ("trial_limit", "trial_credit_exhausted"):
                        raise _refusal(exc) from None
                    raise
                time.sleep(5)

        self._sandbox_id = sandbox["id"]
        try:
            remaining = max(deadline - time.monotonic(), 1.0)
            sandbox = self._client.wait_for_sandbox(
                self._sandbox_id, timeout_s=remaining
            )
            if sandbox["status"] != "running":
                raise RuntimeError(
                    f"Groundbox sandbox {self._sandbox_id} is {sandbox['status']}: "
                    f"{sandbox.get('error') or 'it did not start in time'}"
                )
            if cmd is None:
                cmd = self._discover_server_cmd(port)
            self._client.run_command(
                self._sandbox_id,
                f"nohup sh -c {shlex.quote(cmd)} > {_LOG_PATH} 2>&1 & echo $! > {_PID_PATH}",
                timeout_s=30,
            )
            preview = self._client.expose_port(self._sandbox_id, port, public=True)
        except Exception:
            self.stop_container()
            raise
        return preview["url"].rstrip("/")

    def _discover_server_cmd(self, port: int) -> str:
        """Build the server command from the `openenv.yaml` inside the sandbox."""
        result = self._client.run_command(
            self._sandbox_id,
            "f=/app/env/openenv.yaml; [ -f $f ] || "
            "f=$(find /app -maxdepth 4 -name openenv.yaml -print -quit 2>/dev/null); "
            'echo "$f"; cat "$f"',
            timeout_s=30,
        )
        path, _, content = result["stdout"].partition("\n")
        app = parse_openenv_app_field(content) if path.startswith("/") else None
        if app is None:
            raise ValueError(
                "Could not find openenv.yaml with an 'app' field inside the sandbox. "
                "Pass cmd= to GroundboxProvider or start_container()."
            )
        env_root = path.rsplit("/", 1)[0]
        return (
            f"cd {shlex.quote(env_root)} && "
            f"python -m uvicorn {shlex.quote(app)} --host 0.0.0.0 --port {port}"
        )

    def stop_container(self) -> None:
        """Delete the Groundbox sandbox."""
        if self._sandbox_id is None:
            return
        try:
            self._client.delete_sandbox(self._sandbox_id)
        finally:
            self._sandbox_id = None

    def wait_for_ready(self, base_url: str, timeout_s: float = 120.0) -> None:
        """
        Poll the `/health` endpoint until the server answers.

        Args:
            base_url (`str`):
                URL returned by `start_container()`.
            timeout_s (`float`, *optional*, defaults to `120.0`):
                Maximum seconds to wait.

        Raises:
            TimeoutError: If the server does not answer in time.
            RuntimeError: If the server process exited.
        """
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                if requests.get(f"{base_url}/health", timeout=5.0).status_code == 200:
                    return
            except requests.RequestException:
                pass
            if self._sandbox_id is not None:
                result = self._client.run_command(
                    self._sandbox_id,
                    f"kill -0 $(cat {_PID_PATH}) 2>/dev/null || cat {_LOG_PATH}",
                    timeout_s=30,
                )
                if result["exit_code"] == 0 and result["stdout"]:
                    raise RuntimeError(
                        f"Server process died.\nLog:\n{result['stdout']}"
                    )
            time.sleep(1.0)
        raise TimeoutError(
            f"Groundbox sandbox at {base_url} did not become ready within {timeout_s}s"
        )


__all__ = ["GroundboxProvider", "groundbox_credentials_path"]
