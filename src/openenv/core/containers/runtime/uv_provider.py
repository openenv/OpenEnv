"""Providers for launching ASGI applications via ``uv run``."""

from __future__ import annotations

import logging
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

import requests

from ...utils import _SECRET_ENV_NAME

logger = logging.getLogger(__name__)
from ._server_config import parse_openenv_app_field
from .providers import RuntimeProvider

GIT_URL_PREFIX = "git+"


def _check_uv_installed() -> None:
    try:
        subprocess.check_output(["uv", "--version"])
    except FileNotFoundError as exc:
        raise RuntimeError(
            "`uv` executable not found. Install uv from https://docs.astral.sh and ensure it is on PATH."
        ) from exc


def _clone_git_project(git_url: str, timeout_s: float) -> str:
    """Clone a `git+<url>` spec to a temp dir and return its local path.

    `uv run --project` only discovers a project in a local directory (per
    `uv run --help`) -- it has no support for remote git sources. Callers
    that accept a `git+...` `project_path` (e.g. `EnvClient.from_env`)
    must therefore clone it themselves before handing a path to `uv run`.
    """
    repo_url = git_url[len(GIT_URL_PREFIX) :]
    clone_dir = tempfile.mkdtemp(prefix="openenv-uv-clone-")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, clone_dir],
            check=True,
            capture_output=True,
            text=True,
            # A hung/slow remote would otherwise block start() (and the
            # caller's own readiness timeout) indefinitely.
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        shutil.rmtree(clone_dir, ignore_errors=True)
        raise RuntimeError(
            f"`git` executable not found; required to clone project_path {git_url!r}."
        ) from exc
    except subprocess.CalledProcessError as exc:
        shutil.rmtree(clone_dir, ignore_errors=True)
        raise RuntimeError(f"Failed to clone {repo_url!r}: {exc.stderr}") from exc
    except subprocess.TimeoutExpired as exc:
        shutil.rmtree(clone_dir, ignore_errors=True)
        raise RuntimeError(
            f"Timed out cloning {repo_url!r} after {timeout_s:.1f}s"
        ) from exc
    return clone_dir


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        sock.listen(1)
        return sock.getsockname()[1]


def _create_uv_command(
    *,
    host: str,
    port: int,
    reload: bool,
    workers: int,
    app: str,
    project_path: str,
) -> list[str]:
    command: list[str] = ["uv", "run", "--isolated", "--project", project_path]

    command.append("--")
    command.extend(
        [
            "uvicorn",
            app,
            "--host",
            host,
            "--port",
            str(port),
            "--workers",
            str(workers),
        ]
    )

    if reload:
        command.append("--reload")

    return command


def _poll_health(
    health_url: str, timeout_s: float, process: Optional[subprocess.Popen] = None
) -> None:
    """Poll a health endpoint until it returns HTTP 200 or times out.

    Fails as soon as `process`, the server being waited for, has exited.
    """

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"uv process exited prematurely with code {process.returncode}"
            )
        try:
            timeout = max(0.0001, min(deadline - time.time(), 2.0))
            response = requests.get(health_url, timeout=timeout)
            if response.status_code == 200:
                return
        except requests.RequestException:
            # Server not accepting connections yet. Fall through to the sleep
            # below rather than `continue`-ing: a refused connection returns
            # immediately, so retrying without a pause busy-spins a CPU core
            # for the whole timeout window while the server boots.
            pass

        time.sleep(0.5)

    raise TimeoutError(f"Server did not become ready within {timeout_s:.1f} seconds")


class UVProvider(RuntimeProvider):
    """
    RuntimeProvider implementation backed by ``uv run``.

    The server runs with the project directory as its working directory.

    Args:
        project_path (`str`):
            Local path to a uv project (passed to `uv run --project`), or a
            `git+<url>` spec that is cloned to a temp directory on `start()`.
        app (`str`, *optional*):
            ASGI application path for uvicorn. Defaults to the `app` field of the
            project's `openenv.yaml`, or `"server.app:app"` without one.
        host (`str`, *optional*, defaults to `"0.0.0.0"`):
            Host interface to bind to.
        reload (`bool`, *optional*, defaults to `False`):
            Whether to enable uvicorn's reload mode.
        env_vars (`dict`, *optional*):
            Environment variables to pass through to the spawned process. The
            server inherits this process's environment except variables named
            like credentials (`TOKEN`, `KEY`, `SECRET` or `PASSWORD` as a part
            of the name, such as `HF_TOKEN`), so a credential the server needs
            has to be passed here.
        context_timeout_s (`float`, *optional*, defaults to `60.0`):
            How long to wait for the environment to become ready.

    Examples:

        ```python
        provider = UVProvider(project_path="/path/to/env")
        base_url = provider.start()
        print(base_url)  # http://localhost:8000
        # Use the environment via base_url
        provider.stop()
        ```
    """

    def __init__(
        self,
        *,
        project_path: str,
        app: Optional[str] = None,
        host: str = "0.0.0.0",
        reload: bool = False,
        env_vars: Optional[Dict[str, str]] = None,
        context_timeout_s: float = 60.0,
    ):
        """Initialize the UVProvider."""
        # `os.path.abspath` would mangle a `git+<url>` spec (e.g. collapsing
        # `https://` to `https:/`) and is meaningless for one anyway -- only
        # resolve it for genuine local paths. Git specs are cloned in `start()`.
        self.project_path = (
            project_path
            if project_path.startswith(GIT_URL_PREFIX)
            else os.path.abspath(project_path)
        )
        self.app = app
        self.host = host
        self.reload = reload
        self.env_vars = env_vars
        self.context_timeout_s = context_timeout_s
        _check_uv_installed()
        self._process = None
        self._base_url = None
        self._clone_dir: Optional[str] = None

    def start(
        self,
        port: Optional[int] = None,
        env_vars: Optional[Dict[str, str]] = None,
        workers: int = 1,
        **_: Dict[str, str],
    ) -> str:
        """
        Start the environment via `uv run`.

        Args:
            port (`int`, *optional*):
                The port to bind the environment to.
            env_vars (`dict`, *optional*):
                Environment variables to pass to the environment, on top of
                the constructor's. Credentials reach the server only this way.
            workers (`int`, *optional*, defaults to `1`):
                The number of workers to use.

        Returns:
            `str`: Base URL of the environment.

        Raises:
            RuntimeError: If the environment is already running.
        """
        if self._process is not None and self._process.poll() is None:
            raise RuntimeError("UVProvider is already running")

        bind_port = port or _find_free_port()

        # A previous start() may have left a clone dir behind if the spawned
        # process later died on its own -- the "already running" guard above
        # only checks liveness, so a restart in that state would otherwise
        # overwrite self._clone_dir and leak the old directory.
        if self._clone_dir is not None:
            shutil.rmtree(self._clone_dir, ignore_errors=True)
            self._clone_dir = None

        project_path = self.project_path
        if project_path.startswith(GIT_URL_PREFIX):
            self._clone_dir = _clone_git_project(project_path, self.context_timeout_s)
            project_path = self._clone_dir

        app = self.app
        manifest = Path(project_path) / "openenv.yaml"
        if app is None and manifest.is_file():
            app = parse_openenv_app_field(manifest.read_text(encoding="utf-8"))

        command = _create_uv_command(
            host=self.host,
            port=bind_port,
            reload=self.reload,
            workers=workers,
            app=app or "server.app:app",
            project_path=project_path,
        )

        # Environment servers can run code a model wrote: they don't inherit
        # this process's credentials, only the ones passed in env_vars.
        env = {k: v for k, v in os.environ.items() if not _SECRET_ENV_NAME.search(k)}

        if self.env_vars:
            env.update(self.env_vars)
        if env_vars:
            env.update(env_vars)

        dropped = sorted(k for k in os.environ if k not in env)
        if dropped:
            logger.warning(
                "Not passing %s to the environment server. Pass the ones it "
                "needs with env_vars.",
                ", ".join(dropped),
            )

        try:
            self._process = subprocess.Popen(command, env=env, cwd=project_path)
        except OSError as exc:
            if self._clone_dir is not None:
                shutil.rmtree(self._clone_dir, ignore_errors=True)
                self._clone_dir = None
            raise RuntimeError(f"Failed to launch `uv run`: {exc}") from exc

        client_host = "127.0.0.1" if self.host in {"0.0.0.0", "::"} else self.host
        self._base_url = f"http://{client_host}:{bind_port}"
        return self._base_url

    def wait_for_ready(self, timeout_s: float | None = None) -> None:
        """
        Wait for the environment to become ready.

        Args:
            timeout_s (`float`, *optional*):
                Maximum time in seconds to wait for the environment to become
                ready. Defaults to the provider's `context_timeout_s`.

        Raises:
            RuntimeError: If the server process exits before it is ready.
            TimeoutError: If the environment does not become ready within the timeout.
        """
        if timeout_s is None:
            timeout_s = self.context_timeout_s

        _poll_health(
            f"{self._base_url}/health", timeout_s=timeout_s, process=self._process
        )

    def stop(self) -> None:
        """
        Stop the environment.
        """
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=5.0)

            self._process = None
            self._base_url = None

        if self._clone_dir is not None:
            shutil.rmtree(self._clone_dir, ignore_errors=True)
            self._clone_dir = None

    @property
    def base_url(self) -> str:
        """
        The base URL of the environment.

        Returns:
            `str`: Base URL of the running environment.

        Raises:
            RuntimeError: If the environment has not been started.
        """
        if self._base_url is None:
            raise RuntimeError("UVProvider has not been started")
        return self._base_url
