# SPDX-License-Identifier: BSD-3-Clause

"""Tests for what `UVProvider.stop()` leaves running.

`uv run` starts the server as its child, so ending the `uv` process is only
enough where it passes the signal on.
"""

from __future__ import annotations

import contextlib
import os
import signal
import sys
import time
from unittest.mock import MagicMock, patch

import pytest
import requests
from openenv.core.containers.runtime import uv_provider
from openenv.core.containers.runtime.uv_provider import UVProvider

# Runs the server as a child process, as `uv run` does.
LAUNCHER = "import subprocess, sys; subprocess.run(sys.argv[1:])"

SERVER = """
import os
from pathlib import Path
from fastapi import FastAPI

Path("server.pid").write_text(str(os.getpid()))
app = FastAPI()
app.get("/health")(lambda: {})
"""


def _stops_answering(url: str, within_s: float = 10.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        try:
            requests.get(url, timeout=1)
        except requests.ConnectionError:
            return True
        time.sleep(0.1)
    return False


@pytest.mark.skipif(os.name != "nt", reason="needs Windows process semantics")
def test_stop_ends_a_server_started_by_a_launcher(tmp_path, monkeypatch):
    """Nothing may keep serving after `stop()`."""
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "__init__.py").write_text("")
    (tmp_path / "server" / "app.py").write_text(SERVER)
    create_uv_command = uv_provider._create_uv_command

    def command_with_stand_in_launcher(**kwargs):
        command = create_uv_command(**kwargs)
        server_command = command[command.index("--") + 1 :]
        # The launcher uses the base interpreter: a venv's `python.exe` takes its
        # children down with it, which `uv` does not.
        launcher = [sys._base_executable, "-c", LAUNCHER]
        return [*launcher, sys.executable, "-m", *server_command]

    monkeypatch.setattr(
        uv_provider, "_create_uv_command", command_with_stand_in_launcher
    )
    monkeypatch.setattr(uv_provider, "_check_uv_installed", lambda: None)
    monkeypatch.chdir(tmp_path)

    provider = UVProvider(project_path=str(tmp_path), host="127.0.0.1")
    url = f"{provider.start()}/health"
    stopped = False
    try:
        provider.wait_for_ready(timeout_s=30.0)
        provider.stop()
        stopped = _stops_answering(url)
    finally:
        provider.stop()
        pid_file = tmp_path / "server.pid"
        if not stopped and pid_file.exists():
            with contextlib.suppress(OSError):
                os.kill(int(pid_file.read_text()), signal.SIGTERM)

    assert stopped, "the server was still answering after stop()"


@pytest.mark.parametrize("os_name", ["nt", "posix"])
def test_stop_ends_the_process_tree_on_windows(os_name):
    """Windows needs the whole tree ended; elsewhere `uv` forwards SIGTERM."""
    with patch.object(uv_provider, "_check_uv_installed"):
        provider = UVProvider(project_path="env")
    process = MagicMock(pid=4321, poll=lambda: None)
    provider._process = process

    with (
        patch.object(uv_provider.subprocess, "run") as run,
        patch.object(uv_provider.os, "name", os_name),
    ):
        provider.stop()

    if os_name == "nt":
        run.assert_called_once_with(
            ["taskkill", "/F", "/T", "/PID", "4321"], capture_output=True
        )
        process.terminate.assert_not_called()
    else:
        run.assert_not_called()
        process.terminate.assert_called_once_with()
    process.wait.assert_called_once()
