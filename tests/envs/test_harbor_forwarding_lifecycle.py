"""A live forwarder must not block when its child fills stdout or stderr."""

import subprocess
import sys
import time
from types import SimpleNamespace

from openenv.core.harness.capture.forwarding import CloudflareForwarder, GradioForwarder


def test_gradio_drains_both_pipes_and_stops_only_its_child(monkeypatch, tmp_path):
    finished = tmp_path / "both-pipes-written"
    children = []
    unrelated = SimpleNamespace(share_token="other", proc=None)
    tunnels = [unrelated]

    def setup_tunnel(**kwargs):
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import os, pathlib, sys, time; "
                    "os.write(2, b'\\xff\\xfe\\n'); "
                    "os.write(1, b'x' * 1048576 + b'\\n'); "
                    "os.write(2, b'y' * 1048576 + b'\\n'); "
                    "pathlib.Path(sys.argv[1]).write_text('done'); time.sleep(60)"
                ),
                str(finished),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        children.append(process)
        tunnel = SimpleNamespace(share_token=kwargs["share_token"], proc=process)

        def kill():
            process.terminate()
            tunnel.proc = None

        tunnel.kill = kill
        tunnels.append(tunnel)
        return "https://test.invalid"

    monkeypatch.setitem(
        sys.modules, "gradio.networking", SimpleNamespace(setup_tunnel=setup_tunnel)
    )
    monkeypatch.setitem(
        sys.modules,
        "gradio.tunneling",
        SimpleNamespace(
            CURRENT_TUNNELS=tunnels,
            BINARY_PATH=str(tmp_path / "frpc"),
            Tunnel=SimpleNamespace(download_binary=lambda: None),
        ),
    )
    forwarder = GradioForwarder()
    try:
        assert forwarder.start(8123) == "https://test.invalid"
        deadline = time.monotonic() + 5
        while not finished.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert finished.exists(), "forwarder blocked on a full child-process pipe"
        forwarder.stop()
        assert children[0].poll() is not None
        assert unrelated in tunnels
        forwarder.stop()
    finally:
        for process in children:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            process.stdout.close()
            process.stderr.close()


def test_cloudflare_quick_tunnel_drains_pipe_and_closes_stdout(monkeypatch, tmp_path):
    finished = tmp_path / "quick-done"
    children = []
    real_popen = subprocess.Popen

    def fake_popen(cmd, **kwargs):
        process = real_popen(
            [
                sys.executable,
                "-c",
                (
                    "import os, pathlib, sys, time; "
                    "os.write(2, b'\\xff\\xfe\\n'); "
                    "sys.stderr.write('https://quick-test.trycloudflare.com\\n'); "
                    "sys.stderr.flush(); "
                    "os.write(2, b'\\xff\\xfe\\n'); "
                    "os.write(1, b'x' * 1048576 + b'\\n'); "
                    "os.write(2, b'y' * 1048576 + b'\\n'); "
                    "pathlib.Path(sys.argv[1]).write_text('done'); time.sleep(60)"
                ),
                str(finished),
            ],
            **kwargs,
        )
        children.append(process)
        return process

    monkeypatch.setattr(
        CloudflareForwarder, "preflight", classmethod(lambda cls, *a, **k: None)
    )
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    forwarder = CloudflareForwarder()
    try:
        assert forwarder.start(8123) == "https://quick-test.trycloudflare.com"
        deadline = time.monotonic() + 5
        while not finished.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert finished.exists(), "CloudflareForwarder blocked on full child pipe"
        forwarder.stop()
        assert children[0].poll() is not None
        assert children[0].stdout.closed
        forwarder.stop()
    finally:
        for process in children:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            if process.stdout is not None and not process.stdout.closed:
                process.stdout.close()


def test_cloudflare_named_tunnel_drains_pipe_and_closes_stdout(monkeypatch, tmp_path):
    finished = tmp_path / "named-done"
    children = []
    real_popen = subprocess.Popen

    def fake_popen(cmd, **kwargs):
        process = real_popen(
            [
                sys.executable,
                "-c",
                (
                    "import os, pathlib, sys, time; "
                    "os.write(2, b'\\xff\\xfe\\n'); "
                    "os.write(1, b'x' * 1048576 + b'\\n'); "
                    "os.write(2, b'y' * 1048576 + b'\\n'); "
                    "pathlib.Path(sys.argv[1]).write_text('done'); time.sleep(60)"
                ),
                str(finished),
            ],
            **kwargs,
        )
        children.append(process)
        return process

    monkeypatch.setattr(
        CloudflareForwarder, "preflight", classmethod(lambda cls, *a, **k: None)
    )
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    forwarder = CloudflareForwarder(tunnel_name="prod", hostname="proxy.example.com")
    try:
        assert forwarder.start(8123) == "https://proxy.example.com"
        deadline = time.monotonic() + 5
        while not finished.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert finished.exists(), (
            "CloudflareForwarder named tunnel blocked on full pipe"
        )
        forwarder.stop()
        assert children[0].poll() is not None
        assert children[0].stdout.closed
    finally:
        for process in children:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            if process.stdout is not None and not process.stdout.closed:
                process.stdout.close()


def test_cloudflare_stop_closes_exited_pipe_and_reaps_after_kill():
    proc = subprocess.Popen(
        [sys.executable, "-c", "pass"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    proc.wait(timeout=5)
    assert proc.poll() is not None

    forwarder = CloudflareForwarder()
    forwarder._proc = proc
    forwarder.stop()
    assert proc.stdout.closed

    events = {"terminated": False, "killed": False, "waits": [], "closed": False}

    class _Stdout:
        def close(self):
            events["closed"] = True

    class _StubProc:
        stdout = _Stdout()

        def poll(self):
            return None

        def terminate(self):
            events["terminated"] = True

        def kill(self):
            events["killed"] = True

        def wait(self, timeout=None):
            events["waits"].append(timeout)
            if len(events["waits"]) == 1:
                raise subprocess.TimeoutExpired("cloudflared", timeout)
            return 0

    forwarder._proc = _StubProc()
    forwarder.stop()
    assert events == {
        "terminated": True,
        "killed": True,
        "waits": [10, 5],
        "closed": True,
    }
