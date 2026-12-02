# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in live round trip for Kosa8Provider on kosa8 Cloud.

Skipped unless ``OPENENV_KOSA8_INTEGRATION=1`` and ``KOSA8_API_KEY`` are set.

Run it with::

    uv pip install -e ".[kosa8]"
    export KOSA8_API_KEY=k8_...
    OPENENV_KOSA8_INTEGRATION=1 PYTHONPATH=src:envs uv run pytest \\
        tests/test_core/test_kosa8_provider_integration.py -v -m integration

What it checks, for a private (token-gated) preview and a public one:

* the kosa8 preview answers the ``/ws`` upgrade with ``101``, and refuses it
  (and ``/health``) without the token when the preview is private;
* ``reset()`` and ``step()`` complete over ``EnvClient``'s WebSocket;
* the cloud metadata endpoint (``169.254.169.254``) is not reachable from the
  sandbox, and with ``egress={"internet": False}`` (the private case) the
  internet is not either;
* the sandbox is gone after ``close()``.

Every sandbox gets a 15 minute lifetime and the ``openenv`` label, so a
crashed run cannot leave one running.
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest
import requests

pytestmark = [
    pytest.mark.integration,
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("OPENENV_KOSA8_INTEGRATION") != "1"
        or not os.environ.get("KOSA8_API_KEY"),
        reason="Set OPENENV_KOSA8_INTEGRATION=1 and KOSA8_API_KEY to run",
    ),
]

_IMAGE = os.environ.get(
    "OPENENV_KOSA8_IMAGE", "registry.hf.space/openenv-echo-env:latest"
)
_METADATA_PROBE = (
    'python -c "import urllib.request as u\n'
    "try:\n"
    "    u.urlopen('http://169.254.169.254/latest/meta-data/', timeout=5)\n"
    "    print('METADATA_REACHABLE')\n"
    "except Exception as e:\n"
    "    print('METADATA_DENIED', type(e).__name__)\""
)


_INTERNET_PROBE = (
    'python -c "import urllib.request as u\n'
    "try:\n"
    "    u.urlopen('https://pypi.org/simple/', timeout=5)\n"
    "    print('INTERNET_REACHABLE')\n"
    "except Exception as e:\n"
    "    print('INTERNET_DENIED', type(e).__name__)\""
)


async def _ws_status(url: str, headers: dict[str, str]) -> int:
    from websockets.asyncio.client import connect
    from websockets.exceptions import InvalidStatus

    try:
        async with connect(url, additional_headers=headers) as ws:
            await ws.send(json.dumps({"type": "reset", "data": {}}))
            reply = json.loads(await ws.recv())
            assert reply["type"] == "observation", reply
            return ws.response.status_code
    except InvalidStatus as exc:
        return exc.response.status_code


def _assert_metadata_denied(provider) -> None:
    out = provider._adapter.exec(provider._sandbox, _METADATA_PROBE, timeout_s=30)
    assert "METADATA_DENIED" in out, out


def _assert_deleted(sandbox_id: str) -> None:
    import kosa8

    try:
        box = kosa8.Cloud().sandboxes.get(sandbox_id)
    except kosa8.Kosa8NotFoundError:
        return
    assert box.state in ("deleted", "deleting"), box.state


@pytest.mark.parametrize("public", [False, True], ids=["private", "public"])
def test_kosa8_round_trip(public: bool) -> None:
    from echo_env import EchoEnv
    from openenv.core.containers.runtime.kosa8_provider import Kosa8Provider
    from openenv.core.env_server.mcp_types import CallToolAction

    provider = Kosa8Provider(
        image=_IMAGE,
        ttl_s=900,
        public=public,
        # The private case also runs under default-deny egress.
        egress=None if public else {"internet": False},
        labels={"purpose": "openenv-kosa8-tests"},
    )
    sandbox_id = None
    try:
        # EchoEnv is an MCP client, which takes a base_url, so the provider
        # is started first and handed to the client, which stops it on close.
        base_url = provider.start_container()
        sandbox_id = provider.sandbox_id
        assert sandbox_id is not None
        provider.wait_for_ready(base_url, timeout_s=180)
        with EchoEnv(base_url=base_url, provider=provider).sync() as env:
            reset = env.reset()
            assert reset.done is False
            step = env.step(
                CallToolAction(
                    tool_name="echo_message", arguments={"message": "hello kosa8"}
                )
            )
            assert "hello kosa8" in json.dumps(
                step.observation.model_dump(), default=str
            )
            assert env.call_tool("echo_with_length", message="four") == {
                "message": "four",
                "length": 4,
            }

            if public:
                assert base_url.startswith("https://")
                upstream, headers = base_url, {}
            else:
                assert base_url.startswith("http://127.0.0.1:")
                proxy = provider._proxy
                upstream = f"https://{proxy._host}"
                headers = dict(proxy._headers)
                # Without the token the private preview refuses HTTP and /ws.
                assert requests.get(f"{upstream}/health", timeout=10).status_code == 401
                assert asyncio.run(_ws_status(f"wss://{proxy._host}/ws", {})) == 401
                # The loopback proxy relays the upgrade.
                assert asyncio.run(_ws_status(f"ws://{base_url[7:]}/ws", {})) == 101

            ws_url = "wss://" + upstream[len("https://") :] + "/ws"
            assert asyncio.run(_ws_status(ws_url, headers)) == 101
            _assert_metadata_denied(provider)
            if not public:
                out = provider._adapter.exec(
                    provider._sandbox, _INTERNET_PROBE, timeout_s=30
                )
                assert "INTERNET_DENIED" in out, out
    finally:
        provider.close()
    _assert_deleted(sandbox_id)
