# SPDX-License-Identifier: BSD-3-Clause

"""Plain synchronous clients release their internally-created event-loop thread,
and a close() in another thread does not strand a pending call."""

import asyncio
import threading
from unittest.mock import AsyncMock, patch

import pytest
from openenv.core.generic_client import GenericEnvClient
from websockets.protocol import State


@pytest.fixture
def connected_client():
    socket = AsyncMock()
    socket.state = State.OPEN
    with patch(
        "openenv.core.env_client.ws_connect",
        new_callable=AsyncMock,
        return_value=socket,
    ):
        client = GenericEnvClient(base_url="http://localhost:9999")
        client.connect()
        try:
            yield client
        finally:
            client._sync_client._stop_loop()


def test_plain_close_stops_background_thread(connected_client):
    thread = connected_client._sync_client._loop_thread
    connected_client.close()
    assert not thread.is_alive()


@pytest.mark.parametrize("raises", [False, True])
def test_plain_context_exit_stops_background_thread(raises):
    socket = AsyncMock()
    socket.state = State.OPEN
    client = GenericEnvClient(base_url="http://localhost:9999")
    try:
        with patch(
            "openenv.core.env_client.ws_connect",
            new_callable=AsyncMock,
            return_value=socket,
        ):
            try:
                with client:
                    thread = client._sync_client._loop_thread
                    if raises:
                        raise ValueError("body failed")
            except ValueError:
                if not raises:
                    raise
        assert not thread.is_alive()
    finally:
        client._sync_client._stop_loop()


def test_plain_close_failure_still_stops_background_thread(connected_client):
    thread = connected_client._sync_client._loop_thread
    with patch.object(
        connected_client,
        "_close_async",
        new_callable=AsyncMock,
        side_effect=ValueError("close failed"),
    ):
        with pytest.raises(ValueError, match="close failed"):
            connected_client.close()
    assert not thread.is_alive()


def test_repeated_plain_close_stops_every_background_thread(connected_client):
    first_thread = connected_client._sync_client._loop_thread
    assert connected_client.close() is None
    assert connected_client.close() is None
    assert not first_thread.is_alive()
    assert connected_client._sync_client._loop_thread is None


def test_plain_close_from_another_thread_ends_a_pending_step(connected_client):
    sent = threading.Event()
    connected_client._ws.send.side_effect = lambda _: sent.set()
    connected_client._ws.recv.side_effect = asyncio.Event().wait  # no reply
    errors = []

    def step():
        try:
            connected_client.step({"x": 1})
        except Exception as exc:
            errors.append(exc)

    stepper = threading.Thread(target=step, daemon=True)
    stepper.start()
    assert sent.wait(timeout=5)

    assert connected_client.close() is None
    stepper.join(timeout=5)

    assert not stepper.is_alive()
    [error] = errors
    assert str(error) == "Client was closed while this call was pending"


def test_plain_close_from_two_threads_runs_once():
    first_close_pending = threading.Event()
    release_first_close = threading.Event()

    class SessionClient(GenericEnvClient):
        async def _close_async(self):
            await super()._close_async()
            # Like MCPToolClient ending its server session after the socket.
            if not first_close_pending.is_set():
                first_close_pending.set()
                await asyncio.to_thread(release_first_close.wait)

    socket = AsyncMock()
    socket.state = State.OPEN
    with patch(
        "openenv.core.env_client.ws_connect",
        new_callable=AsyncMock,
        return_value=socket,
    ):
        client = SessionClient(base_url="http://localhost:9999")
        client.connect()
    loop_thread = client._sync_client._loop_thread
    errors = []

    def close():
        try:
            client.close()
        except Exception as exc:
            errors.append(exc)

    first = threading.Thread(target=close, daemon=True)
    try:
        first.start()
        assert first_close_pending.wait(timeout=5)
        assert client.close() is None
        assert loop_thread.is_alive()

        release_first_close.set()
        first.join(timeout=5)
        assert not first.is_alive()
        assert errors == []
        assert not loop_thread.is_alive()
    finally:
        release_first_close.set()
        client._sync_client._stop_loop()
