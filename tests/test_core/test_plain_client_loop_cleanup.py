# SPDX-License-Identifier: BSD-3-Clause

"""Plain synchronous clients release their internally-created event-loop thread,
and a close() in another thread does not strand a pending call."""

import asyncio
import logging
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from openenv.core.generic_client import GenericEnvClient
from openenv.core.sync_client import SyncEnvClient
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


def test_connect_cannot_reopen_socket_during_close(connected_client):
    closing = threading.Event()
    release = threading.Event()
    close_async = connected_client._close_async

    async def slow_close():
        await close_async()
        closing.set()
        await asyncio.to_thread(release.wait)

    with patch.object(connected_client, "_close_async", slow_close):
        thread = threading.Thread(target=connected_client.close, daemon=True)
        thread.start()
        try:
            assert closing.wait(5)
            with pytest.raises(RuntimeError, match="Client is closing"):
                connected_client.connect()
            assert connected_client._ws is None
        finally:
            release.set()
            thread.join(5)
    assert not thread.is_alive()
    assert connected_client.connect() is connected_client


def test_slow_drain_keeps_ownership_until_finished(connected_client):
    sync = connected_client._sync_client
    loop = sync._loop
    thread = sync._loop_thread
    draining = threading.Event()
    release = threading.Event()

    async def task():
        try:
            await asyncio.Event().wait()
        finally:
            draining.set()
            await asyncio.to_thread(release.wait)

    background = asyncio.run_coroutine_threadsafe(task(), loop)
    try:
        # Simulate the join deadline expiring while cancellation cleanup runs.
        with patch.object(thread, "join", side_effect=lambda timeout: draining.wait(5)):
            with pytest.raises(TimeoutError, match="stopping"):
                connected_client.close()
        assert draining.is_set()
        assert sync._loop_thread is thread
        with pytest.raises(RuntimeError, match="Client is closing"):
            connected_client.connect()
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert background.cancelled()
    assert connected_client.connect() is connected_client


def test_close_cancels_pending_connection_before_tearing_down(connected_client):
    connected_client.disconnect()
    connecting = threading.Event()
    release_handshake = asyncio.Event()
    close_async = connected_client._close_async
    errors = []

    async def handshake(*args, **kwargs):
        connecting.set()
        await release_handshake.wait()
        socket = AsyncMock()
        socket.state = State.OPEN
        return socket

    async def slow_close():
        await close_async()
        # A delayed handshake becomes ready after the socket has been detached.
        release_handshake.set()
        await asyncio.sleep(0)

    def connect():
        try:
            connected_client.connect()
        except RuntimeError as exc:
            errors.append(str(exc))

    with (
        patch("openenv.core.env_client.ws_connect", side_effect=handshake),
        patch.object(connected_client, "_close_async", slow_close),
    ):
        thread = threading.Thread(target=connect, daemon=True)
        thread.start()
        assert connecting.wait(5)
        connected_client.close()
        thread.join(5)
    assert not thread.is_alive()
    assert errors == ["Client was closed while this call was pending"]
    assert connected_client._ws is None


def test_new_session_racing_parent_close_releases_child(connected_client):
    parent = connected_client._sync_client
    child = GenericEnvClient(base_url="http://localhost:9999").sync()
    connecting = threading.Event()
    release = threading.Event()
    children = []

    async def handshake(*args, **kwargs):
        connecting.set()
        await asyncio.to_thread(release.wait)
        socket = AsyncMock()
        socket.state = State.OPEN
        return socket

    def new_session():
        children.append(parent.new_session())

    with (
        patch.object(
            connected_client, "_create_session_client", return_value=child.async_client
        ),
        patch("openenv.core.env_client.ws_connect", side_effect=handshake),
    ):
        opener = threading.Thread(target=new_session, daemon=True)
        closer = threading.Thread(target=parent.close, daemon=True)
        opener.start()
        try:
            assert connecting.wait(5)
            closer.start()
            deadline = time.monotonic() + 5
            while closer.is_alive() and not parent._closing:
                assert time.monotonic() < deadline
                time.sleep(0.001)
        finally:
            release.set()
            opener.join(5)
            closer.join(5)
    try:
        assert not opener.is_alive() and not closer.is_alive()
        assert children == [child]
        assert child.async_client._ws is None
        assert child._loop_thread is None
    finally:
        child.close()


def test_close_waits_for_cancelled_connect_cleanup(connected_client, monkeypatch):
    sync = connected_client._sync_client
    loop_thread = sync._loop_thread
    connecting = threading.Event()
    release = threading.Event()
    calls = []
    errors = []

    async def connect():
        connecting.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # Production MCP connects close their allocated session here.
            await connected_client.close()
            raise

    async def close():
        calls.append("start")
        await asyncio.to_thread(release.wait, 3)
        calls.append("end")

    def open_connection():
        try:
            connected_client.connect()
        except RuntimeError as exc:
            errors.append(str(exc))

    monkeypatch.setattr(
        "openenv.core.sync_client._SHUTDOWN_TIMEOUT", 0.2, raising=False
    )
    with (
        patch.object(connected_client, "_connect_async", connect),
        patch.object(connected_client, "_close_async", close),
    ):
        opener = threading.Thread(target=open_connection, daemon=True)
        opener.start()
        try:
            assert connecting.wait(5)
            with pytest.raises(TimeoutError, match="cancelling"):
                connected_client.close()
            assert sync._loop_thread is loop_thread
            assert calls == ["start"]
            with pytest.raises(RuntimeError, match="Client is closing"):
                connected_client.connect()
        finally:
            release.set()
            opener.join(5)
            loop_thread.join(5)
    assert calls == ["start", "end", "start", "end"]
    assert errors == ["Client was closed while this call was pending"]
    assert not loop_thread.is_alive()


def test_concurrent_first_sync_returns_one_wrapper(monkeypatch):
    client = GenericEnvClient(base_url="http://localhost:9999")
    original_init = SyncEnvClient.__init__
    constructing = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    wrappers = []

    def delayed_init(wrapper, env):
        if not constructing.is_set():
            constructing.set()
            assert release.wait(5)
        original_init(wrapper, env)

    def second_caller():
        second_started.set()
        wrappers.append(client.sync())

    monkeypatch.setattr(SyncEnvClient, "__init__", delayed_init)
    first = threading.Thread(target=lambda: wrappers.append(client.sync()))
    second = threading.Thread(target=second_caller)
    first.start()
    try:
        assert constructing.wait(5)
        second.start()
        assert second_started.wait(5)
        second.join(0.1)
    finally:
        release.set()
        first.join(5)
        second.join(5)
    assert len(wrappers) == 2
    assert wrappers[0] is wrappers[1] is client.sync()


def test_close_preserves_close_async_error_when_loop_join_times_out(
    connected_client, caplog
):
    sync = connected_client._sync_client
    loop = sync._loop
    thread = sync._loop_thread
    started = threading.Event()
    draining = threading.Event()
    release = threading.Event()

    async def task():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            draining.set()
            await asyncio.to_thread(release.wait)

    background = asyncio.run_coroutine_threadsafe(task(), loop)
    try:
        assert started.wait(5)
        with (
            caplog.at_level(logging.WARNING, logger="openenv.core.sync_client"),
            patch.object(
                connected_client,
                "_close_async",
                new_callable=AsyncMock,
                side_effect=ValueError("close failed"),
            ),
            patch.object(thread, "join", side_effect=lambda timeout: draining.wait(5)),
        ):
            with pytest.raises(ValueError, match="close failed") as exc_info:
                connected_client.close()
        assert draining.is_set()
        assert sync._loop_thread is thread
        if sys.version_info >= (3, 11):
            assert any(
                "TimeoutError: Timed out stopping sync client event loop" in note
                for note in exc_info.value.__notes__
            )
        assert any(
            "TimeoutError: Timed out stopping sync client event loop"
            in record.getMessage()
            for record in caplog.records
        )
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert background.cancelled()
    assert connected_client.connect() is connected_client


def test_close_preserves_setup_error_when_stop_loop_times_out(connected_client, caplog):
    sync = connected_client._sync_client
    loop = sync._loop
    thread = sync._loop_thread
    started = threading.Event()
    draining = threading.Event()
    release = threading.Event()

    async def task():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            draining.set()
            await asyncio.to_thread(release.wait)

    background = asyncio.run_coroutine_threadsafe(task(), loop)
    try:
        assert started.wait(5)
        with (
            caplog.at_level(logging.WARNING, logger="openenv.core.sync_client"),
            patch.object(
                sync,
                "_claim_sync_mode",
                side_effect=RuntimeError("wrong mode"),
            ),
            patch.object(thread, "join", side_effect=lambda timeout: draining.wait(5)),
        ):
            with pytest.raises(RuntimeError, match="wrong mode") as exc_info:
                connected_client.close()
        assert draining.is_set()
        if sys.version_info >= (3, 11):
            assert any(
                "TimeoutError: Timed out stopping sync client event loop" in note
                for note in exc_info.value.__notes__
            )
        assert any(
            "TimeoutError: Timed out stopping sync client event loop"
            in record.getMessage()
            for record in caplog.records
        )
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert background.cancelled()


def test_close_preserves_setup_error_when_stop_loop_raises_runtime_error(
    connected_client, caplog
):
    sync = connected_client._sync_client
    with (
        caplog.at_level(logging.WARNING, logger="openenv.core.sync_client"),
        patch.object(sync, "_claim_sync_mode", side_effect=ValueError("setup failed")),
        patch.object(
            sync,
            "_stop_loop",
            side_effect=RuntimeError("Event loop is closed"),
        ),
    ):
        with pytest.raises(ValueError, match="setup failed") as exc_info:
            connected_client.close()
    if sys.version_info >= (3, 11):
        assert any(
            "RuntimeError: Event loop is closed" in note
            for note in exc_info.value.__notes__
        )
    assert any(
        "RuntimeError: Event loop is closed" in record.getMessage()
        for record in caplog.records
    )


def test_close_logs_cleanup_error_without_add_note_on_python_310(
    connected_client, caplog, monkeypatch
):
    sync = connected_client._sync_client
    monkeypatch.setattr(
        "openenv.core.sync_client.sys",
        SimpleNamespace(version_info=(3, 10, 0)),
        raising=False,
    )
    with (
        caplog.at_level(logging.WARNING, logger="openenv.core.sync_client"),
        patch.object(sync, "_claim_sync_mode", side_effect=ValueError("setup failed")),
        patch.object(
            sync,
            "_stop_loop",
            side_effect=RuntimeError("Event loop is closed"),
        ),
    ):
        with pytest.raises(ValueError, match="setup failed") as exc_info:
            connected_client.close()
    assert "__notes__" not in vars(exc_info.value)
    assert any(
        "RuntimeError: Event loop is closed" in record.getMessage()
        for record in caplog.records
    )
