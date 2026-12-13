# SPDX-License-Identifier: BSD-3-Clause

"""Lifecycle coverage for MCP tool calls exposed by the environment server."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastmcp import FastMCP
from fastmcp.client.client import CallToolResult
from mcp.types import TextContent
from openenv.core.env_server.http_server import create_app, HTTPEnvServer
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import Action, Observation, State


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class LifecycleMCPEnvironment(MCPEnvironment):
    """Small MCP environment with injectable episode limits."""

    def __init__(
        self,
        clock: Callable[[], float],
        max_steps: int = 2,
        time_limit_s: float = 10.0,
    ) -> None:
        self.clock = clock
        self.max_steps = max_steps
        self.time_limit_s = time_limit_s
        self.started_at = clock()
        self.done = False
        self.tool_calls = 0
        self._state = State(episode_id="lifecycle", step_count=0)

        server = FastMCP("lifecycle-test")

        @server.tool
        def record(value: int = 1) -> int:
            self.tool_calls += 1
            return value

        @server.tool
        def fail() -> None:
            raise RuntimeError("tool failed")

        @server.tool
        def return_string() -> str:
            return "tool result"

        @server.tool
        def return_dict() -> dict[str, object]:
            return {"value": 7, "nested": {"ok": True}}

        @server.tool
        def return_none() -> None:
            return None

        super().__init__(server)

        @self.tool()
        def decorated_string() -> str:
            return "decorated tool result"

        @self.tool()
        def decorated_none() -> None:
            return None

        @self.tool(mode="production")
        def mode_string() -> str:
            return "mode tool result"

        @self.tool(mode="production")
        def mode_none() -> None:
            return None

    def reset(self, **_: Any) -> Observation:
        self.started_at = self.clock()
        self.done = False
        self.tool_calls = 0
        self._state = State(episode_id="lifecycle", step_count=0)
        return Observation(done=False, reward=0.0)

    def _step_impl(self, action: Action, **_: Any) -> Observation:
        return Observation(metadata={"action": str(action)})

    def _finish(self, observation: Observation) -> Observation:
        if (
            self._state.step_count >= self.max_steps
            or self.clock() - self.started_at >= self.time_limit_s
        ):
            self.done = True
            observation.done = True
        return observation

    def step(self, action: Action, **kwargs: Any) -> Observation:
        if self.done:
            return Observation(done=True)
        self._state.step_count += 1
        return self._finish(super().step(action, **kwargs))

    async def step_async(self, action: Action, **kwargs: Any) -> Observation:
        if self.done:
            return Observation(done=True)
        self._state.step_count += 1
        return self._finish(await super().step_async(action, **kwargs))

    @property
    def state(self) -> State:
        return self._state


class YieldingLifecycleMCPEnvironment(LifecycleMCPEnvironment):
    """Lifecycle environment that pauses between its limit check and step."""

    def __init__(self, clock: Callable[[], float]) -> None:
        super().__init__(clock, max_steps=1)
        self.first_step_started = asyncio.Event()
        self.release_steps = asyncio.Event()
        self.active_steps = 0
        self.max_active_steps = 0

    async def step_async(self, action: Action, **kwargs: Any) -> Observation:
        if self.done:
            return Observation(done=True)
        self.active_steps += 1
        self.max_active_steps = max(self.max_active_steps, self.active_steps)
        self.first_step_started.set()
        await self.release_steps.wait()
        try:
            self._state.step_count += 1
            return self._finish(await MCPEnvironment.step_async(self, action, **kwargs))
        finally:
            self.active_steps -= 1


class CoordinatedLifecycleMCPEnvironment(LifecycleMCPEnvironment):
    """Lifecycle environment with observable async operation boundaries."""

    mcp_session = None

    def __init__(self, clock: Callable[[], float]) -> None:
        super().__init__(clock)
        self.step_started = threading.Event()
        self.reset_started = threading.Event()
        self.release = threading.Event()
        self.operations: list[str] = []
        self.active_operations = 0
        self.max_active_operations = 0
        self.closed_while_active = False

    async def _enter(self, operation: str, started: threading.Event) -> None:
        self.operations.append(f"{operation}_enter")
        self.active_operations += 1
        self.max_active_operations = max(
            self.max_active_operations, self.active_operations
        )
        started.set()
        while not self.release.is_set():
            await asyncio.sleep(0)

    def _exit(self, operation: str) -> None:
        self.active_operations -= 1
        self.operations.append(f"{operation}_exit")

    def close(self) -> None:
        self.closed_while_active = self.active_operations > 0
        super().close()

    async def reset_async(self, **_: Any) -> Observation:
        await self._enter("reset", self.reset_started)
        self._exit("reset")
        return Observation()

    async def step_async(self, action: Action, **_: Any) -> Observation:
        await self._enter("step", self.step_started)
        self._exit("step")
        return CallToolObservation(
            tool_name=action.tool_name,
            result=action.arguments.get("value"),
        )


class SyncResetAsyncStepEnvironment(LifecycleMCPEnvironment):
    """Environment with sync reset and observable async step boundaries."""

    def __init__(self, clock: Callable[[], float]) -> None:
        super().__init__(clock)
        self.step_started = threading.Event()
        self.reset_started = threading.Event()
        self.release = threading.Event()
        self.operations: list[str] = []
        self.active_operations = 0
        self.max_active_operations = 0

    def _enter(self, operation: str, started: threading.Event) -> None:
        self.operations.append(f"{operation}_enter")
        self.active_operations += 1
        self.max_active_operations = max(
            self.max_active_operations, self.active_operations
        )
        started.set()

    def _exit(self, operation: str) -> None:
        self.active_operations -= 1
        self.operations.append(f"{operation}_exit")

    def reset(self, **_: Any) -> Observation:
        self._enter("reset", self.reset_started)
        self.release.wait(timeout=1)
        self._exit("reset")
        return Observation()

    async def step_async(self, action: Action, **_: Any) -> Observation:
        self._enter("step", self.step_started)
        while not self.release.is_set():
            await asyncio.sleep(0)
        self._exit("step")
        return CallToolObservation(
            tool_name=action.tool_name,
            result=action.arguments.get("value"),
        )


class DirectMCPEnvironment(MCPEnvironment):
    """MCP environment that retains the base class direct dispatch."""

    def __init__(self) -> None:
        self.tool_calls = 0
        self._state = State(episode_id="direct", step_count=0)
        server = FastMCP("direct-test")

        @server.tool
        def record() -> str:
            self.tool_calls += 1
            return "direct"

        super().__init__(server)

        @self.tool(mode="production")
        def mode_string() -> str:
            return "mode tool result"

        @self.tool(mode="production")
        def mode_none() -> None:
            return None

    def reset(self, **_: Any) -> Observation:
        return Observation()

    def _step_impl(self, action: Action, **_: Any) -> Observation:
        return Observation(metadata={"action": str(action)})

    @property
    def state(self) -> State:
        return self._state


class SyncOnlyMCPEnvironment(DirectMCPEnvironment):
    """MCP environment that overrides only the synchronous step method."""

    def __init__(self) -> None:
        self.step_calls = 0
        super().__init__()

    def step(self, action: Action, **kwargs: Any) -> Observation:
        self.step_calls += 1
        return super().step(action, **kwargs)


class DirectToolEnvironment(Environment):
    """Environment exposing a FastMCP server without an async step override."""

    def __init__(self) -> None:
        super().__init__()
        self._state = State(episode_id="direct-tool", step_count=0)
        server = FastMCP("direct-tool-test")

        @server.tool
        def return_string() -> str:
            return "tool result"

        @server.tool
        def return_dict() -> dict[str, object]:
            return {"value": 7, "nested": {"ok": True}}

        @server.tool
        def return_none() -> None:
            return None

        @server.tool
        def decorated_string() -> str:
            return "decorated tool result"

        @server.tool
        def decorated_none() -> None:
            return None

        self.mcp_server = server

    def reset(self, **_: Any) -> Observation:
        return Observation()

    def step(self, action: Action, **_: Any) -> Observation:
        return Observation(metadata={"action": str(action)})

    @property
    def state(self) -> State:
        return self._state


def make_app(factory: Callable[[], Environment]):
    return create_app(
        env=factory,
        action_cls=CallToolAction,
        observation_cls=CallToolObservation,
        mode="production",
    )


def create_session(client: TestClient) -> str:
    response = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "method": "openenv/session/create",
            "params": {},
            "id": 1,
        },
    )
    return response.json()["result"]["session_id"]


def call_tool(client: TestClient, session_id: str, request_id: int = 2) -> dict:
    response = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "name": "record",
                "arguments": {"value": request_id},
                "session_id": session_id,
            },
            "id": request_id,
        },
    )
    return response.json()


def test_http_mcp_calls_use_step_and_stop_at_limit() -> None:
    clock = FakeClock()
    instances: list[LifecycleMCPEnvironment] = []

    def factory() -> LifecycleMCPEnvironment:
        env = LifecycleMCPEnvironment(clock)
        instances.append(env)
        return env

    with TestClient(make_app(factory)) as client:
        session_id = create_session(client)
        env = instances[-1]

        assert "result" in call_tool(client, session_id, 2)
        second = call_tool(client, session_id, 3)
        after_end = call_tool(client, session_id, 4)

        assert "result" in second
        assert after_end["result"] is None
        assert env.state.step_count == 2
        assert env.tool_calls == 2
        assert env.done is True


async def test_concurrent_http_mcp_calls_serialize_step_async() -> None:
    clock = FakeClock()
    instances: list[YieldingLifecycleMCPEnvironment] = []

    def factory() -> YieldingLifecycleMCPEnvironment:
        env = YieldingLifecycleMCPEnvironment(clock)
        instances.append(env)
        return env

    app = FastAPI()
    server = HTTPEnvServer(factory, CallToolAction, CallToolObservation)
    server.register_routes(app, mode="production")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        create_response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "openenv/session/create",
                "params": {},
                "id": 1,
            },
        )
        session_id = create_response.json()["result"]["session_id"]
        env = instances[-1]

        async def call(request_id: int) -> dict:
            response = await client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {
                        "name": "record",
                        "arguments": {"value": request_id},
                        "session_id": session_id,
                    },
                    "id": request_id,
                },
            )
            return response.json()

        async def wait_for_second_call() -> None:
            while not (
                server._session_step_locks[session_id]._waiters or env.active_steps == 2
            ):
                await asyncio.sleep(0)

        first_call = asyncio.create_task(call(2))
        await env.first_step_started.wait()
        second_call = asyncio.create_task(call(3))
        await asyncio.wait_for(wait_for_second_call(), timeout=1)
        env.release_steps.set()
        responses = await asyncio.gather(first_call, second_call)

    assert sum(response["result"] is not None for response in responses) == 1
    assert env.state.step_count == 1
    assert env.tool_calls == 1
    assert env.max_active_steps == 1


def test_websocket_reset_and_http_mcp_call_do_not_overlap() -> None:
    clock = FakeClock()
    instances: list[CoordinatedLifecycleMCPEnvironment] = []

    def factory() -> CoordinatedLifecycleMCPEnvironment:
        env = CoordinatedLifecycleMCPEnvironment(clock)
        instances.append(env)
        return env

    app = FastAPI()
    server = HTTPEnvServer(factory, CallToolAction, CallToolObservation)
    server.register_routes(app, mode="production")

    with TestClient(app) as client:
        session_id = create_session(client)
        env = instances[-1]

        with client.websocket_connect(f"/ws?session_id={session_id}") as websocket:
            with ThreadPoolExecutor(max_workers=1) as executor:
                call = executor.submit(call_tool, client, session_id, 2)
                assert env.step_started.wait(timeout=1)

                websocket.send_json({"type": "reset", "data": {}})
                deadline = time.monotonic() + 1
                while (
                    not env.reset_started.is_set()
                    and not server._session_step_locks[session_id]._waiters
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.001)
                assert (
                    env.reset_started.is_set()
                    or server._session_step_locks[session_id]._waiters
                )

                env.release.set()
                call_response = call.result(timeout=1)
                reset_response = websocket.receive_json()

    assert "result" in call_response
    assert reset_response["type"] == "observation"
    assert env.max_active_operations == 1
    assert env.operations == [
        "step_enter",
        "step_exit",
        "reset_enter",
        "reset_exit",
    ]


def test_sync_websocket_reset_and_async_http_mcp_call_do_not_overlap() -> None:
    clock = FakeClock()
    instances: list[SyncResetAsyncStepEnvironment] = []

    def factory() -> SyncResetAsyncStepEnvironment:
        env = SyncResetAsyncStepEnvironment(clock)
        instances.append(env)
        return env

    app = FastAPI()
    server = HTTPEnvServer(factory, CallToolAction, CallToolObservation)
    server.register_routes(app, mode="production")

    with TestClient(app) as client:
        session_id = create_session(client)
        env = instances[-1]

        with client.websocket_connect(f"/ws?session_id={session_id}") as websocket:
            with ThreadPoolExecutor(max_workers=1) as executor:
                call = executor.submit(call_tool, client, session_id, 2)
                assert env.step_started.wait(timeout=1)

                websocket.send_json({"type": "reset", "data": {}})
                deadline = time.monotonic() + 1
                while (
                    not env.reset_started.is_set()
                    and not server._session_step_locks[session_id]._waiters
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.001)
                assert (
                    env.reset_started.is_set()
                    or server._session_step_locks[session_id]._waiters
                )

                env.release.set()
                call_response = call.result(timeout=1)
                reset_response = websocket.receive_json()

    assert "result" in call_response
    assert reset_response["type"] == "observation"
    assert env.max_active_operations == 1
    assert env.operations == [
        "step_enter",
        "step_exit",
        "reset_enter",
        "reset_exit",
    ]


async def test_queued_http_mcp_call_does_not_step_after_session_close() -> None:
    clock = FakeClock()
    instances: list[CoordinatedLifecycleMCPEnvironment] = []

    def factory() -> CoordinatedLifecycleMCPEnvironment:
        env = CoordinatedLifecycleMCPEnvironment(clock)
        instances.append(env)
        return env

    app = FastAPI()
    server = HTTPEnvServer(factory, CallToolAction, CallToolObservation)
    server.register_routes(app, mode="production")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        create_response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "openenv/session/create",
                "params": {},
                "id": 1,
            },
        )
        session_id = create_response.json()["result"]["session_id"]
        env = instances[-1]

        async def call(request_id: int) -> dict:
            response = await client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {
                        "name": "record",
                        "arguments": {"value": request_id},
                        "session_id": session_id,
                    },
                    "id": request_id,
                },
            )
            return response.json()

        async def wait_for_queued_call() -> None:
            while not server._session_step_locks[session_id]._waiters:
                await asyncio.sleep(0)

        first_call = asyncio.create_task(call(2))
        while not env.step_started.is_set():
            await asyncio.sleep(0)
        second_call = asyncio.create_task(call(3))
        await asyncio.wait_for(wait_for_queued_call(), timeout=1)

        close_call = asyncio.create_task(
            client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "method": "openenv/session/close",
                    "params": {"session_id": session_id},
                    "id": 4,
                },
            )
        )
        while session_id in server._sessions:
            await asyncio.sleep(0)
        assert not close_call.done()
        env.release.set()
        first_response, second_response, close_response = await asyncio.gather(
            first_call, second_call, close_call
        )

    assert close_response.json()["result"]["closed"] is True
    assert "result" in first_response
    assert second_response["error"]["code"] == -32602
    assert second_response["error"]["message"] == f"Unknown session_id: {session_id}"
    assert env.operations == ["step_enter", "step_exit"]
    assert env.closed_while_active is False


async def test_destroy_session_waits_for_in_flight_step() -> None:
    clock = FakeClock()
    instances: list[CoordinatedLifecycleMCPEnvironment] = []

    def factory() -> CoordinatedLifecycleMCPEnvironment:
        env = CoordinatedLifecycleMCPEnvironment(clock)
        instances.append(env)
        return env

    app = FastAPI()
    server = HTTPEnvServer(factory, CallToolAction, CallToolObservation)
    server.register_routes(app, mode="production")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        create_response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "openenv/session/create",
                "params": {},
                "id": 1,
            },
        )
        session_id = create_response.json()["result"]["session_id"]
        env = instances[-1]

        step_call = asyncio.create_task(
            client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {
                        "name": "record",
                        "arguments": {"value": 2},
                        "session_id": session_id,
                    },
                    "id": 2,
                },
            )
        )
        while not env.step_started.is_set():
            await asyncio.sleep(0)

        destroy_call = asyncio.create_task(server._destroy_session(session_id))
        while session_id in server._sessions:
            await asyncio.sleep(0)
        assert not destroy_call.done()

        env.release.set()
        step_response, _ = await asyncio.gather(step_call, destroy_call)

    assert "result" in step_response.json()
    assert env.operations == ["step_enter", "step_exit"]
    assert env.closed_while_active is False


def test_mcp_websocket_calls_use_step_once() -> None:
    clock = FakeClock()
    instances: list[LifecycleMCPEnvironment] = []

    def factory() -> LifecycleMCPEnvironment:
        env = LifecycleMCPEnvironment(clock)
        instances.append(env)
        return env

    with TestClient(make_app(factory)) as client:
        with client.websocket_connect("/mcp") as websocket:
            for request_id in (1, 2, 3):
                websocket.send_json(
                    {
                        "jsonrpc": "2.0",
                        "method": "tools/call",
                        "params": {
                            "name": "record",
                            "arguments": {"value": request_id},
                        },
                        "id": request_id,
                    }
                )
                response = websocket.receive_json()

        env = instances[-1]
        assert response["result"] is None
        assert env.state.step_count == 2
        assert env.tool_calls == 2


def test_mcp_websocket_call_after_http_close_has_no_step_lock_key_error() -> None:
    clock = FakeClock()

    with TestClient(make_app(lambda: LifecycleMCPEnvironment(clock))) as client:
        with client.websocket_connect("/mcp") as websocket:
            websocket.send_json(
                {
                    "jsonrpc": "2.0",
                    "method": "openenv/session/create",
                    "params": {},
                    "id": 1,
                }
            )
            session_id = websocket.receive_json()["result"]["session_id"]

            closed = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "method": "openenv/session/close",
                    "params": {"session_id": session_id},
                    "id": 2,
                },
            ).json()
            assert closed["result"]["closed"] is True

            websocket.send_json(
                {
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {"name": "record", "arguments": {"value": 3}},
                    "id": 3,
                }
            )
            response = websocket.receive_json()

    assert not (
        response.get("error", {}).get("code") == -32603
        and session_id in response["error"]["message"]
    )


def test_http_mcp_and_websocket_step_share_one_episode_without_double_counting() -> (
    None
):
    clock = FakeClock()
    instances: list[LifecycleMCPEnvironment] = []

    def factory() -> LifecycleMCPEnvironment:
        env = LifecycleMCPEnvironment(clock)
        instances.append(env)
        return env

    with TestClient(make_app(factory)) as client:
        session_id = create_session(client)
        env = instances[-1]
        call_tool(client, session_id)

        with client.websocket_connect(f"/ws?session_id={session_id}") as websocket:
            websocket.send_json(
                {
                    "type": "step",
                    "data": {
                        "type": "call_tool",
                        "tool_name": "record",
                        "arguments": {"value": 3},
                    },
                }
            )
            response = websocket.receive_json()

        assert response["type"] == "observation"
        assert response["data"]["done"] is True
        assert env.state.step_count == 2
        assert env.tool_calls == 2


def test_time_limit_and_calls_after_episode_end() -> None:
    clock = FakeClock()
    instances: list[LifecycleMCPEnvironment] = []

    def factory() -> LifecycleMCPEnvironment:
        env = LifecycleMCPEnvironment(clock)
        instances.append(env)
        return env

    with TestClient(make_app(factory)) as client:
        session_id = create_session(client)
        env = instances[-1]
        clock.advance(11)

        first = call_tool(client, session_id)
        after_end = call_tool(client, session_id, 3)

        assert "result" in first
        assert after_end["result"] is None
        assert env.state.step_count == 1
        assert env.tool_calls == 1
        assert env.done is True


def test_tools_list_does_not_count_as_a_step() -> None:
    clock = FakeClock()
    instances: list[LifecycleMCPEnvironment] = []

    def factory() -> LifecycleMCPEnvironment:
        env = LifecycleMCPEnvironment(clock)
        instances.append(env)
        return env

    with TestClient(make_app(factory)) as client:
        session_id = create_session(client)
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "tools/list",
                "params": {"session_id": session_id},
                "id": 2,
            },
        )

        assert "tools" in response.json()["result"]
        assert instances[-1].state.step_count == 0


def test_tool_errors_map_to_json_rpc_codes() -> None:
    clock = FakeClock()

    with TestClient(make_app(lambda: LifecycleMCPEnvironment(clock))) as client:
        session_id = create_session(client)
        missing = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {
                    "name": "missing",
                    "session_id": session_id,
                },
                "id": 2,
            },
        ).json()
        failed = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"name": "fail", "session_id": session_id},
                "id": 3,
            },
        ).json()

        assert missing["error"]["code"] == -32602
        assert failed["error"]["code"] == -32603


def test_environment_without_step_override_keeps_direct_dispatch() -> None:
    instances: list[DirectMCPEnvironment] = []

    def factory() -> DirectMCPEnvironment:
        env = DirectMCPEnvironment()
        instances.append(env)
        return env

    with TestClient(make_app(factory)) as client:
        session_id = create_session(client)
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"name": "record", "session_id": session_id},
                "id": 2,
            },
        ).json()

        assert "result" in response
        assert instances[-1].tool_calls == 1
        assert instances[-1].state.step_count == 0


def test_step_lifecycle_keeps_direct_tool_result_shape() -> None:
    clock = FakeClock()

    def call_results(factory: Callable[[], Environment]) -> list[object]:
        with TestClient(make_app(factory)) as client:
            session_id = create_session(client)
            return [
                client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "method": "tools/call",
                        "params": {"name": tool_name, "session_id": session_id},
                        "id": request_id,
                    },
                ).json()["result"]
                for request_id, tool_name in enumerate(
                    ("return_string", "return_dict", "return_none"), start=2
                )
            ]

    direct_results = call_results(DirectToolEnvironment)
    lifecycle_results = call_results(lambda: LifecycleMCPEnvironment(clock))

    assert (
        lifecycle_results
        == direct_results
        == [
            "tool result",
            {"value": 7, "nested": {"ok": True}},
            None,
        ]
    )


def test_step_lifecycle_keeps_mode_tool_result_shape() -> None:
    clock = FakeClock()

    def call_results(factory: Callable[[], Environment]) -> list[object]:
        with TestClient(make_app(factory)) as client:
            session_id = create_session(client)
            return [
                client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "method": "tools/call",
                        "params": {"name": tool_name, "session_id": session_id},
                        "id": request_id,
                    },
                ).json()["result"]
                for request_id, tool_name in enumerate(
                    ("mode_string", "mode_none"), start=2
                )
            ]

    direct_results = call_results(DirectMCPEnvironment)
    lifecycle_results = call_results(lambda: LifecycleMCPEnvironment(clock))

    assert lifecycle_results == direct_results


def test_step_lifecycle_keeps_decorated_tool_result_shape() -> None:
    clock = FakeClock()

    def call_results(factory: Callable[[], Environment]) -> list[object]:
        with TestClient(make_app(factory)) as client:
            session_id = create_session(client)
            return [
                client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "method": "tools/call",
                        "params": {"name": tool_name, "session_id": session_id},
                        "id": request_id,
                    },
                ).json()["result"]
                for request_id, tool_name in enumerate(
                    ("decorated_string", "decorated_none"), start=2
                )
            ]

    direct_results = call_results(DirectToolEnvironment)
    lifecycle_results = call_results(lambda: LifecycleMCPEnvironment(clock))

    assert lifecycle_results == direct_results == ["decorated tool result", None]


def test_step_lifecycle_falls_back_to_wrapped_structured_content() -> None:
    clock = FakeClock()

    async def return_hydration_failure(
        _tool_name: str, _arguments: dict
    ) -> CallToolResult:
        return CallToolResult(
            content=[TextContent(type="text", text="tool result")],
            structured_content={"result": "tool result"},
            meta={"fastmcp": {"wrap_result": True}},
            data=None,
            is_error=False,
        )

    def factory() -> LifecycleMCPEnvironment:
        env = LifecycleMCPEnvironment(clock)
        env._async_call_tool = return_hydration_failure
        return env

    with TestClient(make_app(factory)) as client:
        session_id = create_session(client)
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"name": "return_string", "session_id": session_id},
                "id": 2,
            },
        ).json()

    assert response["result"] == "tool result"


def test_environment_with_only_sync_step_override_keeps_direct_dispatch() -> None:
    instances: list[SyncOnlyMCPEnvironment] = []

    def factory() -> SyncOnlyMCPEnvironment:
        env = SyncOnlyMCPEnvironment()
        instances.append(env)
        return env

    with TestClient(make_app(factory)) as client:
        session_id = create_session(client)
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"name": "record", "session_id": session_id},
                "id": 2,
            },
        ).json()

        # This matches the current WebSocket step dispatch for a sync-only override.
        assert "result" in response
        assert instances[-1].tool_calls == 1
        assert instances[-1].step_calls == 0


def test_http_mcp_call_without_session_runs_one_step_on_a_fresh_environment() -> None:
    clock = FakeClock()
    instances: list[LifecycleMCPEnvironment] = []

    def factory() -> LifecycleMCPEnvironment:
        env = LifecycleMCPEnvironment(clock, max_steps=1)
        instances.append(env)
        return env

    with TestClient(make_app(factory)) as client:
        responses = [
            client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {"name": "record"},
                    "id": request_id,
                },
            ).json()
            for request_id in (1, 2)
        ]

        assert all("result" in response for response in responses)
        assert all(response["result"] is not None for response in responses)
        assert [env.state.step_count for env in instances[-2:]] == [1, 1]
