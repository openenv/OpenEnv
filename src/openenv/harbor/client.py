"""Typed client for a deployed harbor_env server.

Two surfaces, matching the server: the Task API for discovery (plain HTTP, cheap, side-effect free)
and one MCP tool for execution (a single long call).

```python
from openenv.harbor.client import HarborEnv

with HarborEnv(base_url="http://localhost:8000") as env:
    split = env.splits()[0]["name"]
    print(env.num_tasks(split))
    result = env.run_rollout(split=split, task_index=0, harness="opencode", sandbox="e2b")
    print(result.reward, result.turns[0].completion_token_ids[:8])
```
"""

from __future__ import annotations

import inspect
import json
import os
import weakref
from collections.abc import Callable
from typing import Any

import httpx
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.mcp_client import MCPToolClient
from openenv.core.utils import run_async_safely

from .models import HarborRolloutResult, HarborTaskRef

# A rollout is minutes. The base client defaults to 60s, which fires mid-run.
_DEFAULT_MESSAGE_TIMEOUT_S = 1800.0


def _default_message_timeout_s() -> float:
    """`OPENENV_HARBOR_ROLLOUT_TIMEOUT_S` when set (the server's limit too), else 1800s."""
    raw = os.environ.get("OPENENV_HARBOR_ROLLOUT_TIMEOUT_S", "").strip()
    return float(raw) if raw else _DEFAULT_MESSAGE_TIMEOUT_S


class HarborEnv(MCPToolClient):
    """Client for `harbor_env`.

    Args:
        base_url (`str`):
            Server root, e.g. `http://localhost:8000`.
        message_timeout_s (`float`, *optional*):
            Websocket message timeout. Defaults to `OPENENV_HARBOR_ROLLOUT_TIMEOUT_S` when set, else
            1800s: well above the base client's 60s because a single rollout runs for minutes and that
            default would time out mid-call.
    """

    def __init__(
        self,
        base_url: str,
        *,
        message_timeout_s: float | None = None,
        _release_slot: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> None:
        if message_timeout_s is None:
            message_timeout_s = _default_message_timeout_s()
        super().__init__(
            base_url=base_url, message_timeout_s=message_timeout_s, **kwargs
        )
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=120.0)
        self._release_slot = (
            weakref.finalize(self, _release_slot) if _release_slot is not None else None
        )

    # --- discovery (Task API) --------------------------------------------
    def splits(self) -> list[dict[str, Any]]:
        """Datasets this server offers, with task counts."""
        return self._http.get("/harbor_env/splits").raise_for_status().json()

    def num_tasks(self, split: str = "") -> int:
        payload = self._post("/harbor_env/num_tasks", {"split": split})
        return int(payload.get("num_tasks", 0))

    def get_task(self, split: str, index: int) -> HarborTaskRef:
        payload = self._post("/harbor_env/task", {"split": split, "index": index})
        return HarborTaskRef.model_validate(payload.get("task", payload))

    def get_task_range(
        self, split: str, start: int = 0, stop: int = 20
    ) -> list[HarborTaskRef]:
        payload = self._post(
            "/harbor_env/task_range", {"split": split, "start": start, "stop": stop}
        )
        return [HarborTaskRef.model_validate(t) for t in payload.get("tasks", [])]

    # --- execution (MCP) ---------------------------------------------------
    def run_rollout(
        self,
        *,
        split: str = "",
        task_index: int = 0,
        harness: str = "opencode",
        sandbox: str = "e2b",
        reward_key: str = "",
        keep_sandbox: bool = False,
        force_build: bool = False,
        llm_url: str = "",
        model: str = "",
        api_key: str = "",
        auth_header: str = "",
        provider: str = "openai",
        purpose: str = "auto",
        eval_sampling: dict[str, Any] | None = None,
        agent_timeout_sec: float = 0.0,
        agent_step_limit: int = 0,
        sampling: dict[str, Any] | None = None,
        top_logprobs: int = 0,
    ) -> HarborRolloutResult:
        """Run one rollout and return its result.

        `harness` and `sandbox` are per-call, so consecutive rollouts can use different agents and
        different backends against the same server.

        Args:
            split (`str`, *optional*):
                Dataset spec. Defaults to the server's first.
            task_index (`int`, *optional*, defaults to `0`):
                Index into the split.
            harness (`str`, *optional*, defaults to `"opencode"`):
                A validated seam name, or a `module:Class` import path for your own agent.
            sandbox (`str`, *optional*, defaults to `"e2b"`):
                Harbor environment type, e.g. `e2b` or `modal`.
            reward_key (`str`, *optional*):
                Which reward key is the training signal, for multi-reward tasks.
            llm_url (`str`, *optional*):
                Engine for THIS rollout. Probed on first use (cached per engine) and the measured
                tier decides `rollout_type`: token ids plus processed logprobs give `train`, anything
                less gives `eval`. Omit to use whatever engine the server was booted with, if any.
            model (`str`, *optional*):
                Served model id at `llm_url`. Resolved automatically when that endpoint serves
                exactly one model.
            api_key (`str`, *optional*):
                Credential for `llm_url`, when it is token-gated.
            auth_header (`str`, *optional*):
                Header to send the credential under, when not `Authorization`.
            agent_step_limit (`int`, *optional*):
                Cap model calls at the proxy, including auxiliary calls, and set a native step
                limit where supported. `0` leaves model calls uncapped.
            agent_timeout_sec (`float`, *optional*):
                Override the agent's execution timeout; `0` uses the task's configured value.
                Sandbox setup retains its separate build and healthcheck timeouts.
            sampling (`dict`, *optional*):
                Explicit full-vocabulary training policy, e.g. `{"temperature": 0.8}`. Use the
                trainer's recompute temperature. Requested and submitted policies remain separate.
            top_logprobs (`int`, *optional*, defaults to `0`):
                How many of the sampler's most likely tokens to record, with their logprobs, at
                each sampled position. Turns then carry `per_token_top_logps`.

        Returns:
            [`HarborRolloutResult`]: Reward, per-turn token ids and logprobs, and findings.
        """
        raw = self._call(
            "run_rollout",
            split=split,
            task_index=task_index,
            harness=harness,
            sandbox=sandbox,
            reward_key=reward_key,
            keep_sandbox=keep_sandbox,
            force_build=force_build,
            llm_url=llm_url,
            model=model,
            api_key=api_key,
            auth_header=auth_header,
            # Preserve the established OpenAI/auto wire contract with older
            # servers. Explicit new semantics must still be sent (and rejected
            # by a server that cannot implement them).
            **({"provider": provider} if provider != "openai" else {}),
            **({"purpose": purpose} if purpose != "auto" else {}),
            **({"eval_sampling": eval_sampling} if eval_sampling is not None else {}),
            agent_timeout_sec=agent_timeout_sec,
            agent_step_limit=agent_step_limit,
            **({"sampling": sampling} if sampling is not None else {}),
            **({"top_logprobs": top_logprobs} if top_logprobs else {}),
        )
        return HarborRolloutResult.model_validate_json(_as_text(raw))

    def capabilities(self) -> dict[str, Any]:
        """Harnesses, sandboxes, datasets and LLM status for this server."""
        return json.loads(_as_text(self._call("capabilities")))

    # --- internals ---------------------------------------------------------
    def _call(self, name: str, **kwargs: Any) -> Any:
        """Call an MCP tool from synchronous code.

        `MCPToolClient.call_tool` cannot be used here. It is a coroutine that internally does
        `await self.step(action)`, but `EnvClient.step` dispatches on execution mode and returns a
        concrete `StepResult` in sync mode, so awaiting it raises `TypeError: object StepResult
        can't be used in 'await' expression`. Driving `step` directly works in both modes.
        """
        result = self.step(CallToolAction(tool_name=name, arguments=kwargs))
        if inspect.isawaitable(result):  # async mode returns an awaitable instead
            result = run_async_safely(result)

        observation = result.observation
        if isinstance(observation, CallToolObservation):
            if observation.error is not None:
                raise RuntimeError(
                    f"tool {name!r} failed: {observation.error.message} "
                    f"({observation.error.error_type.value})"
                )
            return observation.result
        return observation

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._http.post(path, json=body).raise_for_status().json()

    def close(self) -> Any:
        # Harbor's task/discovery API and ResourceSession.close() are synchronous.
        # A client that has only used HTTP has no execution mode yet, even if its
        # caller has a running event loop. Finish closing it before returning.
        if self._execution_mode is None:
            return self._run_sync(self._close_async, stop_loop=True)
        return super().close()

    async def _close_async(self) -> None:
        try:
            try:
                self._http.close()
            finally:
                await super()._close_async()
        finally:
            if self._release_slot is not None:
                self._release_slot()  # A finalizer runs at most once.


def _as_text(raw: Any) -> str:
    """MCP tool results arrive as text content; unwrap whatever shape the transport used."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        content = raw.get("content")
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and "text" in first:
                return str(first["text"])
        return json.dumps(raw)
    if isinstance(raw, list) and raw:
        first = raw[0]
        return str(getattr(first, "text", first))
    return str(raw)
