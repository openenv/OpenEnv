# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Member runtimes: how a member thinks.

- `ToolLoopRuntime` (`harness: tool-loop`): chat completions against the capture proxy with the
  member's own key, plus the team's world tools. Resumable: a later `member.run(prompt)` continues
  the same conversation, so rounds, pipelines and wake-on-message work.
- `ScriptedRuntime` (`harness: scripted`): no model. Plays a list of tool calls per member, for
  `openenv harbor team check` and tests.
- Your own: `harness: mymod:MyRuntime`, a class taking `(member, **ctx)` with `async run(member,
  prompt) -> RunResult`, `resumable`, and `close()`.

Harbor's installed harnesses as members (`harness: opencode`) are the next runtime to add; until
then a config naming one is refused at validation with that reason.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Callable

from .runtime import inbox_text, Member, RunResult


def _clean(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop bookkeeping keys (`_t`) before a message list goes to a model."""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


class ToolLoopRuntime:
    """A minimal tool-calling agent. Every call goes through the member's capture session."""

    resumable = True

    def __init__(
        self,
        member: Member,
        *,
        base_url: str,
        api_key: str,
        model: str,
        http: Any = None,
        timeout_s: float = 900.0,
        fold: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    ) -> None:
        import httpx

        self.member = member
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.model = model
        self.messages: list[dict[str, Any]] = []
        self.model_calls = 0
        self.used_tokens = (
            0  # prompt + completion of the last call: the member's context so far
        )
        self.warned = False
        self.fold = fold
        self._own_http = http is None
        self.http = http or httpx.AsyncClient(timeout=timeout_s)

    async def run(self, member: Member, prompt: str) -> RunResult:
        team, spec = member.team, member.spec
        if not self.messages:
            system = team.system_for(member)
            if system:
                self.messages.append({"role": "system", "content": system})
        if prompt:
            self.messages.append({"role": "user", "content": prompt, "_t": time.time()})
        budget = team._budget(member, "model_calls")
        result = RunResult()
        nudged = False
        while True:
            tools = team.tools_for(
                member
            )  # per turn: a world may change a member's tools mid-episode
            mail = team.drain(member)
            if mail:  # delivered at the turn boundary, never mid-turn
                self.messages.append(
                    {"role": "user", "content": inbox_text(mail), "_t": time.time()}
                )
            if result.turns >= spec.max_turns:
                result.stop = "max_turns"
                return result
            if budget is not None and self.model_calls >= budget:
                result.stop = "budget"
                return result
            if not team.model_call_allowed(member):
                result.stop = "budget"
                return result
            room = None
            if spec.context:
                room = spec.context - self.used_tokens
                if room < 256:  # context full: hand in, as a token-level agent does
                    result.stop = "context"
                    if spec.on_stall:
                        out = await team.call_tool(member, spec.on_stall, "{}")
                        result.tool_calls += 1
                        result.stop = "done" if out.done else "context"
                    return result
            msg = await self._complete(tools, spec, room)
            self.model_calls += 1
            result.turns += 1
            team._emit(
                member.name, "turn", f"{len(msg.get('tool_calls') or [])} tool call(s)"
            )
            team._fire("on_turn", member, msg)
            self.messages.append({**msg, "_t": time.time()})
            result.text = msg.get("content") or result.text
            calls = msg.get("tool_calls") or []
            if not calls:
                if spec.nudge and not nudged:
                    nudged = True
                    self.messages.append({"role": "user", "content": spec.nudge})
                    continue
                if spec.on_stall:
                    calls = [
                        {
                            "id": f"auto-{uuid.uuid4().hex[:8]}",
                            "type": "function",
                            "function": {"name": spec.on_stall, "arguments": "{}"},
                        }
                    ]
                else:
                    result.stop = "no_tool"
                    return result
            nudged = False
            note = self._context_note(spec)
            for tc in calls:
                fn = tc.get("function") or {}
                out = await team.call_tool(
                    member, fn.get("name", ""), fn.get("arguments") or "{}"
                )
                result.tool_calls += 1
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "content": out.text,
                        "_t": time.time(),
                    }
                )
                if out.done:
                    result.stop = "done"
                    return result
            if note:
                self.messages.append({"role": "user", "content": note})

    def _context_note(self, spec: Any) -> str | None:
        if not (spec.context and spec.context_note) or self.warned:
            return None
        if self.used_tokens <= spec.warn_at * spec.context:
            return None
        self.warned = True
        return spec.context_note.format(left=spec.context - self.used_tokens)

    async def _complete(
        self, tools: list[dict[str, Any]], spec: Any, room: int | None = None
    ) -> dict[str, Any]:
        messages = self.fold(self.messages) if self.fold else self.messages
        body: dict[str, Any] = {
            "model": self.model,
            "messages": _clean(messages),
            **spec.request,
        }
        if tools:
            body["tools"] = tools
        max_tokens = spec.max_tokens
        if room is not None:
            max_tokens = min(max_tokens or room, room)
        if max_tokens:
            body["max_tokens"] = max_tokens
        resp = await self.http.post(self.url, json=body, headers=self.headers)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"model call failed ({resp.status_code}): {resp.text[:300]}"
            )
        data = resp.json()
        usage = data.get("usage") or {}
        self.used_tokens = int(usage.get("prompt_tokens", 0)) + int(
            usage.get("completion_tokens", 0)
        )
        choice = (data.get("choices") or [{}])[0]
        msg = dict(choice.get("message") or {})
        msg["role"] = "assistant"
        msg["content"] = msg.get("content") or ""
        if (
            not msg.get("tool_calls")
            and spec.tool_parser == "qwen"
            and "<tool_call>" in msg["content"]
        ):
            msg["content"], msg["tool_calls"] = parse_qwen_tool_calls(msg["content"])
        if msg.get("tool_calls"):
            msg["tool_calls"] = [
                {
                    "id": tc.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {
                        "name": (tc.get("function") or {}).get("name", ""),
                        "arguments": _args_str(
                            (tc.get("function") or {}).get("arguments")
                        ),
                    },
                }
                for tc in msg["tool_calls"]
            ]
        else:
            msg.pop("tool_calls", None)
        return msg

    async def close(self) -> None:
        if self._own_http:
            await self.http.aclose()


_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_FUNC = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*(?:</function>|$)", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_qwen_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Qwen tool calls left in the text (JSON, or Qwen3.5's XML). An unparseable block becomes a call named
    `__malformed__`, which the world host counts as malformed (the same rule as a token-level agent)."""
    calls = []
    for body in _TOOL_CALL.findall(text):
        name, args = None, None
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and "name" in obj:
                name, args = obj["name"], obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
        except json.JSONDecodeError:
            m = _FUNC.search(body)
            if m:
                name, args = m.group(1), {}
                for k, v in _PARAM.findall(m.group(2)):
                    try:
                        args[k] = json.loads(v)
                    except json.JSONDecodeError:
                        args[k] = v
        if name is None or not isinstance(args, dict):
            name, args = "__malformed__", {"__malformed__": body[:500]}
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:10]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    return _TOOL_CALL.sub("", text).strip(), calls


def _args_str(a: Any) -> str:
    if isinstance(a, str):
        return a
    return json.dumps(a if a is not None else {})


class ScriptedRuntime:
    """Plays scripted tool calls; no model. `script[member_name or role]` is a list of runs, each a list
    of `(tool, args)` pairs (or a string: a final text with no tool call)."""

    resumable = True

    def __init__(
        self,
        member: Member,
        script: dict[str, list[Any]] | None = None,
        default: list[Any] | None = None,
    ) -> None:
        self.member = member
        runs = (script or {}).get(member.name) or (script or {}).get(member.role)
        self.runs = list(runs) if runs is not None else [list(default or [])]
        self.calls: list[tuple[str, Any]] = []

    async def run(self, member: Member, prompt: str) -> RunResult:
        team = member.team
        steps = self.runs.pop(0) if self.runs else []
        result = RunResult()
        for step in steps:
            if not team.model_call_allowed(member):
                result.stop = "budget"
                return result
            result.turns += 1
            if isinstance(step, str):
                result.text = step
                continue
            name, args = step
            self.calls.append((name, args))
            out = await team.call_tool(member, name, args)
            result.tool_calls += 1
            if out.done:
                result.stop = "done"
                return result
        return result

    async def close(self) -> None:
        return None
