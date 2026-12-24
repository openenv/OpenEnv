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

"""Worlds: shared state behind tools, one instance per team episode.

The shape is Legion's World API: a class with `@tool` methods (or `manifest()` + `call()`), where a
parameter named `agent` receives the calling member and is never shown to the model. A
`legion.world.World` subclass works unchanged, so one world serves Legion eval swarms and training.

What this adds for training:

- `Spawn(...)` / `Done(...)` results: a tool can start a member or end the caller's turn, so task
  rules (Wide SEC's shared call pool, its submit) stay in the task while the team runner acts.
- `snapshot()`: the state the verifier grades, written into the sandbox when the agent phase ends.
- `prompts(agent)`: per-member system/user prompts owned by the task (optional).
- `on_malformed(agent, tool, raw)`: count calls that never reached a tool.

`WorldHost` mounts a team's worlds, filters tools per role, enforces tool budgets, and turns
`Spawn`/`Done` into team actions.
"""

from __future__ import annotations

import asyncio
import fnmatch
import inspect
import json
import re
import typing
from dataclasses import dataclass, field
from typing import Any, Callable

TOOL_NAME = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$")


@dataclass(frozen=True)
class Agent:
    """The calling member, as a world sees it (`.name` matches Legion's `Agent`)."""

    name: str
    role: str = ""
    parent: str | None = None
    depth: int = 0


@dataclass
class Spawn:
    """Returned by a tool: start a member. `text` is what the caller reads (`{name}` is filled in)."""

    role: str | None = None
    prompt: str = ""
    name: str | None = None
    text: str = "Started {name}."
    system: str | None = None


@dataclass
class Done:
    """Returned by a tool: the caller's turn ends after this call; `text` is its tool result."""

    text: str = "Done."


class ToolError(Exception):
    """Raise from a tool: the model reads the message as the tool result."""


def tool(
    fn: Callable | None = None, *, name: str | None = None, read_only: bool = False
):
    """Mark a world method as a tool. Schema from type hints, description from the docstring."""

    def mark(f: Callable) -> Callable:
        f.__world_tool__ = {"name": name or f.__name__, "read_only": read_only}
        return f

    return mark(fn) if fn is not None else mark


_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _schema_for(annotation: Any) -> dict[str, Any]:
    origin = typing.get_origin(annotation)
    if origin in (list, tuple, set):
        args = typing.get_args(annotation)
        return {"type": "array", "items": _schema_for(args[0]) if args else {}}
    if origin is dict:
        return {"type": "object"}
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        options = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _schema_for(options[0]) if len(options) == 1 else {}
    if origin is typing.Literal:
        values = list(typing.get_args(annotation))
        return {"type": _JSON.get(type(values[0]), "string"), "enum": values}
    return {"type": _JSON[annotation]} if annotation in _JSON else {}


def _doc_args(doc: str) -> tuple[str, dict[str, str]]:
    """Google-style docstring -> (summary, {arg: description})."""
    summary, args, in_args = [], {}, False
    current = None
    for line in (doc or "").splitlines():
        stripped = line.strip()
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            continue
        if in_args:
            m = re.match(r"^(\w+)\s*(\([^)]*\))?:\s*(.*)$", stripped)
            if m:
                current = m.group(1)
                args[current] = m.group(3)
            elif stripped and current:
                args[current] += " " + stripped
            elif not stripped:
                current = None
        elif stripped or summary:
            summary.append(stripped)
    return " ".join(s for s in summary if s).strip(), args


def tool_spec(fn: Callable, name: str) -> dict[str, Any]:
    """An OpenAI function spec for a world tool method."""
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn)
    summary, arg_docs = _doc_args(inspect.getdoc(fn) or "")
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("self", "agent") or hints.get(pname) is Agent:
            continue
        schema = _schema_for(hints.get(pname, str))
        if pname in arg_docs:
            schema["description"] = arg_docs[pname]
        props[pname] = schema
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {
        "name": name,
        "description": summary or name,
        "parameters": {"type": "object", "properties": props, "required": required},
    }


class World:
    """Base class for worlds. Override `manifest()`/`call()` to serve tools that are not methods.

    `concurrent = False` (Legion's default) runs this team's synchronous tools one at a time, so a
    world needs no locks of its own.
    """

    name = "world"
    version = "0.1.0"
    description = ""
    concurrent = False

    def manifest(self) -> dict[str, Any]:
        tools = []
        for attr in dir(type(self)):
            fn = getattr(type(self), attr, None)
            meta = getattr(fn, "__world_tool__", None)
            if meta:
                tools.append(tool_spec(fn, meta["name"]))
        return {
            "world_api": "v1",
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "tools": tools,
        }

    def call(self, tool_name: str, args: dict[str, Any], agent: Agent) -> Any:
        for attr in dir(type(self)):
            fn = getattr(type(self), attr, None)
            meta = getattr(fn, "__world_tool__", None)
            if meta and meta["name"] == tool_name:
                bound = getattr(self, attr)
                if "agent" in inspect.signature(fn).parameters:
                    return bound(agent=agent, **args)
                return bound(**args)
        raise ToolError(f"unknown tool {tool_name}")


@dataclass
class _Mounted:
    name: str
    world: Any
    prefix: str
    tools: dict[str, dict[str, Any]]  # exposed name -> spec (with exposed name)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class ToolOutcome:
    text: str
    done: bool = False
    spawned: list[str] = field(default_factory=list)
    error: bool = False
    malformed: bool = False


class WorldHost:
    """A team's mounted worlds. One per team episode; every member's tool call goes through here."""

    def __init__(self) -> None:
        self.mounted: dict[str, _Mounted] = {}
        self.by_tool: dict[str, _Mounted] = {}
        self.tool_calls: dict[str, int] = {}
        self.log: list[dict[str, Any]] = []

    def mount(self, name: str, world: Any, prefix: str = "") -> None:
        manifest = world.manifest()
        tools: dict[str, dict[str, Any]] = {}
        for spec in manifest.get("tools", []):
            exposed = f"{prefix}{spec['name']}"
            if not TOOL_NAME.match(exposed):
                raise ValueError(
                    f"world {name}: tool name '{exposed}' is not a valid function name"
                )
            if exposed in self.by_tool:
                raise ValueError(
                    f"world {name}: tool '{exposed}' is also served by world {self.by_tool[exposed].name}; "
                    f"give one of them a prefix (worlds.{name}.prefix)"
                )
            tools[exposed] = {**spec, "name": exposed}
        mounted = _Mounted(name, world, prefix, tools)
        self.mounted[name] = mounted
        for exposed in tools:
            self.by_tool[exposed] = mounted

    def world(self, name: str) -> Any:
        return self.mounted[name].world

    def tools_for(self, patterns: list[str] | None) -> list[dict[str, Any]]:
        """OpenAI tool specs a member may see. Patterns match `tool` or `world.tool` (globs)."""
        out = []
        for mounted in self.mounted.values():
            for exposed, spec in mounted.tools.items():
                if allowed(patterns, mounted.name, exposed):
                    out.append({"type": "function", "function": spec})
        return out

    async def call(
        self,
        agent: Agent,
        tool_name: str,
        raw_args: Any,
        *,
        patterns: list[str] | None,
        tool_budget: int | None,
        on_spawn: Callable[[Agent, Spawn], Any],
    ) -> ToolOutcome:
        mounted = self.by_tool.get(tool_name)
        args, malformed = _parse_args(raw_args)
        if mounted is None or not allowed(
            patterns, mounted.name if mounted else "", tool_name
        ):
            done = await self._malformed(agent, tool_name, raw_args)
            return done or ToolOutcome(
                f"Error: unknown tool '{tool_name}'.", error=True, malformed=True
            )
        if malformed:
            done = await self._malformed(agent, tool_name, raw_args, mounted)
            return done or ToolOutcome(
                "Error: tool arguments are not a JSON object.",
                error=True,
                malformed=True,
            )
        if (
            tool_budget is not None
            and self.tool_calls.get(agent.name, 0) >= tool_budget
        ):
            return ToolOutcome(
                f"Not run: your budget of {tool_budget} tool calls is used up.",
                error=True,
            )
        self.tool_calls[agent.name] = self.tool_calls.get(agent.name, 0) + 1
        inner = tool_name[len(mounted.prefix) :]
        try:
            result = await self._invoke(mounted, inner, args, agent)
        except ToolError as exc:
            result = f"Error: {exc}"
        except (
            TypeError
        ) as exc:  # wrong or missing arguments: the model's mistake, not ours
            done = await self._malformed(agent, tool_name, raw_args, mounted)
            self.log.append({"agent": agent.name, "tool": tool_name, "error": str(exc)})
            return done or ToolOutcome(f"Error: {exc}", error=True, malformed=True)
        self.log.append({"agent": agent.name, "tool": tool_name})
        if isinstance(result, Done):
            return ToolOutcome(result.text, done=True)
        if (
            isinstance(result, dict) and "__spawn__" in result
        ):  # World API v1 servers can't return objects
            result = Spawn(
                **{
                    "text": str(result.get("text", "Started {name}.")),
                    **result["__spawn__"],
                }
            )
        if isinstance(result, Spawn):
            try:
                name = await on_spawn(agent, result)
            except (
                ToolError
            ) as exc:  # refused by the team's spawn limits: the caller reads why
                return ToolOutcome(f"Error: {exc}", error=True)
            return ToolOutcome(result.text.format(name=name), spawned=[name])
        if isinstance(result, dict) and result.get("__done__"):
            return ToolOutcome(str(result.get("text", "Done.")), done=True)
        return ToolOutcome(result if isinstance(result, str) else json.dumps(result))

    async def _invoke(
        self, mounted: _Mounted, inner: str, args: dict[str, Any], agent: Agent
    ) -> Any:
        world = mounted.world
        fn = getattr(world, "call")
        if inspect.iscoroutinefunction(fn):
            return await fn(inner, args, agent)
        if _is_async_tool(
            world, inner
        ):  # `async def` tools run on the loop, unlocked: they may wait
            out = fn(inner, args, agent)
            return await out if inspect.isawaitable(out) else out
        if getattr(world, "concurrent", False):
            return await asyncio.to_thread(fn, inner, args, agent)
        async with mounted.lock:
            return await asyncio.to_thread(fn, inner, args, agent)

    async def _malformed(
        self, agent: Agent, tool_name: str, raw: Any, mounted: _Mounted | None = None
    ) -> ToolOutcome | None:
        """Tell the world a call never reached a tool. A world may return `Done` to end the caller's turn."""
        targets = [mounted] if mounted else list(self.mounted.values())
        for m in targets:
            hook = getattr(m.world, "on_malformed", None)
            if hook is not None:
                out = hook(agent, tool_name, raw)
                if inspect.isawaitable(out):
                    out = await out
                if isinstance(out, Done):
                    return ToolOutcome(out.text, done=True, error=True, malformed=True)
                break
        return None

    def snapshots(self) -> dict[str, Any]:
        out = {}
        for name, mounted in self.mounted.items():
            fn = getattr(mounted.world, "snapshot", None)
            if fn is not None:
                out[name] = fn()
        return out

    def prompts(self, agent: Agent) -> dict[str, str]:
        """Merged per-member prompts from every world that defines `prompts(agent)`."""
        out: dict[str, str] = {}
        for mounted in self.mounted.values():
            fn = getattr(mounted.world, "prompts", None)
            if fn is not None:
                out.update({k: v for k, v in (fn(agent) or {}).items() if v})
        return out

    def notify(self, event: str, *args: Any) -> None:
        for mounted in self.mounted.values():
            fn = getattr(mounted.world, event, None)
            if fn is not None:
                fn(*args)


def _is_async_tool(world: Any, tool_name: str) -> bool:
    for attr in dir(type(world)):
        fn = getattr(type(world), attr, None)
        meta = getattr(fn, "__world_tool__", None)
        if meta and meta["name"] == tool_name:
            return inspect.iscoroutinefunction(fn)
    return False


def allowed(patterns: list[str] | None, world: str, tool_name: str) -> bool:
    if patterns is None:
        return True
    return any(
        fnmatch.fnmatchcase(tool_name, p)
        or fnmatch.fnmatchcase(f"{world}.{tool_name}", p)
        for p in patterns
    )


def _parse_args(raw: Any) -> tuple[dict[str, Any], bool]:
    if isinstance(raw, dict):
        return raw, "__malformed__" in raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}, True
    return (value, False) if isinstance(value, dict) else ({}, True)
