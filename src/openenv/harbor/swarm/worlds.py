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

"""Built-in worlds: `board` (messages), `spawn` (start members), `sandbox` (shell in the team sandbox).

Each is constructed per team with a `context` (the `TeamContext` of `team.py`), which is how a world
learns the roster, the channel rules and the sandbox without importing the runtime.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from . import config as C
from .world import Agent, Done, Spawn, tool, ToolError, World


@dataclass
class Message:
    seq: int
    sender: str
    text: str
    to: list[str] | None = None
    t: float = field(default_factory=time.time)


class BoardWorld(World):
    """A message board. Who can reach whom comes from `channels.<name>.visibility`:

    - `all`: everyone reads everything;
    - `role`: messages reach the sender's own role only;
    - a map `{role: [roles it can reach]}` (a star, a ring, a pipeline);
    - `router: module:Router`: an object with `can_send(sender, recipient, roster) -> bool`.

    `to` narrows a post to named members (still within what the channel allows).
    """

    name = "board"
    description = "A message board shared by the team."

    def __init__(
        self, context: Any = None, channel: str = "board", max_len: int = 4000
    ) -> None:
        self.context = context
        self.channel = channel
        self.max_len = max_len
        self.messages: list[Message] = []
        self.read_upto: dict[str, int] = {}
        spec = context.config.channels.get(channel) if context is not None else None
        self.visibility = spec.visibility if spec else "all"
        router = C.resolve(spec.router, {}) if spec and spec.router else None
        self.router = router() if isinstance(router, type) else router

    def _role(self, name: str) -> str:
        return self.context.role_of(name) if self.context is not None else ""

    def reaches(self, sender: str, recipient: str) -> bool:
        if sender == recipient:
            return True
        if self.router is not None:
            return bool(self.router.can_send(sender, recipient, self.context))
        if sender == "team":  # messages from the program reach everyone
            return True
        if self.visibility == "all":
            return True
        if self.visibility == "role":
            return self._role(sender) == self._role(recipient)
        return self._role(recipient) in self.visibility.get(self._role(sender), [])

    def visible(self, agent: str) -> list[Message]:
        return [
            m
            for m in self.messages
            if self.reaches(m.sender, agent)
            and (m.to is None or agent in m.to or m.sender == agent)
        ]

    def add(self, sender: str, text: str, to: list[str] | None = None) -> Message:
        msg = Message(len(self.messages) + 1, sender, text[: self.max_len], to)
        self.messages.append(msg)
        if self.context is not None:
            self.context.message_posted(self.channel, msg)
        return msg

    @tool
    def post(self, agent: Agent, message: str, to: list[str] | None = None) -> str:
        """Post a message to your team's board.

        Args:
            message: the message
            to: optional member names to address (default: everyone you can reach)
        """
        if not message.strip():
            raise ToolError("empty message")
        if to:
            unknown = [
                n
                for n in to
                if self.context is not None and n not in self.context.member_names()
            ]
            if unknown:
                raise ToolError(f"no member named {', '.join(unknown)}")
        msg = self.add(agent.name, message, list(to) if to else None)
        return f"Posted (#{msg.seq})."

    @tool(read_only=True)
    def read_board(self, agent: Agent, all: bool = False) -> str:  # noqa: A002  (the tool's argument)
        """Read new messages on the board (all=true re-reads everything you can see).

        Args:
            all: re-read every message, not only the unread ones
        """
        seen = self.read_upto.get(agent.name, 0)
        msgs = [m for m in self.visible(agent.name) if all or m.seq > seen]
        self.read_upto[agent.name] = max([seen, *[m.seq for m in msgs]])
        if not msgs:
            return "No new messages."
        return "\n".join(f"[{m.seq}] {m.sender}: {m.text}" for m in msgs)

    def unread(self, agent: str) -> int:
        seen = self.read_upto.get(agent, 0)
        return sum(1 for m in self.visible(agent) if m.seq > seen and m.sender != agent)

    def snapshot(self) -> dict[str, Any]:
        return {"messages": [m.__dict__ for m in self.messages]}


class SpawnWorld(World):
    """`spawn(role, brief)`: start a teammate. Limits come from `spawn:` in the team config."""

    name = "spawn"
    description = "Start teammates."

    def __init__(self, context: Any = None) -> None:
        self.context = context

    @tool
    def spawn(self, agent: Agent, brief: str, role: str = "") -> Spawn:
        """Start a teammate with a fresh context to work on part of the task.

        Args:
            brief: what the new teammate should do (it also sees the task)
            role: which kind of teammate (default: your own role if allowed)
        """
        return Spawn(role=role or None, prompt=brief, text="Started {name}.")


class FinishWorld(World):
    """`finish(summary)`: end your turn explicitly (members also end by not calling a tool)."""

    name = "finish"

    def __init__(self, context: Any = None) -> None:
        self.context = context

    @tool
    def finish(self, summary: str = "") -> Done:
        """Say you are done. Your teammates may still be working; the team is graded after everyone finishes.

        Args:
            summary: optional note on what you did
        """
        return Done("Finished.")


class SandboxWorld(World):
    """Shell and files in the task sandbox: the team's shared one (`sandbox: main`), or the member's own
    copy (`sandbox: own`).

    Commands run through Harbor's environment, so this is the same sandbox the verifier grades.
    """

    name = "sandbox"
    description = "Run commands and edit files in the task sandbox."
    concurrent = True

    def __init__(
        self, context: Any = None, timeout_s: int = 120, max_output: int = 12000
    ) -> None:
        self.context = context
        self.timeout_s = timeout_s
        self.max_output = max_output
        self.log: list[
            dict[str, Any]
        ] = []  # who ran what: a verifier can attribute work from it

    def snapshot(self) -> dict[str, Any]:
        return {"log": self.log}

    async def call(self, tool_name: str, args: dict[str, Any], agent: Agent) -> Any:
        env = self.context.environment_for(agent) if self.context is not None else None
        if env is None:
            raise ToolError("no sandbox is attached to this team")
        self.log.append(
            {
                "agent": agent.name,
                "tool": tool_name,
                "target": args.get("path") or str(args.get("command", ""))[:200],
                "t": time.time(),
            }
        )
        if tool_name == "bash":
            res = await env.exec(
                args["command"], timeout_sec=int(args.get("timeout", self.timeout_s))
            )
            out = (res.stdout or "") + (
                ("\n[stderr]\n" + res.stderr) if res.stderr else ""
            )
            out = out[-self.max_output :]
            return f"exit {res.return_code}\n{out}"
        if tool_name == "read_file":
            res = await env.exec(
                f"cat -- {_q(args['path'])}", timeout_sec=self.timeout_s
            )
            if res.return_code:
                raise ToolError((res.stderr or "cannot read file").strip())
            return (res.stdout or "")[: self.max_output]
        if tool_name == "write_file":
            import base64

            data = base64.b64encode(args["content"].encode()).decode()
            path = _q(args["path"])
            res = await env.exec(
                f'mkdir -p "$(dirname {path})" && printf %s {_q(data)} | base64 -d > {path}',
                timeout_sec=self.timeout_s,
            )
            if res.return_code:
                raise ToolError((res.stderr or "cannot write file").strip())
            return f"Wrote {len(args['content'])} characters to {args['path']}."
        raise ToolError(f"unknown tool {tool_name}")

    @tool
    def bash(self, command: str, timeout: int = 120) -> str:
        """Run a shell command in the task sandbox and return its exit code and output.

        Args:
            command: the command (bash)
            timeout: seconds before it is stopped
        """
        raise NotImplementedError  # served by call()

    @tool
    def read_file(self, path: str) -> str:
        """Read a file from the task sandbox.

        Args:
            path: absolute path, or relative to the working directory
        """
        raise NotImplementedError

    @tool
    def write_file(self, path: str, content: str) -> str:
        """Write a file in the task sandbox (parent directories are created).

        Args:
            path: absolute path, or relative to the working directory
            content: the full file content
        """
        raise NotImplementedError


def _q(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


C.BUILTIN_WORLDS.update(
    {
        "board": BoardWorld,
        "spawn": SpawnWorld,
        "sandbox": SandboxWorld,
        "finish": FinishWorld,
    }
)
