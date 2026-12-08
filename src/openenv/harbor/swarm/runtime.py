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

"""The team runtime: what a program drives, and the rules no program can break.

A program is `async def program(team: Team) -> None`. It creates members, prompts them, waits on
them, branches and loops however it likes. Underneath, `Team` holds the mechanism:

- every member gets its own runtime (and, in a rollout, its own capture session) from a factory;
- spawn limits (`max_agents`, `max_depth`, allowed roles) are enforced here, not by prompts;
- budgets: per-member tool calls in the world host, model calls in the capture session;
- the barrier: after the program returns, `finish()` waits for running members (`all`), stops
  them (`program`), or ends at the first member done (`first_done`);
- the deadline is applied by `run_team` around program + barrier; members still running are
  cancelled, and the team is still graded;
- hooks see every turn, tool call, message and finished member.

Nothing here grades. Grading is the verifier's, after `TeamAgent` returns.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Protocol

from . import config as C
from .world import Agent, Spawn, ToolOutcome, WorldHost


@dataclass
class RunResult:
    """One `member.run(prompt)`: the member's last text and why it stopped."""

    text: str = ""
    stop: str = (
        "no_tool"  # done | no_tool | max_turns | budget | cancelled | error | deadline
    )
    turns: int = 0
    tool_calls: int = 0
    error: str | None = None


class MemberRuntime(Protocol):
    """How a member thinks. `tool-loop`, `scripted`, a Harbor harness, or your own class."""

    resumable: bool

    async def run(self, member: "Member", prompt: str) -> RunResult: ...

    async def close(self) -> None: ...


RuntimeFactory = Callable[["Member"], Awaitable[MemberRuntime] | MemberRuntime]


@dataclass
class Member:
    name: str
    role: str
    spec: C.Role
    team: "Team"
    parent: str | None = None
    depth: int = 0
    index: int = 0  # position among members of its role (for inputs: per_member)
    session_id: str | None = None
    runtime: Any = None
    system: str | None = None
    runs: list[RunResult] = field(default_factory=list)
    done: bool = False
    running: bool = False
    started_at: float | None = None
    task: asyncio.Task | None = None
    tools: list[str] | None = (
        None  # overrides the role's tool patterns (a world may set it: hire, retool)
    )
    title: str | None = (
        None  # a job title given at spawn (an organisation's "Data Engineer")
    )
    inbox: list[str] = field(
        default_factory=list
    )  # delivered at the member's next turn boundary
    fired: bool = False
    parked: bool = False  # waiting for a message (WaitForMessages)
    autowake: bool = True  # mail starts it again when it is idle (off for a member the program drives)
    _wake: asyncio.Event | None = field(default=None, repr=False)

    @property
    def tool_patterns(self) -> list[str] | None:
        return self.tools if self.tools is not None else self.spec.tools

    @property
    def model_calls(self) -> int:
        return int(
            getattr(self.runtime, "model_calls", 0) or sum(r.turns for r in self.runs)
        )

    @property
    def transcript(self) -> list[dict[str, Any]]:
        """The member's context as its runtime holds it (tool-loop: every message, verbatim)."""
        return list(getattr(self.runtime, "messages", []) or [])

    @property
    def agent(self) -> Agent:
        return Agent(self.name, self.role, self.parent, self.depth)

    @property
    def train(self) -> bool:
        return self.spec.train

    @property
    def last(self) -> RunResult | None:
        return self.runs[-1] if self.runs else None

    @property
    def text(self) -> str:
        return self.last.text if self.last else ""

    async def run(self, prompt: str | None = None) -> RunResult:
        """Prompt this member and wait until it stops. `None` sends the task instruction."""
        return await self.team._run_member(self, prompt)

    def start(self, prompt: str | None = None) -> asyncio.Task:
        """Run in the background; the barrier waits for it (`barrier: all`)."""
        return self.team._start(self, prompt)

    def stop(self) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()

    @property
    def idle(self) -> bool:
        """Stopped but not finished: a message can start it again."""
        return not self.running and not self.done and not self.fired and bool(self.runs)


@dataclass
class Event:
    t: float
    member: str
    kind: str
    detail: str = ""


class TeamContext:
    """What a world may know about its team (passed as `context=` to world factories)."""

    def __init__(self, team: "Team") -> None:
        self._team = team

    @property
    def config(self) -> C.TeamConfig:
        return self._team.config

    @property
    def environment(self) -> Any:
        return self._team.environment

    @property
    def instruction(self) -> str:
        return self._team.instruction

    @property
    def team_id(self) -> str:
        return self._team.team_id

    @property
    def task(self) -> dict[str, Any]:
        return self._team.task

    def role_of(self, name: str) -> str:
        m = self._team.members.get(name)
        return m.role if m else ""

    def member_names(self) -> list[str]:
        return list(self._team.members)

    def environment_for(self, agent: Any) -> Any:
        """The sandbox a member works in: its own copy with `sandbox: own`, else the team's."""
        name = getattr(agent, "name", agent)
        return self._team.environments.get(name, self._team.environment)

    # A world may also steer the team (an organisation hires, fires and messages members). These are
    # the same operations programs use, so limits (spawn, budgets, deadline) still apply.
    def member(self, name: str) -> Any:
        return self._team.members.get(name)

    def members(self, role: str | None = None) -> list[Any]:
        return [
            m for m in self._team.members.values() if role is None or m.role == role
        ]

    async def spawn(
        self,
        parent: str | None,
        role: str | None,
        prompt: str,
        *,
        name: str | None = None,
        system: str | None = None,
        tools: list[str] | None = None,
        title: str | None = None,
    ) -> Any:
        """Start a member (raises `SpawnRefused` with the reason when the team's spawn limits say no)."""
        p = self._team.members.get(parent) if parent else None
        return await self._team.spawn(
            p, role, prompt, name=name, system=system, tools=tools, title=title
        )

    def fire(self, name: str) -> None:
        self._team.fire(name)

    def set_tools(self, name: str, patterns: list[str] | None) -> None:
        self._team.members[name].tools = patterns

    def deliver(self, name: str, text: str, *, wake: bool = True) -> bool:
        return self._team.deliver(name, text, wake=wake)

    async def wait(self, name: str) -> list[str]:
        return await self._team.wait_messages(self._team.members[name])

    def drain(self, name: str) -> list[str]:
        return self._team.drain(self._team.members[name])

    def elapsed(self) -> float:
        return self._team._clock() - self._team._t0

    def on_park(self, fn: Callable[[Any], Any]) -> None:
        """Call `fn(member)` whenever a member starts waiting for messages."""
        self._team.on_park.append(fn)

    def world_tools(self) -> dict[str, list[str]]:
        """Exposed tool names of every mounted world, by world."""
        return {name: sorted(w.tools) for name, w in self._team.hosts.mounted.items()}

    def message_posted(self, channel: str, message: Any) -> None:
        self._team._emit(
            "team" if message.sender == "team" else message.sender,
            "message",
            f"{channel}#{message.seq}",
        )
        self._team._fire("on_message", channel, message)


class Team:
    """One team episode. Programs use the public methods; the rest is mechanism."""

    def __init__(
        self,
        config: C.TeamConfig,
        instruction: str,
        *,
        runtime_factory: RuntimeFactory,
        team_id: str = "team",
        environment: Any = None,
        task: dict[str, Any] | None = None,
        inputs: list[str] | None = None,
        on_member_created: Callable[[Member], Awaitable[None] | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.instruction = instruction
        self.params = dict(config.params)
        self.team_id = team_id
        self.environment = environment
        self.task = task or {}
        self.inputs = inputs or []
        self.members: dict[str, Member] = {}
        self.environments: dict[
            str, Any
        ] = {}  # member -> its own sandbox (sandbox: own)
        self.on_park: list[
            Callable[[Member], Any]
        ] = []  # worlds watching who waits (an org's quiescence)
        self.events: list[Event] = []
        self.hosts = WorldHost()
        self.context = TeamContext(self)
        self._factory = runtime_factory
        self._on_member_created = on_member_created
        self._clock = clock
        self._t0 = clock()
        self._tasks: set[asyncio.Task] = set()
        self._first_done = asyncio.Event()
        self._spawned = 0
        self._model_calls = 0
        self._closing = False
        self.timed_out = False
        self._hooks = {
            event: [C.resolve(ref, C.BUILTIN_HOOKS) for ref in refs]
            for event, refs in config.hooks.items()
        }
        self._mount_worlds()

    # -- public API for programs -----------------------------------------------------------------
    async def member(
        self,
        name: str | None = None,
        role: str | None = None,
        *,
        parent: str | None = None,
        system: str | None = None,
        tools: list[str] | None = None,
        title: str | None = None,
    ) -> Member:
        """The member called `name`, created on first use. `role` defaults to the first role."""
        if name is not None and name in self.members:
            return self.members[name]
        role = role or next(iter(self.config.roles))
        if role not in self.config.roles:
            raise ValueError(
                f"no role named '{role}' (roles: {', '.join(self.config.roles)})"
            )
        spec = self.config.roles[role]
        index = sum(1 for m in self.members.values() if m.role == role)
        if name is None:
            name = f"{role}{index + 1}"
            while name in self.members:
                index += 1
                name = f"{role}{index + 1}"
        parent_m = self.members.get(parent) if parent else None
        m = Member(
            name=name,
            role=role,
            spec=spec,
            team=self,
            parent=parent,
            depth=(parent_m.depth + 1) if parent_m else 0,
            index=index,
            system=system,
            tools=tools,
            title=title,
        )
        self.members[name] = m
        self._emit(
            name, "created", f"role={role}" + (f" parent={parent}" if parent else "")
        )
        if self._on_member_created is not None:
            out = self._on_member_created(m)
            if inspect.isawaitable(out):
                await out
        rt = self._factory(m)
        m.runtime = await rt if inspect.isawaitable(rt) else rt
        return m

    async def members_of(self, role: str) -> list[Member]:
        return [m for m in self.members.values() if m.role == role]

    async def initial(self) -> list[Member]:
        """Create every member the config starts with (idempotent)."""
        return [
            await self.member(name, role)
            for name, role in self.config.initial_members()
        ]

    async def gather(
        self, *aws: Awaitable[Any] | Iterable[Awaitable[Any]]
    ) -> list[Any]:
        flat: list[Awaitable[Any]] = []
        for a in aws:
            flat += list(a) if not inspect.isawaitable(a) else [a]
        return list(await asyncio.gather(*flat))

    async def run_all(
        self, prompt: str | None = None, members: Iterable[Member] | None = None
    ) -> dict[str, RunResult]:
        ms = list(members) if members is not None else await self.initial()
        results = await self.gather(m.run(prompt) for m in ms)
        return {m.name: r for m, r in zip(ms, results)}

    def post(
        self, text: str, channel: str = "board", to: list[str] | None = None
    ) -> None:
        """Post as the program (visible to everyone on the channel)."""
        self.world(channel).add("team", text, to)

    def world(self, name: str) -> Any:
        return self.hosts.world(name)

    def system_for(self, member: Member) -> str | None:
        """System prompt: a spawn's own, else the task world's `prompts()`, else the role prompt.

        Role prompts may use `{name}`, `{role}`, `{parent}`, `{members}` and `{team_size}`.
        """
        if member.system:
            return member.system
        world = self.hosts.prompts(member.agent).get("system")
        if world:
            return world
        text = self.config.role_prompt(member.role)
        if not text:
            return None
        return fill_prompt(
            text,
            name=member.name,
            role=member.role,
            parent=member.parent or "",
            members=", ".join(self.members),
            team_size=len(self.members),
        )

    def prompt_for(self, member: Member) -> str:
        """The task instruction as this member receives it (`inputs: per_member` appends its input).

        A task world's `prompts(agent)["user"]` replaces it (task-owned briefs, e.g. a spawned copy's).
        """
        world = self.hosts.prompts(member.agent).get("user")
        if world:
            return world
        text = self.instruction
        if member.spec.inputs == "per_member" and self.inputs:
            text = (
                f"{text}\n\nYour input:\n{self.inputs[member.index % len(self.inputs)]}"
            )
        return text

    def gets_instruction(self, member: Member) -> bool:
        to = self.config.instruction_to
        return to == "all" or member.role in to

    async def spawn(
        self,
        parent: Member | None,
        role: str | None,
        prompt: str,
        *,
        name: str | None = None,
        system: str | None = None,
        tools: list[str] | None = None,
        title: str | None = None,
    ) -> Member:
        """Start a member mid-episode, within `spawn:` limits. Raises `SpawnRefused` with the reason."""
        sp = self.config.spawn
        if sp is None:
            raise SpawnRefused("this team cannot spawn (no spawn: section)")
        role = role or (parent.role if parent else sp.roles[0])
        if role not in sp.roles:
            raise SpawnRefused(
                f"role '{role}' cannot be spawned (allowed: {', '.join(sp.roles)})"
            )
        if len(self.members) >= sp.max_agents:
            raise SpawnRefused(f"the team is at its limit of {sp.max_agents} members")
        depth = (parent.depth + 1) if parent else 0
        if depth > sp.max_depth:
            raise SpawnRefused(
                f"spawn depth {depth} is past the limit of {sp.max_depth}"
            )
        if name is not None and name in self.members:
            raise SpawnRefused(f"a member called '{name}' already exists")
        child = await self.member(
            name,
            role,
            parent=parent.name if parent else None,
            system=system,
            tools=tools,
            title=title,
        )
        self._spawned += 1
        child.start(prompt)
        return child

    # -- mechanism -------------------------------------------------------------------------------
    def _mount_worlds(self) -> None:
        for wname, ref in self.config.worlds.items():
            factory = C.resolve(ref.factory, C.BUILTIN_WORLDS)
            kwargs = dict(ref.kwargs)
            try:
                params = inspect.signature(factory).parameters
            except (TypeError, ValueError):
                params = {}
            if "context" in params:
                kwargs["context"] = self.context
            if (
                "channel" in params
                and "channel" not in kwargs
                and wname in self.config.channels
            ):
                kwargs["channel"] = wname
            self.hosts.mount(wname, factory(**kwargs), prefix=ref.prefix)

    def tools_for(self, member: Member) -> list[dict[str, Any]]:
        tools = self.hosts.tools_for(member.tool_patterns)
        if member.spec.sandbox == "none":
            sandbox_tools = {
                f"{w.prefix}{t}"
                for w in self.hosts.mounted.values()
                if isinstance(w.world, _sandbox_cls())
                for t in ("bash", "read_file", "write_file")
            }
            tools = [t for t in tools if t["function"]["name"] not in sandbox_tools]
        return tools

    async def call_tool(self, member: Member, name: str, raw_args: Any) -> ToolOutcome:
        budget = self._budget(member, "tool_calls")
        out = await self.hosts.call(
            member.agent,
            name,
            raw_args,
            patterns=member.tool_patterns,
            tool_budget=budget,
            on_spawn=self._spawn_from_tool(member),
        )
        self._emit(
            member.name,
            "tool",
            name + (" (done)" if out.done else "") + (" (error)" if out.error else ""),
        )
        self._fire("on_tool", member, name, raw_args, out)
        return out

    def _spawn_from_tool(
        self, parent: Member
    ) -> Callable[[Agent, Spawn], Awaitable[str]]:
        async def go(_agent: Agent, req: Spawn) -> str:
            try:
                child = await self.spawn(
                    parent, req.role, req.prompt, name=req.name, system=req.system
                )
            except SpawnRefused as exc:
                raise _tool_error(str(exc)) from None
            return child.name

        return go

    def fire(self, name: str) -> None:
        """Stop a member for good (its turns so far stay in the trace)."""
        m = self.members[name]
        m.fired = True
        m.stop()
        if m._wake is not None:
            m._wake.set()
        self._emit(name, "fired")

    def deliver(self, name: str, text: str, *, wake: bool = True) -> bool:
        """Put a message in a member's inbox; it reads it at its next turn boundary (never mid-turn).
        A parked member wakes; with `wake`, an idle one (stopped, not done) is started again."""
        m = self.members.get(name)
        if m is None or m.fired:
            return False
        m.inbox.append(text)
        if m._wake is not None:
            m._wake.set()
        if wake and m.autowake and m.idle and not self._closing:
            m.start(
                inbox_text(self.drain(m))
            )  # the mail is the prompt: every runtime reads it once
        return True

    def drain(self, member: Member) -> list[str]:
        items, member.inbox = member.inbox, []
        return items

    async def wait_messages(self, member: Member) -> list[str]:
        """Drain the inbox; if it is empty, park until something is delivered (no timeout: the
        deadline bounds the episode)."""
        if not member.inbox:
            member._wake = member._wake or asyncio.Event()
            member._wake.clear()
            member.parked = True
            self._emit(member.name, "park")
            for watcher in list(self.on_park):
                watcher(member)
            try:
                while not member.inbox and not member.fired:
                    await member._wake.wait()
                    member._wake.clear()
            finally:
                member.parked = False
        return self.drain(member)

    def model_call_allowed(self, member: Member) -> bool:
        """Checked by runtimes before each model call (team-wide model-call budget)."""
        team_cap = self.config.budgets.get("team")
        if (
            team_cap
            and team_cap.model_calls
            and self._model_calls >= team_cap.model_calls
        ):
            return False
        self._model_calls += 1
        return True

    def _budget(self, member: Member, key: str) -> int | None:
        for spec in (member.spec.budget, self.config.budgets.get(member.role)):
            if spec is not None and getattr(spec, key) is not None:
                return getattr(spec, key)
        return None

    async def _run_member(self, member: Member, prompt: str | None) -> RunResult:
        if member.done or member.fired:
            return member.last or RunResult(stop="done" if member.done else "cancelled")
        if member.running:
            raise RuntimeError(
                f"{member.name} is already running; await it before prompting again"
            )
        if member.runs and not getattr(member.runtime, "resumable", False):
            raise RuntimeError(
                f"{member.name}'s harness cannot be prompted twice (not resumable)"
            )
        if prompt is None:
            prompt = self.prompt_for(member) if self.gets_instruction(member) else ""
        member.running = True
        member.started_at = member.started_at or self._clock()
        self._emit(member.name, "run", prompt[:80].replace("\n", " "))
        wall = self._budget(member, "wall_s")
        try:
            coro = member.runtime.run(member, prompt)
            result = await (asyncio.wait_for(coro, wall) if wall else coro)
        except asyncio.TimeoutError:
            result = RunResult(
                stop="budget", error=f"wall-clock budget of {wall}s used up"
            )
        except asyncio.CancelledError:
            result = RunResult(stop="cancelled")
            member.runs.append(result)
            member.running = False
            self._emit(member.name, "stopped", "cancelled")
            raise
        except Exception as exc:  # noqa: BLE001  one member's failure must not take the team down
            result = RunResult(stop="error", error=f"{type(exc).__name__}: {exc}")
        member.running = False
        member.runs.append(result)
        if result.stop == "done":
            member.done = True
            self._first_done.set()
        self._emit(
            member.name,
            "stopped",
            result.stop + (f": {result.error}" if result.error else ""),
        )
        self._fire("on_member_done", member, result)
        if (
            member.inbox and member.autowake and member.idle and not self._closing
        ):  # mail waiting: run again
            self._start(member, inbox_text(self.drain(member)))
        return result

    def _start(self, member: Member, prompt: str | None) -> asyncio.Task:
        task = asyncio.ensure_future(self._run_member(member, prompt))
        member.task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def finish(self) -> None:
        """Apply the barrier once the program has returned."""
        barrier = self.config.barrier
        if barrier == "all":
            while self._tasks:
                await asyncio.gather(*list(self._tasks), return_exceptions=True)
        elif barrier == "first_done":
            # until a member finishes (`stop == "done"`), or every member has stopped
            waiter = asyncio.ensure_future(self._first_done.wait())
            while not self._first_done.is_set():
                pending = [t for t in self._tasks if not t.done()]
                if not pending:
                    break
                await asyncio.wait(
                    [waiter, *pending], return_when=asyncio.FIRST_COMPLETED
                )
            waiter.cancel()
            await self.cancel_all()
        elif barrier == "program":
            await self.cancel_all()
        else:
            fn = C.resolve(barrier, {})
            out = fn(self)
            if inspect.isawaitable(out):
                await out
            await self.cancel_all()

    async def cancel_all(self) -> None:
        self._closing = True
        tasks = [t for t in self._tasks if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def close(self) -> None:
        for m in self.members.values():
            closer = getattr(m.runtime, "close", None)
            if closer is not None:
                try:
                    out = closer()
                    if inspect.isawaitable(out):
                        await out
                except Exception:  # noqa: BLE001
                    pass

    def _emit(self, member: str, kind: str, detail: str = "") -> None:
        self.events.append(
            Event(round(self._clock() - self._t0, 3), member, kind, detail)
        )

    def _fire(self, event: str, *args: Any) -> None:
        for hook in self._hooks.get(event, []):
            out = hook(self, *args)
            if inspect.isawaitable(out):
                task = asyncio.ensure_future(out)
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    def timeline(self) -> str:
        return "\n".join(
            f"{e.t:8.2f}s  {e.member:<14} {e.kind:<8} {e.detail}" for e in self.events
        )


def inbox_text(items: list[str]) -> str:
    head = "New message:" if len(items) == 1 else f"{len(items)} new messages:"
    return head + "\n\n" + "\n\n".join(items)


class SpawnRefused(Exception):
    pass


def fill_prompt(text: str, **fields: Any) -> str:
    """Fill `{name}`-style placeholders for the given fields only. Every other brace is left as
    written, so prompts may hold JSON or code (`str.format` would raise on them)."""
    if not fields:
        return text
    pattern = re.compile(r"\{(" + "|".join(re.escape(k) for k in fields) + r")\}")
    return pattern.sub(lambda m: str(fields[m.group(1)]), text)


def _tool_error(msg: str) -> Exception:
    from .world import ToolError

    return ToolError(msg)


def _sandbox_cls() -> type:
    from .worlds import SandboxWorld

    return SandboxWorld


async def run_team(
    team: Team, program: Callable[[Team], Awaitable[None]] | str | None = None
) -> Team:
    """Program, then barrier, under the deadline. Never raises for a member's failure."""
    from . import programs  # noqa: F401  registers preset programs

    prog = (
        program
        if callable(program)
        else C.resolve(program or team.config.program, C.PROGRAMS)
    )

    async def body() -> None:
        await prog(team)
        await team.finish()

    try:
        await asyncio.wait_for(body(), team.config.deadline_s)
    except asyncio.TimeoutError:
        team.timed_out = True
        team._emit("team", "deadline", f"{team.config.deadline_s}s")
        team._fire("on_deadline")
        await team.cancel_all()
    return team


# -- built-in hooks ----------------------------------------------------------------------------------


def wake_recipient(team: Team, channel: str, message: Any) -> Awaitable[None] | None:
    """Legion-style wake: a member that has stopped (not `done`) runs again when a message reaches it."""
    board = team.world(channel)
    sleepers = [
        m
        for m in team.members.values()
        if m.name != message.sender
        and not m.running
        and not m.done
        and m.runs
        and getattr(m.runtime, "resumable", False)
        and board.reaches(message.sender, m.name)
        and (message.to is None or m.name in message.to)
    ]
    for m in sleepers:
        m.start(
            f"New message on the board from {message.sender}. Read the board and continue."
        )
    return None


C.BUILTIN_HOOKS["wake_recipient"] = wake_recipient
