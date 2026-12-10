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

"""An agent organisation as a team world: Avalon-M1's harness on the swarm primitives.

Avalon-M1 (General Reasoning, 2026, section 2.1 and appendix B) trains one set of weights as an
organisation: a CEO designs it in plan mode, hires specialists (a role, a description, a tool set) up
to a size budget, and fires or retools them; agents coordinate through channels with per-agent
subscription levels, direct messages, a shared archive and each other's traces; everything is
delivered at the recipient's next turn boundary; agents park on `WaitForMessages`, and when the last
live specialist parks the CEO is woken with a quiescence marker. The episode ends when the CEO stops
with a final message (or the deadline), after the CEO fires the remaining specialists with exit
reviews. The organisation shares one collective reward.

Here the CEO and the specialists are ordinary members (`ceo`, `specialist` roles); the organisation is
this world, which steers the team through `TeamContext` (spawn, fire, deliver, wait, set_tools,
transcripts), so the runtime's limits (spawn caps, budgets, deadline) still hold. Tool names follow
Avalon-M1's table 1. `presets.organisation()` builds the whole team.

    from openenv.harbor.swarm import presets
    cfg = presets.organisation(max_specialists=8)          # CEO + up to 8 live specialists
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from .runtime import fill_prompt
from .world import Agent, tool, ToolError, World

LEVELS = ("full", "light", "muted")
CEO_ONLY = {
    "EnterOrgPlanMode",
    "WritePlan",
    "ExitOrgPlanMode",
    "HireOrgAgent",
    "FireOrgAgent",
    "UpdateOrgAgentTools",
    "CreateChannels",
}
SPECIALIST_ONLY = {"ReportToCEO"}
ORG_TOOLS = (
    CEO_ONLY
    | SPECIALIST_ONLY
    | {
        "PostToChannel",
        "ListChannels",
        "ViewChannelMessages",
        "SearchChannelMessages",
        "SetChannelSubscription",
        "ReactToMessage",
        "SendMessage",
        "WaitForMessages",
        "ListArchive",
        "ViewArchiveFile",
        "WriteToArchive",
        "EditArchiveFile",
        "MoveArchiveFile",
        "TodoWrite",
    }
)
SPECIALIST_ORG_TOOLS = sorted(ORG_TOOLS - CEO_ONLY)
COLOURS = (
    "Sage",
    "Teal",
    "Red",
    "Slate",
    "Violet",
    "Amber",
    "Ochre",
    "Ivory",
    "Coral",
    "Indigo",
    "Umber",
    "Jade",
)
THINKERS = (
    "Schopenhauer",
    "Derrida",
    "Socrates",
    "Heidegger",
    "Epictetus",
    "Kant",
    "Hume",
    "Arendt",
    "Spinoza",
    "Hypatia",
    "Laozi",
    "Wollstonecraft",
)
MENTION = re.compile(r"@([A-Za-z][\w-]*)")
TRACE_CAP = 20000  # characters per trace read; the reader pages on with `after`

CEO_PROMPT = """You are the CEO of an agent organisation working on one task. You start in plan mode: design the \
organisation (which specialists, what each does, which tools each needs), write the plan with WritePlan, then \
ExitOrgPlanMode. Hire specialists with HireOrgAgent (a role title, a description of their job, and the environment \
tools they get); at most {max_specialists} can be on the payroll at once, and you can fire (FireOrgAgent) or \
retool (UpdateOrgAgentTools) anyone. Create topic channels with CreateChannels; everyone shares #general, the \
archive (plans, notes, results) and the workspace. Messages reach an agent at its next turn. Use WaitForMessages \
when your next decision depends on others' progress; you are woken when every specialist is waiting. You may also \
work on the task yourself. When the task is complete, reply with a final message and no tool call: that ends the \
episode for everyone."""

SPECIALIST_PROMPT = """You are {name}, hired as {title} in an organisation led by {ceo}. Your job: {description}

The organisation shares a workspace, channels (#general and topic channels; ListChannels), direct messages \
(SendMessage), an archive for longer documents, and every teammate's trace (ViewChannelMessages on #<name>, or \
#self for your own). Messages reach you at your next turn. Report progress, results and blockers to the CEO with \
ReportToCEO. When you are blocked or your work is done, report and then WaitForMessages for new work."""

EXIT_PROMPT = """The task has ended and the roster is frozen. Fire each remaining specialist ({names}) with \
FireOrgAgent, giving an exit review: what they delivered, shortfalls, a category and a score from 0 to 10. Then \
reply with a final message."""


@dataclass
class Post:
    seq: int
    author: str
    text: str
    t: float
    attachments: list[str] = field(default_factory=list)
    reactions: dict[str, set[str]] = field(default_factory=dict)

    def render(self) -> str:
        react = " ".join(f"{e}{len(who)}" for e, who in self.reactions.items() if who)
        att = f" [attached: {', '.join(self.attachments)}]" if self.attachments else ""
        return f"#{self.seq} {self.author}: {self.text}{att}" + (
            f"  ({react})" if react else ""
        )


@dataclass
class Channel:
    name: str
    description: str = ""
    default: str = "full"
    posts: list[Post] = field(default_factory=list)
    levels: dict[str, str] = field(default_factory=dict)


class OrgWorld(World):
    """Avalon-M1's organisation tools. One instance per team episode."""

    name = "org"
    description = "Agent organisation: plan, hire and fire, channels, direct messages, archive, traces."
    concurrent = True  # every tool is async and runs on the event loop: one at a time, no locks needed

    def __init__(
        self,
        context: Any = None,
        max_specialists: int = 8,
        plan_mode: bool = True,
        ceo_role: str = "ceo",
        specialist_role: str = "specialist",
        light_chars: int = 160,
        specialist_prompt: str = SPECIALIST_PROMPT,
    ) -> None:
        self.ctx = context
        self.max_specialists = max_specialists
        self.in_plan = plan_mode
        self.ceo_role, self.specialist_role = ceo_role, specialist_role
        self.light_chars = light_chars
        self.specialist_prompt = specialist_prompt
        self.channels: dict[str, Channel] = {
            "general": Channel("general", "Everyone; anything.")
        }
        self.cursors: dict[tuple[str, str], int] = {}
        self.archive: dict[str, str] = {}
        self.todos: dict[str, list[str]] = {}
        self.hires: dict[str, dict[str, Any]] = {}
        self.reports: list[dict[str, Any]] = []
        self.dms = 0
        self.peak_live = 0
        self.frozen = False  # after the task ends: no more hires
        self.seen: dict[
            str, int
        ] = {}  # model calls of each specialist when the CEO last heard about it
        if context is not None:
            context.on_park(self._on_park)

    # -- who is who --------------------------------------------------------------------------------
    def _ceo(self) -> Any:
        found = self.ctx.members(self.ceo_role) if self.ctx else []
        if found:
            found[
                0
            ].autowake = (
                False  # the program drives the CEO; its final message ends the episode
            )
        return found[0] if found else None

    def live(self) -> list[Any]:
        return [
            m
            for m in (self.ctx.members(self.specialist_role) if self.ctx else [])
            if not m.fired and not m.done
        ]

    def _everyone(self) -> list[Any]:
        return [m for m in (self.ctx.members() if self.ctx else []) if not m.fired]

    def _gate(self, agent: Agent, tool_name: str) -> None:
        if tool_name in CEO_ONLY and agent.role != self.ceo_role:
            raise ToolError(f"{tool_name} is for the CEO")
        if tool_name in SPECIALIST_ONLY and agent.role == self.ceo_role:
            raise ToolError(f"{tool_name} is for specialists")

    def _send(self, name: str, text: str) -> None:
        self._ceo()  # marks the CEO as never restarted by mail; a parked CEO still wakes
        self.ctx.deliver(name, text)

    def _channel(self, name: str) -> Channel:
        key = name.lstrip("#")
        if key not in self.channels:
            raise ToolError(
                f"no channel #{key} (channels: {', '.join('#' + c for c in self.channels)})"
            )
        return self.channels[key]

    # -- plan mode -------------------------------------------------------------------------------
    @tool
    async def EnterOrgPlanMode(self, agent: Agent) -> str:
        """Enter plan mode to (re)design the organisation; hiring waits until you exit it."""
        self._gate(agent, "EnterOrgPlanMode")
        self.in_plan = True
        return "Plan mode. Write the plan with WritePlan, then ExitOrgPlanMode."

    @tool
    async def WritePlan(self, content: str, agent: Agent) -> str:
        """Write the organisation plan (saved to the archive as plan.md).

        Args:
            content: the plan: roles to hire, what each does, the tools each needs, how work flows.
        """
        self._gate(agent, "WritePlan")
        self.archive["plan.md"] = content
        return f"Plan saved to the archive as plan.md ({len(content)} characters)."

    @tool
    async def ExitOrgPlanMode(self, agent: Agent) -> str:
        """Leave plan mode and start running the organisation (hiring opens)."""
        self._gate(agent, "ExitOrgPlanMode")
        if "plan.md" not in self.archive:
            raise ToolError("write the plan with WritePlan before leaving plan mode")
        self.in_plan = False
        return f"Plan mode closed. You can hire up to {self.max_specialists} specialists at a time."

    # -- staffing ----------------------------------------------------------------------------------
    @tool
    async def HireOrgAgent(
        self, role: str, description: str, agent: Agent, tools: list[str] | None = None
    ) -> str:
        """Hire a specialist. They start at once with their job description and the task.

        Args:
            role: a job title, e.g. "Data Engineer".
            description: what they are responsible for and how they should work with others.
            tools: environment tools they get (e.g. ["bash", "read_file", "write_file"]); omit for all.
        """
        self._gate(agent, "HireOrgAgent")
        if self.in_plan:
            raise ToolError(
                "you are in plan mode: WritePlan, then ExitOrgPlanMode, then hire"
            )
        if self.frozen:
            raise ToolError("the task has ended and the roster is frozen")
        if len(self.live()) >= self.max_specialists:
            raise ToolError(
                f"the organisation is at its budget of {self.max_specialists} specialists at a time; "
                "fire someone first"
            )
        name = self._new_name()
        env = self._env_tools()
        granted = env if tools is None else [t for t in tools if t in env]
        unknown = [] if tools is None else [t for t in tools if t not in env]
        ceo = self._ceo()
        system = fill_prompt(
            self.specialist_prompt,
            name=name,
            title=role,
            description=description,
            ceo=ceo.name if ceo else "the CEO",
        )
        brief = f"Your job ({role}): {description}\n\nThe organisation's task:\n{self.ctx.instruction}"
        try:
            await self.ctx.spawn(
                agent.name,
                self.specialist_role,
                brief,
                name=name,
                system=system,
                tools=SPECIALIST_ORG_TOOLS + granted,
                title=role,
            )
        except Exception as exc:  # SpawnRefused: the team's own limits
            raise ToolError(str(exc)) from None
        self.hires[name] = {
            "role": role,
            "description": description,
            "tools": granted,
            "hired_t": self._t(),
            "fired_t": None,
            "review": None,
        }
        self.peak_live = max(self.peak_live, len(self.live()))
        note = f" Unknown tools ignored: {', '.join(unknown)}." if unknown else ""
        return (
            f"Hired {name} as {role} with tools {', '.join(granted) or 'none'}.{note} They have started; "
            f"reach them with SendMessage or @{name}. On payroll: {len(self.live())}/{self.max_specialists}."
        )

    @tool
    async def FireOrgAgent(
        self,
        name: str,
        agent: Agent,
        delivered: str = "",
        shortfalls: str = "",
        category: str = "",
        score: int | None = None,
    ) -> str:
        """Fire a specialist (frees a payroll slot), with an exit review.

        Args:
            name: the specialist.
            delivered: what they delivered.
            shortfalls: what they missed.
            category: a one-word category for the review.
            score: 0 to 10.
        """
        self._gate(agent, "FireOrgAgent")
        m = self.ctx.member(name)
        if m is None or m.role != self.specialist_role:
            raise ToolError(f"no specialist called {name}")
        if m.fired:
            raise ToolError(f"{name} was already fired")
        self.ctx.fire(name)
        self.hires.setdefault(name, {})
        self.hires[name].update(
            fired_t=self._t(),
            review={
                "delivered": delivered,
                "shortfalls": shortfalls,
                "category": category,
                "score": score,
            },
        )
        return f"Fired {name}. On payroll: {len(self.live())}/{self.max_specialists}."

    @tool
    async def UpdateOrgAgentTools(
        self, name: str, tools: list[str], agent: Agent
    ) -> str:
        """Change a specialist's environment tools (from their next turn).

        Args:
            name: the specialist.
            tools: the environment tools they should have.
        """
        self._gate(agent, "UpdateOrgAgentTools")
        m = self.ctx.member(name)
        if m is None or m.role != self.specialist_role or m.fired:
            raise ToolError(f"no specialist called {name} on the payroll")
        env = self._env_tools()
        granted = [t for t in tools if t in env]
        self.ctx.set_tools(name, SPECIALIST_ORG_TOOLS + granted)
        return f"{name} now has {', '.join(granted) or 'no environment tools'}."

    # -- channels -----------------------------------------------------------------------------------
    @tool
    async def CreateChannels(self, channels: list[dict], agent: Agent) -> str:
        """Create topic channels.

        Args:
            channels: a list of {"name": ..., "description": ..., "level": "full" | "light" | "muted"}; level is
                everyone's starting subscription.
        """
        self._gate(agent, "CreateChannels")
        made = []
        for spec in channels:
            name = str(spec.get("name", "")).lstrip("#").strip()
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", name):
                raise ToolError(
                    f"channel names are lowercase letters, digits, - or _: {name!r}"
                )
            level = spec.get("level", "full")
            if level not in LEVELS:
                raise ToolError(f"level must be one of {', '.join(LEVELS)}")
            if name not in self.channels:
                self.channels[name] = Channel(
                    name, str(spec.get("description", "")), level
                )
                made.append("#" + name)
        return f"Created {', '.join(made) or 'nothing new'}."

    @tool
    async def ListChannels(self, agent: Agent) -> str:
        """List channels with your subscription level and unread count."""
        rows = []
        for ch in self.channels.values():
            unread = sum(
                1
                for p in ch.posts
                if p.seq > self.cursors.get((agent.name, ch.name), 0)
            )
            rows.append(
                f"#{ch.name} ({self._level(ch, agent.name)}, {len(ch.posts)} posts, {unread} unread)"
                + (f": {ch.description}" if ch.description else "")
            )
        traces = ", ".join("#" + m.name for m in self._everyone())
        return "\n".join(rows) + f"\nTrace channels (read-only): #self, {traces}"

    @tool
    async def PostToChannel(
        self,
        channel: str,
        text: str,
        agent: Agent,
        attachments: list[str] | None = None,
    ) -> str:
        """Post to a channel. Mention teammates with @name to reach them in full even if they muted it.

        Args:
            channel: the channel, e.g. "general".
            text: the post.
            attachments: archive paths to attach.
        """
        ch = self._channel(channel)
        missing = [a for a in attachments or [] if a not in self.archive]
        if missing:
            raise ToolError(f"not in the archive: {', '.join(missing)}")
        post = Post(
            len(ch.posts) + 1, agent.name, text, self._t(), list(attachments or [])
        )
        ch.posts.append(post)
        mentioned = set(MENTION.findall(text))
        counts = {"full": 0, "light": 0, "muted": 0}
        for m in self._everyone():
            if m.name == agent.name:
                continue
            level = "full" if m.name in mentioned else self._level(ch, m.name)
            counts[level] += 1
            if level == "full":
                self._send(m.name, f"[#{ch.name}] {post.render()}")
            elif level == "light":
                snippet = text[: self.light_chars] + (
                    "…" if len(text) > self.light_chars else ""
                )
                self._send(
                    m.name,
                    f"[#{ch.name}] #{post.seq} {agent.name}: {snippet} "
                    f"(preview; ViewChannelMessages #{ch.name} to read)",
                )
        return (
            f"Posted to #{ch.name} as #{post.seq}: delivered in full to {counts['full']}, as a preview to "
            f"{counts['light']}, muted for {counts['muted']}."
        )

    @tool(read_only=True)
    async def ViewChannelMessages(
        self, channel: str, agent: Agent, after: int | None = None, limit: int = 20
    ) -> str:
        """Read a channel from your cursor (only what is new), or from `after`. Trace channels #self and
        #<name> show an agent's whole context, verbatim.

        Args:
            channel: e.g. "general", "#self", or a teammate's name.
            after: read items after this number instead of from your cursor.
            limit: at most this many items.
        """
        key = channel.lstrip("#")
        if key == "self" or (
            key not in self.channels and self.ctx.member(key) is not None
        ):
            return self._trace(
                agent, agent.name if key == "self" else key, after, limit
            )
        ch = self._channel(key)
        start = (
            self.cursors.get((agent.name, ch.name), 0) if after is None else int(after)
        )
        page = [p for p in ch.posts if p.seq > start][: max(1, int(limit))]
        if page:
            self.cursors[(agent.name, ch.name)] = max(
                self.cursors.get((agent.name, ch.name), 0), page[-1].seq
            )
        more = len([p for p in ch.posts if p.seq > (page[-1].seq if page else start)])
        body = "\n".join(p.render() for p in page) or f"No new posts in #{ch.name}."
        return body + (f"\n({more} more; read again)" if more else "")

    @tool(read_only=True)
    async def SearchChannelMessages(
        self, pattern: str, agent: Agent, channel: str | None = None
    ) -> str:
        """Regex search over one channel or all of them.

        Args:
            pattern: a regular expression.
            channel: limit to this channel.
        """
        try:
            rx = re.compile(pattern, re.I)
        except re.error as exc:
            raise ToolError(f"bad pattern: {exc}") from None
        chans = [self._channel(channel)] if channel else list(self.channels.values())
        hits = [
            f"[#{c.name}] {p.render()}"
            for c in chans
            for p in c.posts
            if rx.search(p.text)
        ]
        return "\n".join(hits[-30:]) or "No matches."

    @tool
    async def SetChannelSubscription(
        self, channel: str, level: str, agent: Agent
    ) -> str:
        """Choose how a channel reaches you: full (every post verbatim), light (a preview), muted (nothing,
        except @mentions).

        Args:
            channel: the channel.
            level: full, light or muted.
        """
        ch = self._channel(channel)
        if level not in LEVELS:
            raise ToolError(f"level must be one of {', '.join(LEVELS)}")
        ch.levels[agent.name] = level
        return f"#{ch.name}: {level}."

    @tool
    async def ReactToMessage(
        self, channel: str, seq: int, emoji: str, agent: Agent
    ) -> str:
        """Toggle a reaction on a post; its author is told.

        Args:
            channel: the channel.
            seq: the post number.
            emoji: the reaction.
        """
        ch = self._channel(channel)
        post = next((p for p in ch.posts if p.seq == int(seq)), None)
        if post is None:
            raise ToolError(f"no post #{seq} in #{ch.name}")
        who = post.reactions.setdefault(emoji, set())
        if agent.name in who:
            who.discard(agent.name)
            return "Reaction removed."
        who.add(agent.name)
        if post.author != agent.name and self.ctx.member(post.author) is not None:
            self.ctx.deliver(
                post.author,
                f"[#{ch.name}] {agent.name} reacted {emoji} to your #{post.seq}",
                wake=False,
            )
        return "Reacted."

    # -- direct ------------------------------------------------------------------------------------
    @tool
    async def SendMessage(self, to: str, text: str, agent: Agent) -> str:
        """Message one teammate privately (they read it at their next turn).

        Args:
            to: the teammate's name.
            text: the message.
        """
        m = self.ctx.member(to)
        if m is None or m.fired:
            raise ToolError(f"no teammate called {to}")
        self.dms += 1
        self._send(to, f"[DM from {agent.name}] {text}")
        return f"Sent to {to}."

    @tool
    async def WaitForMessages(self, agent: Agent) -> str:
        """Wait until a message, mention or report arrives (returns at once if some are waiting)."""
        items = await self.ctx.wait(agent.name)
        return "\n\n".join(items) if items else "No messages (you were stopped)."

    @tool
    async def ReportToCEO(
        self,
        status: str,
        summary: str,
        agent: Agent,
        artifacts: list[str] | None = None,
    ) -> str:
        """Send the CEO a structured report. It does not end your work or free your slot.

        Args:
            status: e.g. done, blocked, in progress.
            summary: what you did and found.
            artifacts: archive paths or workspace files.
        """
        self._gate(agent, "ReportToCEO")
        ceo = self._ceo()
        if ceo is None:
            raise ToolError("there is no CEO")
        self.reports.append(
            {
                "from": agent.name,
                "status": status,
                "summary": summary,
                "artifacts": list(artifacts or []),
                "t": self._t(),
            }
        )
        att = f"\nArtifacts: {', '.join(artifacts)}" if artifacts else ""
        self._send(ceo.name, f"[report from {agent.name}, {status}] {summary}{att}")
        return "Reported to the CEO."

    # -- archive and notes ---------------------------------------------------------------------------
    @tool(read_only=True)
    async def ListArchive(self, agent: Agent) -> str:
        """List archive documents."""
        return (
            "\n".join(f"{p} ({len(t)} chars)" for p, t in sorted(self.archive.items()))
            or "The archive is empty."
        )

    @tool(read_only=True)
    async def ViewArchiveFile(self, path: str, agent: Agent) -> str:
        """Read an archive document.

        Args:
            path: the document's path.
        """
        if path not in self.archive:
            raise ToolError(f"no archive document {path}")
        return self.archive[path]

    @tool
    async def WriteToArchive(self, path: str, content: str, agent: Agent) -> str:
        """Create or replace an archive document (markdown).

        Args:
            path: e.g. "notes/research.md".
            content: the document.
        """
        self.archive[path] = content
        return f"Wrote {path} ({len(content)} characters)."

    @tool
    async def EditArchiveFile(
        self, path: str, old_text: str, new_text: str, agent: Agent
    ) -> str:
        """Replace one exact passage of an archive document.

        Args:
            path: the document.
            old_text: text that occurs exactly once.
            new_text: its replacement.
        """
        doc = self.archive.get(path)
        if doc is None:
            raise ToolError(f"no archive document {path}")
        if doc.count(old_text) != 1:
            raise ToolError(
                f"old_text occurs {doc.count(old_text)} times; it must occur once"
            )
        self.archive[path] = doc.replace(old_text, new_text)
        return f"Edited {path}."

    @tool
    async def MoveArchiveFile(self, path: str, new_path: str, agent: Agent) -> str:
        """Rename an archive document.

        Args:
            path: the document.
            new_path: its new path.
        """
        if path not in self.archive:
            raise ToolError(f"no archive document {path}")
        if new_path in self.archive:
            raise ToolError(f"{new_path} exists")
        self.archive[new_path] = self.archive.pop(path)
        return f"Moved {path} to {new_path}."

    @tool
    async def TodoWrite(self, items: list[str], agent: Agent) -> str:
        """Replace your private to-do list.

        Args:
            items: the list, in order.
        """
        self.todos[agent.name] = list(items)
        return "\n".join(f"- {i}" for i in items) or "To-do list cleared."

    # -- mechanism -----------------------------------------------------------------------------------
    def _level(self, ch: Channel, name: str) -> str:
        return ch.levels.get(name, ch.default)

    def _trace(self, agent: Agent, who: str, after: int | None, limit: int) -> str:
        m = self.ctx.member(who)
        if m is None:
            raise ToolError(f"no agent called {who}")
        items = m.transcript
        key = "trace:" + who
        start = self.cursors.get((agent.name, key), 0) if after is None else int(after)
        out, size, last = [], 0, start
        for i, msg in enumerate(
            items[start : start + max(1, int(limit))], start=start + 1
        ):
            line = f"[{i}] {msg.get('role')}: {msg.get('content') or ''}"
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                line += f"\n    -> {fn.get('name')}({fn.get('arguments')})"
            if out and size + len(line) > TRACE_CAP:
                break
            out.append(line)
            size += len(line)
            last = i
        self.cursors[(agent.name, key)] = max(
            self.cursors.get((agent.name, key), 0), last
        )
        more = len(items) - last
        return ("\n".join(out) or f"Nothing new in #{who}.") + (
            f"\n({more} more; read again)" if more > 0 else ""
        )

    def _env_tools(self) -> list[str]:
        """Tools from the team's other worlds (sandbox, task tools): what a CEO can grant."""
        return sorted(
            t
            for world, names in self.ctx.world_tools().items()
            if names and not ORG_TOOLS.issuperset(names)
            for t in names
        )

    def _new_name(self) -> str:
        i = len(self.hires)
        while True:
            name = (
                COLOURS[i % len(COLOURS)]
                + THINKERS[(i * 5 + i // len(COLOURS)) % len(THINKERS)]
            )
            if self.ctx.member(name) is None:
                return name
            i += 1

    def _on_park(self, member: Any) -> None:
        """Quiescence: when every live specialist waits, wake the CEO with who has been working."""
        ceo = self._ceo()
        if ceo is None or ceo.fired:
            return
        live = self.live()
        if member.role == self.specialist_role or member is ceo:
            if all(m.parked for m in live) and (live or member is ceo):
                turns = ", ".join(
                    f"{m.name}: {m.model_calls - self.seen.get(m.name, 0)}"
                    for m in live
                )
                for m in live:
                    self.seen[m.name] = m.model_calls
                self.ctx.deliver(
                    ceo.name,
                    "[quiescence] Every specialist is waiting for messages."
                    + (
                        f" Turns since you last heard: {turns}."
                        if turns
                        else " Nobody is on the payroll."
                    ),
                    wake=False,
                )

    def _t(self) -> float:
        return round(self.ctx.elapsed(), 2) if self.ctx is not None else time.time()

    def snapshot(self) -> dict[str, Any]:
        return {
            "plan": self.archive.get("plan.md"),
            "hires": self.hires,
            "peak_live": self.peak_live,
            "max_specialists": self.max_specialists,
            "channels": {
                c.name: [
                    {
                        "seq": p.seq,
                        "author": p.author,
                        "text": p.text,
                        "t": p.t,
                        "attachments": p.attachments,
                    }
                    for p in c.posts
                ]
                for c in self.channels.values()
            },
            "reports": self.reports,
            "dms": self.dms,
            "archive": self.archive,
        }

    def metrics(self) -> dict[str, float]:
        reviews = [h["review"] for h in self.hires.values() if h.get("review")]
        return {
            "hired": len(self.hires),
            "peak_live": self.peak_live,
            "underhire": max(0, self.max_specialists - self.peak_live),
            "posts": sum(len(c.posts) for c in self.channels.values()),
            "dms": self.dms,
            "reports": len(self.reports),
            "archive_docs": len(self.archive),
            "exit_reviews": len(reviews),
        }


async def organisation(team: Any) -> None:
    """The organisation's program: the CEO runs until its final message (or the deadline); then, with the
    roster frozen, it fires everyone left with exit reviews. The barrier (`program`) stops the rest."""
    org = next(
        (w.world for w in team.hosts.mounted.values() if isinstance(w.world, OrgWorld)),
        None,
    )
    if org is None:
        raise RuntimeError("the organisation program needs an OrgWorld")
    ceo = next(m for m in await team.initial() if m.role == org.ceo_role)
    ceo.autowake = False
    await ceo.run()
    org.frozen = True
    left = org.live()
    if left and team.params.get("exit_reviews", True) and not ceo.fired:
        await ceo.run(EXIT_PROMPT.format(names=", ".join(m.name for m in left)))
