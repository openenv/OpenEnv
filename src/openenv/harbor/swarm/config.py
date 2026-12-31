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

"""Team configuration: one object model behind presets, overrides, YAML and Python.

Every level compiles to `TeamConfig`:

    preset name  ->  preset dict  ->  + `--set` overrides  ->  + YAML file  ->  TeamConfig.validate()

A Legion `team.yaml` is accepted as is: the keys that describe team shape are translated, and
infrastructure keys (workers, inference, environment, task) are listed in `TeamConfig.notices`
and ignored, because here they belong to the rollout call, not the team.

Anything named by a string `module:attr` (program, hooks, router, reward, credit, barrier, world
factories) is imported during validation, so a typo fails before a sandbox starts.
"""

from __future__ import annotations

import copy
import importlib
import os
import re
from pathlib import Path
from typing import Any, Callable, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

NAME = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")

BARRIERS = ("all", "program", "first_done")
REWARDS = ("verifier",)
# With per-member sandboxes (`sandbox: own`) every member is graded on its own copy of the task; the
# team reward aggregates those grades.
AGGREGATES = ("mean", "max", "min", "sum")
CREDITS = ("equal", "verifier_keys", "own", "none")
SANDBOX_BINDINGS = ("main", "none", "own")
PLANNED_BINDINGS = ("clone:",)
HOOK_EVENTS = ("on_turn", "on_tool", "on_message", "on_member_done", "on_deadline")


class TeamConfigError(ValueError):
    """A team config that cannot run. Each line names the key and how to fix it."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(
            "team config is invalid:\n" + "\n".join(f"  - {p}" for p in problems)
        )


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


# A function, class or object passed from Python, or its `module:attr` name (YAML, CLI).
Ref = Union[str, Callable[..., Any]]


class Budget(_Strict):
    """Limits for one member (or, under `budgets.team`, for the whole team)."""

    model_calls: int | None = Field(default=None, ge=1)
    tool_calls: int | None = Field(default=None, ge=1)
    wall_s: float | None = Field(default=None, gt=0)


class Role(_Strict):
    """One kind of member. `count` members start with the episode; spawn may add more."""

    name: str | None = (
        None  # set when roles are passed as a list (`team(Role("lead"), ...)`)
    )
    count: int = Field(default=1, ge=0)
    prompt: str | None = None
    role_file: str | None = None
    harness: Ref = "tool-loop"
    engine: str = "default"
    train: bool = True
    tools: list[str] | None = None
    sandbox: str = "main"
    inputs: str = "shared"
    budget: Budget | None = None
    max_turns: int = Field(default=50, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    request: dict[str, Any] = Field(default_factory=dict)
    nudge: str | None = "Continue with a tool call. When you are done, stop."
    on_stall: str | None = None
    # Context guard (tool-loop): past `warn_at` of `context` tokens the member reads `context_note` once
    # (`{left}` = tokens left); when fewer than 256 remain it calls `on_stall` (or stops).
    context: int | None = Field(default=None, ge=1024)
    warn_at: float = 0.75
    context_note: str | None = None
    # Client-side tool-call parsing when the engine returns calls as text ("qwen": JSON or XML <tool_call>
    # blocks). An unparseable block becomes a call the world counts as malformed, as in a token-level agent.
    tool_parser: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)

    def __init__(self, name: str | None = None, /, **data: Any) -> None:
        if name is not None:
            data["name"] = name
        super().__init__(**data)


class Channel(_Strict):
    visibility: str | dict[str, list[str]] = "all"
    router: Ref | None = None


class Spawn(_Strict):
    roles: list[str]
    max_agents: int = Field(default=8, ge=1)
    max_depth: int = Field(default=2, ge=1)


class Term(_Strict):
    weight: float
    scale_by: str | None = None


class Outcome(_Strict):
    reward: Ref = "verifier"
    reward_key: str = ""
    credit: Ref = "equal"
    terms: dict[str, Term] = Field(default_factory=dict)


class WorldRef(_Strict):
    factory: Ref
    prefix: str = ""
    kwargs: dict[str, Any] = Field(default_factory=dict)


class Engine(_Strict):
    llm_url: str
    model: str = ""
    api_key_env: str | None = None


class TeamConfig(_Strict):
    """A whole team. Built by `load_team`; construct directly only from code."""

    name: str = "team"
    program: Ref = "concurrent"
    roles: dict[str, Role]
    instruction_to: str | list[str] = "all"
    channels: dict[str, Channel] = Field(default_factory=dict)
    worlds: dict[str, WorldRef] = Field(default_factory=dict)
    spawn: Spawn | None = None
    budgets: dict[str, Budget] = Field(default_factory=dict)
    hooks: dict[str, list[Ref]] = Field(default_factory=dict)
    barrier: Ref = "all"
    outcome: Outcome = Field(default_factory=Outcome)
    deadline_s: float = Field(default=1800.0, gt=0)
    sandboxes: dict[str, str] = Field(default_factory=lambda: {"main": "task"})
    engines: dict[str, Engine] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    # Where relative paths (role_file) resolve; not part of the schema users write.
    base_dir: str = Field(default=".", exclude=True)
    notices: list[str] = Field(default_factory=list, exclude=True)

    # -- derived ----------------------------------------------------------------------------------
    @property
    def copies(self) -> bool:
        """Per-member sandboxes: every `sandbox: own` member works on its own copy of the task (its own
        Harbor Trial and verifier run); worlds (board, your own) stay shared. Legion's model of a swarm."""
        return any(r.sandbox == "own" for r in self.roles.values())

    def initial_members(self) -> list[tuple[str, str]]:
        """`(name, role)` for every member that starts with the episode, in a stable order.

        One role with one member is named after the role; otherwise `<role><i>`. A config with a
        single unnamed role (`agents.count: N`) uses `agent1..agentN`, Legion's and Wide SEC's
        naming.
        """
        out: list[tuple[str, str]] = []
        for role, spec in self.roles.items():
            if spec.count == 1 and len(self.roles) > 1:
                out.append((role, role))
            else:
                out += [(f"{role}{i + 1}", role) for i in range(spec.count)]
        return out

    def role_prompt(self, role: str) -> str | None:
        """`role_file` wins over `prompt`, so a YAML file can replace a preset's inline prompt."""
        spec = self.roles[role]
        if spec.role_file:
            return (Path(self.base_dir) / spec.role_file).read_text()
        return spec.prompt

    def to_dict(self) -> dict[str, Any]:
        """Plain data: objects passed from Python print as their `module:qualname`."""
        return _names(self.model_dump(exclude_defaults=True))

    def to_yaml(self) -> str:
        return yaml.dump(
            self.to_dict(),
            Dumper=_BlockDumper,
            sort_keys=False,
            allow_unicode=True,
            width=100,
        )

    # -- validation -------------------------------------------------------------------------------
    def check(self) -> "TeamConfig":
        """Every cross-field rule, all problems at once. Returns self for chaining."""
        problems: list[str] = []
        if not self.roles:
            problems.append(
                "roles: at least one role is needed (e.g. `agents: {count: 2}`)"
            )
        for name, spec in self.roles.items():
            where = f"roles.{name}"
            if not NAME.match(name):
                problems.append(
                    f"{where}: role names are lowercase letters, digits, - or _"
                )
            if spec.engine != "default" and spec.engine not in self.engines:
                problems.append(
                    f"{where}.engine: '{spec.engine}' is not in engines "
                    f"({', '.join(self.engines) or 'none defined'}); add engines.{spec.engine}: "
                    "{llm_url: ..., model: ...}"
                )
            if spec.sandbox.startswith(PLANNED_BINDINGS):
                problems.append(
                    f"{where}.sandbox: '{spec.sandbox}' (a clone of another member's sandbox) is planned, not "
                    "built yet; use main, own or none"
                )
            elif spec.sandbox not in SANDBOX_BINDINGS:
                problems.append(f"{where}.sandbox: must be one of {SANDBOX_BINDINGS}")
            if spec.inputs not in ("shared", "per_member"):
                problems.append(f"{where}.inputs: must be shared or per_member")
            if spec.role_file and not (Path(self.base_dir) / spec.role_file).is_file():
                problems.append(
                    f"{where}.role_file: {spec.role_file} not found under {self.base_dir}"
                )
            if callable(spec.harness) or spec.harness in RUNTIMES:
                pass
            elif ":" in spec.harness:
                _check_ref(f"{where}.harness", spec.harness, problems)
            else:
                problems.append(
                    f"{where}.harness: '{spec.harness}' is not a member runtime ({', '.join(RUNTIMES)} or "
                    "module:Class). Harbor's installed harnesses as team members are planned, not built yet"
                )
            if spec.on_stall is not None and not spec.on_stall:
                problems.append(
                    f"{where}.on_stall: name a tool to call when the member stalls, or omit it"
                )
        if not self.initial_members():
            problems.append("roles: no member starts the episode (every count is 0)")
        if self.spawn is not None:
            for role in self.spawn.roles:
                if role not in self.roles:
                    problems.append(
                        f"spawn.roles: no role named '{role}' (roles: {', '.join(self.roles)})"
                    )
            if self.spawn.max_agents < len(self.initial_members()):
                problems.append(
                    f"spawn.max_agents: {self.spawn.max_agents} is below the {len(self.initial_members())} "
                    "members that start the episode"
                )
        targets = self.instruction_to if isinstance(self.instruction_to, list) else []
        for role in targets:
            if role not in self.roles:
                problems.append(f"instruction_to: no role named '{role}'")
        if isinstance(self.instruction_to, str) and self.instruction_to != "all":
            problems.append("instruction_to: 'all' or a list of role names")
        for cname, channel in self.channels.items():
            if isinstance(channel.visibility, dict):
                for src, dsts in channel.visibility.items():
                    for role in [src, *dsts]:
                        if role not in self.roles:
                            problems.append(
                                f"channels.{cname}.visibility: no role named '{role}'"
                            )
            elif channel.visibility not in ("all", "role"):
                problems.append(
                    f"channels.{cname}.visibility: 'all', 'role', or a map role -> [roles it can reach]"
                )
            if channel.router:
                _check_ref(f"channels.{cname}.router", channel.router, problems)
        for role in self.budgets:
            if role != "team" and role not in self.roles:
                problems.append(
                    f"budgets.{role}: not a role (use 'team' or a role name)"
                )
        for event, refs in self.hooks.items():
            if event not in HOOK_EVENTS:
                problems.append(
                    f"hooks.{event}: unknown event; one of {', '.join(HOOK_EVENTS)}"
                )
            for ref in refs:
                if ref not in BUILTIN_HOOKS:
                    _check_ref(f"hooks.{event}", ref, problems)
        if self.barrier not in BARRIERS:
            _check_ref(
                "barrier",
                self.barrier,
                problems,
                hint=f"or one of {', '.join(BARRIERS)}",
            )
        if self.copies:
            mixed = [n for n, r in self.roles.items() if r.sandbox == "main"]
            if mixed:
                problems.append(
                    f"roles: {', '.join(mixed)} use the shared sandbox while others have their own; with "
                    "per-member sandboxes every role is own (graded on its copy) or none (no sandbox)"
                )
            if self.spawn is not None:
                own = [
                    r
                    for r in self.spawn.roles
                    if r in self.roles and self.roles[r].sandbox == "own"
                ]
                if own:
                    problems.append(
                        f"spawn.roles: {', '.join(own)} have sandbox: own; spawning a member with its own "
                        "copy of the task mid-episode is planned, not built yet"
                    )
        if self.outcome.reward in AGGREGATES:
            if not self.copies:
                problems.append(
                    f"outcome.reward: '{self.outcome.reward}' aggregates per-member grades, which needs "
                    "per-member sandboxes (a role with sandbox: own); use verifier or a module:fn"
                )
        elif self.outcome.reward not in REWARDS:
            if self.outcome.reward in ("vote", "select", "all"):
                problems.append(
                    f"outcome.reward: '{self.outcome.reward}' is planned; use one of "
                    f"verifier, {', '.join(AGGREGATES)} or a module:fn"
                )
            else:
                _check_ref(
                    "outcome.reward",
                    self.outcome.reward,
                    problems,
                    hint=f"or verifier, or with sandbox: own one of {', '.join(AGGREGATES)}",
                )
        if self.outcome.credit == "own" and not self.copies:
            problems.append(
                "outcome.credit: 'own' is each member's grade on its own copy of the task, which "
                "needs sandbox: own; use equal, verifier_keys or a module:fn"
            )
        if self.outcome.credit not in CREDITS:
            _check_ref(
                "outcome.credit",
                self.outcome.credit,
                problems,
                hint=f"or one of {', '.join(CREDITS)}",
            )
        if self.program not in PROGRAMS:
            _check_ref(
                "program",
                self.program,
                problems,
                hint=f"or a preset program: {', '.join(PROGRAMS)}",
            )
        for wname, ref in self.worlds.items():
            if not NAME.match(wname):
                problems.append(
                    f"worlds.{wname}: world names are lowercase letters, digits, - or _"
                )
            if ref.factory not in BUILTIN_WORLDS:
                _check_ref(
                    f"worlds.{wname}.factory",
                    ref.factory,
                    problems,
                    hint=f"or a built-in world: {', '.join(BUILTIN_WORLDS)}",
                )
        if set(self.sandboxes) != {"main"} or self.sandboxes.get("main") != "task":
            problems.append(
                "sandboxes: only {main: task} is built so far (one shared sandbox per team)"
            )
        if problems:
            raise TeamConfigError(problems)
        return self


# Filled by the modules that own them (programs.py, worlds.py, hooks in team.py): config must not
# import the runtime, so the names are registered here and resolved at run time.
PROGRAMS: dict[str, Any] = {}
RUNTIMES = ("tool-loop", "scripted")
BUILTIN_WORLDS: dict[str, Any] = {}
BUILTIN_HOOKS: dict[str, Any] = {}


def import_ref(ref: str) -> Any:
    """`module:attr` (or `module:attr.sub`) -> the object."""
    if ":" not in ref:
        raise ValueError(f"'{ref}' is not an import reference (expected module:attr)")
    module_name, attr = ref.split(":", 1)
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _check_ref(where: str, ref: Any, problems: list[str], hint: str = "") -> None:
    if not isinstance(ref, str):  # passed as an object from Python
        if not callable(ref):
            problems.append(
                f"{where}: expected a function, class or 'module:attr', got {type(ref).__name__}"
            )
        return
    try:
        import_ref(ref)
    except Exception as exc:  # noqa: BLE001  any import failure is a config problem
        extra = f" ({hint})" if hint else ""
        problems.append(
            f"{where}: cannot import '{ref}': {type(exc).__name__}: {exc}{extra}"
        )


# -- loading ---------------------------------------------------------------------------------------

LEGION_INFRA_KEYS = (
    "inference",
    "task",
    "environment",
    "workers",
    "naming",
    "mode",
    "model",
    "team_file",
    "tools",
    "selector",
    "sweep",
    "compute",
    "bucket",
    "stop_on_success",
    "success_check",
)


class _BlockDumper(yaml.SafeDumper):
    """Multi-line strings (prompts) print as `|` blocks, as people write them."""


_BlockDumper.add_representer(
    str,
    lambda d, v: d.represent_scalar(
        "tag:yaml.org,2002:str", v, style="|" if "\n" in v else None
    ),
)

LEGION_BOARD_NOTE = (
    "Note: in this harness the message board is your post and read_board tools; they replace "
    "`legion-tool message_board.post` and `legion-tool message_board.read` (there is no legion-tool command)."
)


def from_legion(
    raw: dict[str, Any], base_dir: str = "."
) -> tuple[dict[str, Any], list[str]]:
    """Translate the team-shape keys of a Legion `team.yaml`; list the ones ignored.

    Legion runs every agent in its own Harbor Trial, graded on its own: here that is `sandbox: own` for
    every role, the team reward the mean of the copies and each agent's credit its own grade. The
    `team_file` text (and a role's `role_file` after it) is the role prompt, as Legion composes them.
    """
    out: dict[str, Any] = {}
    notices: list[str] = [
        "Legion runs each agent in its own Trial: roles use sandbox: own (graded per copy, "
        "team reward = mean of the copies, credit = own grade)"
    ]
    base = Path(base_dir)
    team_text = (base / raw["team_file"]).read_text() if raw.get("team_file") else ""
    agents = raw.get("agents") or {}
    limits = raw.get("limits") or {}

    def role_of(spec: dict[str, Any], name: str) -> dict[str, Any]:
        spec = dict(spec or {})
        role: dict[str, Any] = {"count": spec.pop("count", 1), "sandbox": "own"}
        text = team_text
        if spec.get("role_file"):
            role_text = (base / spec.pop("role_file")).read_text()
            text = f"{text}\n\n{role_text}" if text else role_text
        if spec.get("prompt"):
            text = f"{text}\n\n{spec.pop('prompt')}" if text else spec.pop("prompt")
        if (
            "legion-tool" in text
        ):  # Legion's tool CLI: here the board is post/read_board
            text = f"{text}\n\n{LEGION_BOARD_NOTE}"
            if not any("legion-tool" in n for n in notices):
                notices.append(
                    "the team text uses legion-tool commands: a note maps them to post/read_board"
                )
        if text:
            role["prompt"] = text
        if "harness" in spec:
            role["harness"] = spec.pop("harness")
        if "model" in spec:
            notices.append(
                f"agents.roles.{name}.model: map it to an engine (roles.{name}.engine)"
            )
            spec.pop("model")
        for key in ("workers", "inference", "loop", "image", "env", "secrets"):
            spec.pop(key, None)
        if spec:
            notices.append(f"agents.roles.{name}: ignored keys {sorted(spec)}")
        if "agent_max_turns" in limits:
            role["max_turns"] = int(limits["agent_max_turns"])
        return role

    if agents.get("roles"):
        out["roles"] = {
            name: role_of(spec, name) for name, spec in agents["roles"].items()
        }
    elif "count" in agents:
        out["roles"] = {"agent": role_of({"count": agents["count"]}, "agent")}
    elif "agents" in raw:
        raise TeamConfigError(
            ["agents: a Legion spec needs agents.count or agents.roles"]
        )
    out["outcome"] = {"reward": "mean", "credit": "own"}
    resources = raw.get("resources") or {}
    if "message_board" in resources:
        out.setdefault("channels", {})["board"] = {"visibility": "all"}
        out.setdefault("worlds", {})["board"] = {"factory": "board"}
    if "world" in resources:
        notices.append(
            "resources.world: point worlds.<name>.factory at the world class to host it per team"
        )
    if "spawn" in resources:
        notices.append(
            "resources.spawn: spawning a member with its own copy mid-episode is planned"
        )
    if "run_timeout_seconds" in limits:
        out["deadline_s"] = float(limits["run_timeout_seconds"])
    if "loop" in raw:
        loop = raw["loop"] or {}
        if loop.get("final"):
            out["program"] = "rounds"
            out.setdefault("params", {})["final"] = (loop["final"] or {}).get("prompt")
        notices.append(
            "loop: translated to the rounds program where possible; wake rules use hooks.on_message"
        )
    ignored = sorted(k for k in raw if k in LEGION_INFRA_KEYS and k != "team_file")
    if ignored:
        notices.append(
            f"ignored Legion infrastructure keys (set them on the rollout call): {ignored}"
        )
    if "name" in raw:
        out["name"] = str(raw["name"])
    return out, notices


_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(text: str) -> str:
    """`${VAR}` and `${VAR:-default}`, as Legion's spec loader expands them."""
    return _ENV_REF.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), text)


def is_legion(raw: dict[str, Any]) -> bool:
    return "agents" in raw or "resources" in raw or "inference" in raw


def apply_overrides(
    raw: dict[str, Any], overrides: list[str] | dict[str, Any]
) -> dict[str, Any]:
    """`roles.worker.engine=small` style overrides, values parsed as YAML (`3`, `true`, `[a, b]`)."""
    out = copy.deepcopy(raw)
    items = (
        overrides.items()
        if isinstance(overrides, dict)
        else [_split_override(o) for o in overrides]
    )
    for path, value in items:
        node = out
        keys = path.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise TeamConfigError([f"--set {path}: '{key}' is not a mapping"])
        node[keys[-1]] = value
    return out


def _split_override(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise TeamConfigError([f"--set {item}: expected key.path=value"])
    path, value = item.split("=", 1)
    return path.strip(), yaml.safe_load(value)


def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_team(
    team: Any = None,
    *,
    overrides: list[str] | dict[str, Any] | None = None,
    agents: int | None = None,
) -> TeamConfig:
    """Build and validate a team from any of:

    - a `TeamConfig` (from `team(...)` or a preset function),
    - a function returning one (`presets.lead_workers`, your own `make_team`),
    - a preset name (`"lead-workers"`), `"module:attr"` or `"path/to/file.py:attr"`,
    - a dict, or a YAML file (Legion `team.yaml` included).

    `overrides` (`["roles.worker.count=5"]` or a dict) and `agents` (size of the first role) apply last.
    """
    from . import presets

    base_dir = "."
    notices: list[str] = []
    if team is None:
        team = "team"
    if isinstance(team, TeamConfig):
        raw, base_dir, notices = (
            team.model_dump(exclude_defaults=True),
            team.base_dir,
            list(team.notices),
        )
    elif callable(team):
        return load_team(team(), overrides=overrides, agents=agents)
    elif isinstance(team, dict):
        raw = copy.deepcopy(team)
    elif isinstance(team, (str, Path)) and str(team) in presets.PRESETS:
        return load_team(
            presets.PRESETS[str(team)](), overrides=overrides, agents=agents
        )
    elif isinstance(team, str) and ":" in team and not Path(team).is_file():
        return load_team(_import_team(team), overrides=overrides, agents=agents)
    else:
        path = Path(team)
        if not path.is_file():
            raise TeamConfigError(
                [
                    f"team: '{team}' is not a preset ({', '.join(presets.PRESETS)}), a module:attr, or a file"
                ]
            )
        raw = yaml.safe_load(expand_env(path.read_text())) or {}
        base_dir = str(path.parent)
        if (
            isinstance(raw, dict)
            and "spec" in raw
            and "roles" not in raw
            and "agents" not in raw
        ):
            raise TeamConfigError(
                [
                    f"{path.name} is a Legion sweep file (it runs {raw.get('spec')} many times): "
                    "load the team spec it names, and vary it with overrides"
                ]
            )
        if (
            raw
            and not is_legion(raw)
            and "roles" not in raw
            and "preset" not in raw
            and all(isinstance(v, dict) for v in raw.values())
        ):
            raise TeamConfigError(
                [
                    f"{path.name} is not a team spec (no roles, agents or preset); it looks like "
                    "a task list or another kind of file"
                ]
            )
    if "preset" in raw:
        name = raw.pop("preset")
        if name not in presets.PRESETS:
            raise TeamConfigError(
                [f"preset: unknown preset '{name}' ({', '.join(presets.PRESETS)})"]
            )
        raw = merge(presets.PRESETS[name]().model_dump(exclude_defaults=True), raw)
    if is_legion(raw) and "roles" not in raw:
        raw, notices = from_legion(raw, base_dir)
    if overrides:
        raw = apply_overrides(raw, overrides)
    if agents is not None:
        if not raw.get("roles"):
            raise TeamConfigError(["--agents: the team has no roles to size"])
        first = next(iter(raw["roles"]))
        raw["roles"][first] = {**(raw["roles"][first] or {}), "count": int(agents)}
    for rname, role in (raw.get("roles") or {}).items():
        if isinstance(role, dict):
            role.pop("name", None)
    try:
        cfg = TeamConfig.model_validate({**raw, "base_dir": base_dir})
    except ValidationError as exc:
        raise TeamConfigError(
            [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        ) from None
    for rname, role in cfg.roles.items():
        role.name = rname
    cfg.notices = notices
    return cfg.check()


def _import_team(ref: str) -> Any:
    """`module:attr` or `path/to/file.py:attr` -> a TeamConfig or a function returning one."""
    target, attr = ref.rsplit(":", 1)
    if target.endswith(".py"):
        import importlib.util

        spec = importlib.util.spec_from_file_location(Path(target).stem, target)
        if spec is None or spec.loader is None:
            raise TeamConfigError([f"team: cannot load {target}"])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        obj = module
        for part in attr.split("."):
            obj = getattr(obj, part)
        return obj
    try:
        return import_ref(ref)
    except Exception as exc:  # noqa: BLE001
        raise TeamConfigError(
            [f"team: cannot import '{ref}': {type(exc).__name__}: {exc}"]
        ) from None


def resolve(ref: Any, builtins: dict[str, Any]) -> Any:
    """An object passed from Python, a built-in name, or a `module:attr` reference."""
    if not isinstance(ref, str):
        return ref
    return builtins[ref] if ref in builtins else import_ref(ref)


def ref_name(ref: Any) -> Any:
    """How a reference prints: its `module:qualname` when it is an object."""
    if isinstance(ref, str) or not callable(ref):
        return ref
    for name, obj in [
        *PROGRAMS.items(),
        *BUILTIN_WORLDS.items(),
        *BUILTIN_HOOKS.items(),
    ]:
        if obj is ref:
            return name
    return (
        f"{getattr(ref, '__module__', '?')}:{getattr(ref, '__qualname__', repr(ref))}"
    )


def _names(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _names(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_names(v) for v in value]
    return ref_name(value) if callable(value) else value


Program = Callable[..., Any]
