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

"""`run_team_rollout`: one team episode on one Harbor task, start to graded result. Never raises.

    result = await run_team_rollout("tasks/t1", team="lead-workers", llm_url=VLLM, sandbox="docker",
                                    purpose="train", sampling={"temperature": 1.0})

One rollout is one Harbor Trial. Its agent phase is `TeamAgent`, which runs the team's program;
every member's model calls go through the capture proxy under the member's own session. When the
agent phase ends the verifier runs once, the outcome (reward, credit, terms) is computed from its
reward dict, and each member's capture is exported.

A trainer passes its long-lived `capture` (a started `CaptureServer`) so one proxy serves every
team in flight. Without one, a proxy is started for this call and stopped after it, which is the
one-command local path.
"""

from __future__ import annotations

import asyncio
import socket
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from openenv.core.harness.capture.sessions import Upstream

from . import config as C
from .agent import RUNS, TeamRun
from .capture import TeamCapture
from .models import TeamRolloutResult
from .outcome import aggregate_copies, compute_outcome
from .runtime import Member, run_team, Team
from .runtimes import ScriptedRuntime, ToolLoopRuntime


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def run_team_rollout(
    task_dir: str | Path,
    *,
    team: str | Path | dict[str, Any] | C.TeamConfig = "team",
    overrides: list[str] | dict[str, Any] | None = None,
    agents: int | None = None,
    program: Any = None,
    sandbox: str = "docker",
    llm_url: str = "",
    model: str = "",
    api_key: str | None = None,
    capture: Any = None,
    capture_level: str = "tokens",
    purpose: str = "auto",
    sampling: dict[str, Any] | None = None,
    trials_dir: str | Path | None = None,
    dataset: str = "",
    inputs: list[str] | None = None,
    keep_sandbox: bool = False,
    force_build: bool = False,
    environment_kwargs: dict[str, Any] | None = None,
    runtime_factory: Callable[[Member, str, str], Any] | None = None,
    script: dict[str, list[Any]] | None = None,
    team_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> TeamRolloutResult:
    """Run one team episode. See the module docstring.

    Args:
        task_dir: a Harbor task directory.
        team: preset name, YAML path, dict or `TeamConfig` (see `load_team`).
        overrides / agents: `--set key=value` overrides and the `--agents N` shortcut.
        program: a program callable overriding the config's `program`.
        sandbox: Harbor environment type (`docker`, `daytona`, `hf-sandbox`, ...).
        llm_url / model / api_key: the default engine (roles may name others under `engines`).
        capture: a started `CaptureServer` to share; `None` starts one for this call.
        capture_level / purpose / sampling: as for single-agent rollouts; frozen members are `eval`.
        inputs: per-member inputs for roles with `inputs: per_member`.
        runtime_factory: `(member, base_url, api_key) -> runtime`, replacing the config's harnesses.
        script: tool calls for `harness: scripted` members (tests, smoke runs).
    """
    t0 = time.time()
    team_id = team_id or uuid.uuid4().hex[:16]
    task_dir = Path(task_dir)
    result = TeamRolloutResult(
        team_id=team_id,
        task_id=task_dir.name,
        task_name=task_dir.name,
        dataset=dataset,
        sandbox=sandbox,
    )
    try:
        cfg = C.load_team(team, overrides=overrides, agents=agents)
    except C.TeamConfigError as exc:
        result.ok, result.error = False, str(exc)
        return result
    result.team = cfg.name
    result.config = cfg.to_dict()

    own_capture = None
    if capture is None:
        from openenv.core.harness.capture import CaptureServer

        if not llm_url:
            result.ok, result.error = (
                False,
                "llm_url is required when no capture server is passed",
            )
            return result
        own_capture = capture = CaptureServer(
            llm_url=llm_url,
            model=model,
            port=_free_port(),
            api_key=api_key,
            capture_level=capture_level,
        )
        capture.start()
    local_url = f"http://127.0.0.1:{capture.port}/v1"
    upstream = (
        Upstream(
            llm_url=llm_url or getattr(capture, "llm_url", ""),
            model=model,
            api_key=api_key,
        )
        if llm_url
        else None
    )
    tc = TeamCapture(
        capture.registry,
        team_id=team_id,
        config=cfg,
        upstream=upstream or _default_upstream(capture, model),
        capture_level=capture_level,
        purpose=purpose,
        sampling=sampling,
        team_metadata={"task": task_dir.name, **(metadata or {})},
    )

    import httpx

    http = httpx.AsyncClient(
        timeout=900.0,
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=64),
    )

    def factory(member: Member) -> Any:
        sid = tc.mint(member)
        if runtime_factory is not None:
            return runtime_factory(member, local_url, sid)
        harness = member.spec.harness
        served = tc.upstream_for(member).model or model
        if harness == "tool-loop":
            return ToolLoopRuntime(
                member, base_url=local_url, api_key=sid, model=served, http=http
            )
        if harness == "scripted":
            return ScriptedRuntime(member, script)
        cls = C.resolve(harness, {})
        return cls(member, base_url=local_url, api_key=sid, model=served)

    run_id = uuid.uuid4().hex
    RUNS[run_id] = TeamRun(
        config=cfg,
        team_id=team_id,
        runtime_factory=factory,
        program=program,
        inputs=list(inputs or []),
        task={"dir": str(task_dir), "name": task_dir.name},
    )
    trial_name = f"team-{task_dir.name[:28]}-{team_id[:8]}"
    result.trial_name = trial_name
    try:
        tdir = Path(trials_dir or "/tmp/openenv-harbor-trials")
        spec = RUNS[run_id]
        if cfg.copies:  # one Trial per sandbox: own member, graded on its own copy
            per_member = await _run_copies(
                task_dir,
                sandbox,
                run_id,
                cfg,
                trial_name,
                tdir,
                keep_sandbox,
                force_build,
                environment_kwargs,
            )
            _apply_copies(result, per_member, cfg, spec)
        else:
            trial_result = await _run_trial(
                task_dir,
                sandbox,
                run_id,
                cfg,
                trial_name,
                tdir,
                keep_sandbox,
                force_build,
                environment_kwargs,
            )
            _apply_verifier(
                result,
                trial_result,
                cfg,
                list(spec.team.members) if spec.team is not None else [],
                metrics=_world_metrics(spec.team),
            )
        if spec.team is not None:
            result.timed_out = spec.team.timed_out
            result.events = [e.__dict__ for e in spec.team.events]
            members = list(spec.team.members.values())
            result.members = [tc.export(m) for m in members]
            crashed = [
                f"{m.name}: {r.error}"
                for m in members
                for r in m.runs
                if r.stop == "error"
            ]
            if (
                crashed and result.ok
            ):  # a failed model call or a crash is infrastructure, not policy: no reward
                result.ok = False
                result.error = (
                    "member run failed (infrastructure): " + "; ".join(crashed)
                )[:600]
            for m in result.members:
                m.credit = result.credit.get(m.name)
                result.findings += [f"[{m.name}] {f}" for f in m.findings]
            if any(m.rollout_type == "train" for m in result.members):
                result.rollout_type = "train"
        elif result.ok:
            result.ok, result.error = False, result.error or "the team never started"
        if result.rollout_type == "train" and any(
            "[FATAL" in f for f in result.findings
        ):
            result.ok = False
            result.error = result.error or next(
                f for f in result.findings if "[FATAL" in f
            )
    except Exception as exc:  # noqa: BLE001  never raise into a trainer
        result.ok, result.error = False, f"{type(exc).__name__}: {exc}"
    finally:
        if not result.ok:  # infrastructure failure: no reward, never the verifier's 0
            result.reward, result.credit = None, {}
        RUNS.pop(run_id, None)
        tc.release()
        await http.aclose()
        if own_capture is not None:
            own_capture.stop()
        result.wall_s = round(time.time() - t0, 2)
    return result


def _default_upstream(capture: Any, model: str) -> Upstream:
    state = capture.app.state
    return Upstream(
        llm_url=getattr(state, "llm_url", "") or "",
        model=model or getattr(state, "model", "") or "",
    )


async def _run_trial(
    task_dir: Path,
    sandbox: str,
    run_id: str,
    cfg: C.TeamConfig,
    trial_name: str,
    trials_dir: Path,
    keep_sandbox: bool,
    force_build: bool,
    environment_kwargs: dict[str, Any] | None,
    member: str | None = None,
) -> Any:
    from harbor.models.trial.config import (
        AgentConfig,
        EnvironmentConfig,
        TaskConfig,
        TrialConfig,
        VerifierConfig,
    )
    from harbor.trial.trial import Trial
    from openenv.harbor.supervisor import get_supervisor

    trials_dir.mkdir(parents=True, exist_ok=True)
    config = TrialConfig(
        task=TaskConfig(path=task_dir),
        agent=(
            AgentConfig(
                name="openenv-team",
                import_path="openenv.harbor.swarm.agent:TeamAgent",
                kwargs={"run_id": run_id},
                override_timeout_sec=cfg.deadline_s + 300,
            )
            if member is None
            # a copy waits for its siblings' sandboxes to build before the episode starts
            else AgentConfig(
                name="openenv-team-member",
                import_path="openenv.harbor.swarm.agent:MemberAgent",
                kwargs={"run_id": run_id, "member": member},
                override_timeout_sec=cfg.deadline_s + COPY_STARTUP_S + 300,
            )
        ),
        environment=EnvironmentConfig(
            type=sandbox,
            delete=not keep_sandbox,
            force_build=force_build,
            **({"kwargs": environment_kwargs} if environment_kwargs else {}),
        ),
        verifier=VerifierConfig(),
        trial_name=trial_name,
        trials_dir=trials_dir,
    )
    trial = await Trial.create(config)
    get_supervisor().adopt(trial)
    return await trial.run()


COPY_STARTUP_S = (
    1800  # how long the copies of one team may take to build before the episode starts
)


async def _run_copies(
    task_dir: Path,
    sandbox: str,
    run_id: str,
    cfg: C.TeamConfig,
    base_name: str,
    trials_dir: Path,
    keep_sandbox: bool,
    force_build: bool,
    environment_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    """`sandbox: own`: one Harbor Trial per member, all at once. Each Trial's agent phase lends its sandbox
    to one shared `Team`; the program starts when every copy is up and each copy is graded on its own
    after the episode. Returns member -> Trial result (or the exception that ended it)."""
    spec = RUNS[run_id]
    instruction = (task_dir / "instruction.md").read_text()
    team = Team(
        cfg,
        instruction,
        runtime_factory=spec.runtime_factory,
        team_id=spec.team_id,
        task=spec.task,
        inputs=spec.inputs,
        on_member_created=spec.on_member_created,
    )
    spec.team = team
    owners = [n for n, r in cfg.initial_members() if cfg.roles[r].sandbox == "own"]
    spec.copies, spec.attached, spec.ended = (
        set(owners),
        asyncio.Event(),
        asyncio.Event(),
    )
    trials = {
        m: asyncio.ensure_future(
            _run_trial(
                task_dir,
                sandbox,
                run_id,
                cfg,
                f"{base_name}-{m}"[:60],
                trials_dir,
                keep_sandbox,
                force_build,
                environment_kwargs,
                member=m,
            )
        )
        for m in owners
    }
    up = asyncio.ensure_future(spec.attached.wait())
    await asyncio.wait(
        [up, *trials.values()],
        timeout=COPY_STARTUP_S,
        return_when=asyncio.FIRST_COMPLETED,
    )
    spec.copies_started = spec.attached.is_set()
    out: dict[str, Any] = {}
    try:
        if spec.copies_started:
            try:
                await run_team(team, spec.program)
            finally:
                await team.close()
        else:  # some copy never came up: no episode ran, so no copy's grade means anything
            up.cancel()
            await team.close()
    finally:
        spec.ended.set()  # every copy writes its logs and finishes its Trial
        for (
            m,
            task,
        ) in trials.items():  # awaited even when the program raised: no stray Trials
            try:
                out[m] = await task
            except Exception as exc:  # noqa: BLE001  reported per member, never raised
                out[m] = exc
    return out


def _verifier_rewards(
    trial_result: Any, findings: list[str], who: str = ""
) -> dict[str, float]:
    from openenv.harbor.rollout import _finite_reward

    verifier = getattr(trial_result, "verifier_result", None)
    raw = dict(getattr(verifier, "rewards", None) or {}) if verifier else {}
    out: dict[str, float] = {}
    for key, value in raw.items():
        try:
            out[key] = _finite_reward(key, value)
        except (TypeError, ValueError) as exc:
            findings.append(f"[WARN] {who}verifier key {key}={value!r} dropped ({exc})")
    return out


def _world_metrics(team: Team | None) -> dict[str, float]:
    """`metrics()` of each world, as `<world>/<key>`: numbers a reward term may use (an organisation's
    underhire count). Read after the episode, like the verifier's keys."""
    out: dict[str, float] = {}
    if team is None:
        return out
    for wname, mounted in team.hosts.mounted.items():
        fn = getattr(mounted.world, "metrics", None)
        if fn is None:
            continue
        for k, v in (fn() or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{wname}/{k}"] = float(v)
    return out


def _apply_copies(
    result: TeamRolloutResult, per_member: dict[str, Any], cfg: C.TeamConfig, spec: Any
) -> None:
    if not getattr(
        spec, "copies_started", True
    ):  # the program never ran: untouched copies
        result.ok, result.error = (
            False,
            f"not every copy started within {COPY_STARTUP_S}s; the team never ran",
        )
        return
    graded: dict[str, dict[str, float]] = {}
    problems: list[str] = []
    for m, tr in per_member.items():
        if isinstance(tr, Exception):
            problems.append(f"{m}: {type(tr).__name__}: {tr}")
            continue
        rewards = _verifier_rewards(tr, result.findings, f"{m}: ")
        if not rewards:
            info = getattr(tr, "exception_info", None)
            problems.append(
                f"{m}: "
                + (
                    str(getattr(info, "exception_message", ""))
                    or "the verifier wrote no reward"
                )
            )
            continue
        graded[m] = rewards
    if (
        problems
    ):  # an ungraded copy is an infrastructure failure: the team has no reward, never 0
        result.ok, result.error = (
            False,
            ("ungraded copies: " + "; ".join(problems))[:600],
        )
        return
    members = list(spec.team.members) if spec.team is not None else []
    _apply_verifier(
        result,
        None,
        cfg,
        members,
        rewards=aggregate_copies(cfg, graded),
        metrics=_world_metrics(spec.team),
    )


def _apply_verifier(
    result: TeamRolloutResult,
    trial_result: Any,
    cfg: C.TeamConfig,
    members: list[str],
    rewards: dict[str, float] | None = None,
    metrics: dict[str, float] | None = None,
) -> None:
    result.rewards.update(
        rewards
        if rewards is not None
        else _verifier_rewards(trial_result, result.findings)
    )
    for k, v in (metrics or {}).items():
        result.rewards.setdefault(k, v)
    info = getattr(trial_result, "exception_info", None)
    try:
        outcome = compute_outcome(cfg, result.rewards, members)
    except ValueError as exc:
        result.ok, result.error = False, str(exc)
        return
    result.reward, result.verifier_reward, result.reward_key = (
        outcome.reward,
        outcome.verifier_reward,
        outcome.reward_key,
    )
    result.credit, result.terms = outcome.credit, outcome.terms
    result.findings += outcome.findings
    if result.reward is None:
        result.ok = False
        result.error = (
            str(getattr(info, "exception_message", ""))
            or "the verifier wrote no reward"
        )[:600]
    elif info is not None:
        result.findings.append(
            "[WARN] trial raised after grading: "
            + str(getattr(info, "exception_message", ""))[:300]
        )
