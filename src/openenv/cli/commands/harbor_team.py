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

"""`openenv harbor team`: multi-agent teams on Harbor tasks (RFC 016).

openenv harbor team presets
openenv harbor team show lead-workers --set roles.worker.count=5
openenv harbor team check my_team.yaml
openenv harbor team rollout --task ./tasks/t1 --team lead-workers --llm-url $VLLM --sandbox docker
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Optional

import typer

team_app = typer.Typer(
    help="Multi-agent teams on Harbor tasks: presets, checks and team rollouts.",
    no_args_is_help=True,
)

TeamArg = Annotated[
    str,
    typer.Argument(
        help="Preset (lead-workers), a Python team (my_team.py:make_team or module:attr), or a YAML/Legion file."
    ),
]
SetOpt = Annotated[
    Optional[list[str]],
    typer.Option("--set", help="Override a key: roles.worker.count=5"),
]
AgentsOpt = Annotated[
    Optional[int], typer.Option("--agents", help="Size of the first role.")
]


def _load(team: str, overrides: list[str] | None, agents: int | None):
    from openenv.harbor.swarm.config import load_team, TeamConfigError

    try:
        return load_team(team, overrides=overrides or None, agents=agents)
    except TeamConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None


@team_app.command("presets")
def presets() -> None:
    """List the preset team shapes."""
    import inspect

    from openenv.harbor.swarm import config as C
    from openenv.harbor.swarm.config import load_team
    from openenv.harbor.swarm.presets import PRESETS

    for name, fn in PRESETS.items():
        cfg = load_team(name)
        roles = ", ".join(
            f"{r} x{s.count}"
            + ("" if s.train else " (frozen)")
            + (" (own sandbox)" if s.sandbox == "own" else "")
            for r, s in cfg.roles.items()
        )
        extra = " +spawn" if cfg.spawn else ""
        typer.echo(f"{name:<18} presets.{fn.__name__}{inspect.signature(fn)}")
        typer.echo(f"{'':<18} program {C.ref_name(cfg.program)}: {roles}{extra}")


@team_app.command("show")
def show(team: TeamArg, set_: SetOpt = None, agents: AgentsOpt = None) -> None:
    """Print a team as YAML (a preset, or a file with overrides applied)."""
    cfg = _load(team, set_, agents)
    for notice in cfg.notices:
        typer.echo(f"# note: {notice}")
    typer.echo(cfg.to_yaml(), nl=False)


@team_app.command("check")
def check(
    team: TeamArg,
    set_: SetOpt = None,
    agents: AgentsOpt = None,
    script: Annotated[
        Optional[Path],
        typer.Option(help="YAML: member or role -> list of runs of [tool, args]"),
    ] = None,
    instruction: Annotated[
        str, typer.Option(help="Task instruction to show members")
    ] = "(task instruction)",
) -> None:
    """Validate a team and run its program with scripted members (no model, no sandbox)."""
    import yaml
    from openenv.harbor.swarm.check import check_team

    cfg = _load(team, set_, agents)
    plan = None
    if script:
        raw = yaml.safe_load(script.read_text()) or {}
        plan = {
            k: [
                [tuple(step) if isinstance(step, list) else step for step in run]
                for run in runs
            ]
            for k, runs in raw.items()
        }
    report = asyncio.run(check_team(cfg, instruction=instruction, script=plan))
    typer.echo(report.render())


@team_app.command("rollout")
def rollout(
    task: Annotated[Path, typer.Option(help="Harbor task directory")],
    team: Annotated[
        str, typer.Option(help="Preset, my_team.py:make_team, module:attr, or YAML")
    ] = "team",
    set_: SetOpt = None,
    agents: AgentsOpt = None,
    llm_url: Annotated[
        str, typer.Option(help="OpenAI-compatible endpoint (vLLM for training)")
    ] = "",
    model: Annotated[str, typer.Option(help="Served model id")] = "",
    api_key: Annotated[
        Optional[str], typer.Option(envvar="OPENENV_LLM_API_KEY")
    ] = None,
    sandbox: Annotated[str, typer.Option(help="Harbor environment type")] = "docker",
    purpose: Annotated[str, typer.Option(help="eval, train or auto")] = "auto",
    capture_level: Annotated[
        str,
        typer.Option(
            help="tokens (vLLM, trainable) or text (hosted APIs such as the HF router: eval only)"
        ),
    ] = "tokens",
    temperature: Annotated[
        Optional[float], typer.Option(help="Training sampling temperature")
    ] = None,
    out: Annotated[
        Optional[Path], typer.Option(help="Write the full result as JSON")
    ] = None,
    keep_sandbox: bool = False,
    scripted_engine: Annotated[
        Optional[Path],
        typer.Option(
            help="Play a scripted engine instead of a model: YAML member -> list of [text, [[tool, args], ...]]"
        ),
    ] = None,
) -> None:
    """Run one team episode on one task and print the graded result."""
    import yaml
    from openenv.harbor.swarm.rollout import run_team_rollout

    cfg = _load(team, set_, agents)
    sampling = {"temperature": temperature} if temperature is not None else None
    capture = None
    if scripted_engine:
        from openenv.harbor.swarm.testing import (
            ENGINE_MODEL,
            ENGINE_URL,
            scripted_capture,
            ScriptedEngine,
            steps_policy,
        )

        raw = yaml.safe_load(scripted_engine.read_text()) or {}
        plan = {
            k: [(text, [tuple(c) for c in calls]) for text, calls in v]
            for k, v in raw.items()
        }
        capture = scripted_capture(ScriptedEngine(steps_policy(plan)))
        llm_url, model = ENGINE_URL, ENGINE_MODEL
    elif not llm_url:
        typer.echo(
            "--llm-url is required (or --scripted-engine for a dry run)", err=True
        )
        raise typer.Exit(2)
    try:
        result = asyncio.run(
            run_team_rollout(
                task,
                team=cfg,
                llm_url=llm_url,
                model=model,
                api_key=api_key,
                capture=capture,
                capture_level=capture_level,
                sandbox=sandbox,
                purpose=purpose,
                sampling=sampling,
                keep_sandbox=keep_sandbox,
            )
        )
    finally:
        if capture is not None:
            capture.stop()
    typer.echo(result.summary())
    for f in result.findings[:8]:
        typer.echo(f"  {f[:160]}")
    if out:
        out.write_text(result.model_dump_json(indent=1))
        typer.echo(f"wrote {out}")
    raise typer.Exit(0 if result.ok else 1)


def register(app: typer.Typer) -> None:
    app.add_typer(team_app, name="team")


__all__ = ["register", "team_app"]
