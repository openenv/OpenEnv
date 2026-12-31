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

"""A team episode as a loop-owning OpenEnv session, so TRL's stock `HarnessAsyncGRPOTrainer` trains swarms.

    from functools import partial
    from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer
    from openenv.harbor.swarm import presets
    from openenv.harbor.swarm.session import TeamSessionFactory

    factory = partial(TeamSessionFactory, tasks="tasks/", team=presets.lead_workers, llm_url=VLLM, sandbox="docker")
    trainer = HarnessAsyncGRPOTrainer(model=..., args=..., train_dataset=TeamSessionFactory.dataset("tasks/"),
                                      harness_session_factory=factory)

The trainer calls `factory(sampling=...)` once, then per rollout `create(prompt)`, `wait_for_completion()`,
`fetch_training_trace()` and `verify()`. One session is one team: the trace holds every trained member's
turns, member by member (TRL starts a training row per member), and `verify()` is the team reward. Frozen
members (`train: false`) never appear in the trace. `credit` and the full result stay on `session.result`
for loops that weight members (see `trl.py`).

The factory is passed to TRL's rollout worker, so it must pickle: give `team` as a preset function, a
module-level function, or a name, not a lambda.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
from pathlib import Path
from typing import Any

from openenv.core.harness import (
    Message,
    ResourceSession,
    ResourceSessionFactory,
    ToolResult,
    VerifyResult,
)
from openenv.core.harness.training import TrainingTrace

from .models import TeamRolloutResult

logger = logging.getLogger(__name__)


def instruction_id(text: str) -> str:
    return hashlib.sha1(text.strip().encode()).hexdigest()


def task_dirs(tasks: str | Path | list[str | Path]) -> list[Path]:
    """A directory of Harbor task directories (or a list of them)."""
    if isinstance(tasks, (list, tuple)):
        return [Path(t) for t in tasks]
    root = Path(tasks)
    if (root / "task.toml").exists():
        return [root]
    return sorted(p.parent for p in root.glob("*/task.toml"))


def team_trace(result: TeamRolloutResult) -> TrainingTrace:
    """Every trained member's turns, member by member, with member-scoped node ids."""
    from openenv.harbor.contract import to_trace_entries
    from openenv.harbor.models import HarborRolloutResult

    entries: list[dict[str, Any]] = []
    for m in result.trainable_members:
        shell = HarborRolloutResult(
            task_id=result.task_id,
            rollout_type=m.rollout_type,
            turns=m.turns,
            findings=m.findings,
        )
        for e in to_trace_entries(shell):
            e["metadata"] = {
                **e["metadata"],
                "node_id": f"{m.name}/{e['metadata']['node_id']}",
                "member": m.name,
                "role": m.role,
                "team_id": result.team_id,
            }
            entries.append(e)
    return TrainingTrace.from_entries(entries)


class TeamSession(ResourceSession):
    """One team rollout. Created idle; `wait_for_completion` runs it."""

    def __init__(
        self,
        factory: "TeamSessionFactory",
        task_dir: Path,
        instruction: str,
        episode_id: str | None,
    ):
        self._f = factory
        self._task_dir = task_dir
        self._instruction = instruction
        self._episode_id = episode_id
        self.result: TeamRolloutResult | None = None

    def initial_messages(self) -> list[Message]:
        return [{"role": "user", "content": self._instruction}]

    def list_tools(self) -> list:
        return []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(
            error="a team session owns its own loop; it exposes no tools to the trainer"
        )

    def wait_for_completion(self, timeout_s: float | None = None) -> int:
        from .rollout import run_team_rollout

        f = self._f
        self.result = asyncio.run(
            run_team_rollout(
                self._task_dir,
                team=f.team,
                overrides=f.overrides,
                sandbox=f.sandbox,
                llm_url=f.llm_url,
                model=f.model,
                api_key=f.api_key,
                capture=f.capture(),
                purpose=f.purpose,
                sampling=f.sampling,
                trials_dir=f.trials_dir,
                environment_kwargs=f.environment_kwargs,
                team_id=self._episode_id,
            )
        )
        if not self.result.ok:
            logger.warning(
                "team rollout %s failed: %s", self.result.team_id, self.result.error
            )
        f.log(self.result)
        return 0 if self.result.ok else 1

    def fetch_training_trace(self) -> TrainingTrace:
        if self.result is None or not self.result.ok:
            raise ValueError(
                f"no trainable team rollout: {self.result.error if self.result else 'not run'}"
            )
        return team_trace(self.result)

    def fetch_proxy_trace(self) -> list[dict[str, Any]]:
        return self.fetch_training_trace().to_trace_entries()

    def verify(
        self, transcript: list[Message], final_state: Any | None = None
    ) -> VerifyResult:
        if self.result is None:
            return VerifyResult(env_reward=None, done=True)
        r = self.result
        return VerifyResult(
            env_reward=r.reward if r.ok else None,  # an ungraded team has no reward
            done=True,
            metrics={
                "credit": dict(r.credit),
                "rewards": dict(r.rewards),
                "timed_out": r.timed_out,
                "members": len(r.members),
            },
        )

    def close(self) -> None:
        return None


class TeamSessionFactory(ResourceSessionFactory[TeamSession]):
    """Team sessions over a set of Harbor tasks. One capture proxy serves every team this factory starts."""

    def __init__(
        self,
        *,
        tasks: str | Path | list,
        team: Any = "team",
        overrides: list[str] | None = None,
        llm_url: str,
        model: str = "",
        api_key: str | None = None,
        sandbox: str = "docker",
        purpose: str = "train",
        sampling: dict[str, Any] | None = None,
        trials_dir: str | None = None,
        environment_kwargs: dict[str, Any] | None = None,
        capture_port: int = 0,
        capture_server: Any = None,
        log_path: str | None = None,
    ) -> None:
        from .config import load_team

        self.team = load_team(
            team, overrides=overrides
        )  # validated once, before any rollout
        self.overrides = None
        self.dirs = task_dirs(tasks)
        if not self.dirs:
            raise ValueError(f"no Harbor tasks under {tasks}")
        self.by_instruction = {
            instruction_id((d / "instruction.md").read_text()): d for d in self.dirs
        }
        self.llm_url, self.model, self.api_key = llm_url, model, api_key
        self.sandbox, self.purpose, self.sampling = sandbox, purpose, sampling
        self.trials_dir, self.environment_kwargs = trials_dir, environment_kwargs
        self._capture_port = capture_port
        self._capture: Any = capture_server  # a started CaptureServer to share (tests); else one is started lazily
        self.log_path = (
            log_path  # one JSON line per team episode (reward, members, credit, timing)
        )
        self._lock = threading.Lock()

    @staticmethod
    def dataset(tasks: str | Path | list, repeat: int = 1) -> Any:
        """Rows for TRL: one prompt per task, the task's instruction (it is how a session finds its task)."""
        from datasets import Dataset

        rows = [
            {
                "prompt": [
                    {"role": "user", "content": (d / "instruction.md").read_text()}
                ]
            }
            for d in task_dirs(tasks)
        ] * repeat
        return Dataset.from_list(rows)

    def capture(self) -> Any:
        with self._lock:
            if self._capture is None:
                from openenv.core.harness.capture import CaptureServer

                from .rollout import _free_port

                self._capture = CaptureServer(
                    llm_url=self.llm_url,
                    model=self.model,
                    port=self._capture_port or _free_port(),
                    api_key=self.api_key,
                )
                self._capture.start()
            return self._capture

    def log(self, r: TeamRolloutResult) -> None:
        if not self.log_path:
            return
        import json

        row = {
            "team_id": r.team_id,
            "task": r.task_id,
            "ok": r.ok,
            "reward": r.reward,
            "rewards": r.rewards,
            "credit": r.credit,
            "timed_out": r.timed_out,
            "wall_s": r.wall_s,
            "error": r.error,
            "members": [
                {
                    "name": m.name,
                    "role": m.role,
                    "parent": m.parent,
                    "train": m.train,
                    "turns": m.n_turns,
                    "tool_calls": m.tool_calls,
                    "trainable_tokens": m.n_trainable_tokens,
                    "stops": [x.stop for x in m.runs],
                }
                for m in r.members
            ],
        }
        with self._lock:
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    def create(
        self, task: Any, seed: int | None = None, episode_id: str | None = None
    ) -> TeamSession:
        text = (
            task
            if isinstance(task, str)
            else (task[-1]["content"] if isinstance(task, list) else str(task))
        )
        task_dir = self.by_instruction.get(instruction_id(text))
        if task_dir is None:
            raise KeyError(
                "prompt matches no task instruction (build the dataset with TeamSessionFactory.dataset)"
            )
        return TeamSession(self, task_dir, text, episode_id)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.stop()
            self._capture = None

    def __getstate__(self) -> dict[str, Any]:  # pickles without its live proxy or lock
        state = dict(self.__dict__)
        state["_capture"], state["_lock"] = None, None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()
