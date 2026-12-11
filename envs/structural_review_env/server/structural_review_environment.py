# SPDX-License-Identifier: BSD-3-Clause

"""Structural review environment.

The agent plays a structural engineer who checks a calculation before it is
signed: it reads the task, does arithmetic with the ``calculate`` tool and
submits its findings once with ``submit_review``. The submitted JSON answer
is scored against the task's answer key by ``ReviewRubric``.
"""

from __future__ import annotations

import logging
import random
import uuid
from typing import Any, Dict, Optional, Union

from fastmcp import FastMCP
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolAction
from openenv.core.env_server.types import Action, Observation

try:
    from ..models import AVAILABLE_TOOLS, StructuralReviewState
    from .calculator import CalculatorError, evaluate
    from .rubric import parse_answer, ReviewRubric
    from .tasks import answer_instructions, SOURCES, TaskBank
except ImportError as exc:
    if "relative import" not in str(exc) and "no known parent package" not in str(exc):
        raise
    from models import AVAILABLE_TOOLS, StructuralReviewState
    from server.calculator import CalculatorError, evaluate
    from server.rubric import parse_answer, ReviewRubric
    from server.tasks import answer_instructions, SOURCES, TaskBank

logger = logging.getLogger(__name__)


class StructuralReviewEnvironment(MCPEnvironment):
    """
    Review structural engineering calculations against an answer key.

    Args:
        max_steps (`int`, *optional*, defaults to `20`):
            Tool calls allowed per episode before it ends with reward 0.
        source (`str`, *optional*, defaults to `"mixed"`):
            Default task source: `expert`, `generated` or `mixed`.
            `reset(source=...)` overrides it for one episode.
    """

    def __init__(self, max_steps: int = 20, source: str = "mixed"):
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        mcp = FastMCP("structural_review_env")

        @mcp.tool
        def calculate(expression: str) -> str:
            """Evaluate an arithmetic expression, such as 0.33 * sqrt(30).

            Numbers, + - * / ** (or ^), parentheses, pi, e and the functions
            sqrt, abs, min, max, round, exp, log, log10, sin, cos, tan, asin,
            acos, atan, atan2, radians, degrees, hypot, floor and ceil. Returns
            the result, or a message starting with "Error".
            """
            try:
                return repr(evaluate(expression))
            except CalculatorError as exc:
                return f"Error: {exc}"

        @mcp.tool
        def submit_review(answer: Union[str, Dict[str, Any]]) -> str:
            """Submit the review once, as a JSON object with exactly the keys
            the task asks for. This ends the episode."""
            if parse_answer(answer) is None:
                return "Received, but the answer is not a JSON object and cannot be scored."
            return "Review received."

        super().__init__(mcp)
        self.bank = TaskBank()
        self.max_steps = max_steps
        self.source = source
        self._rng = random.Random()
        self._task: Dict[str, Any] = {}
        self._state = StructuralReviewState()
        self._final_observation: Optional[Observation] = None

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_id: Optional[str] = None,
        source: Optional[str] = None,
        flaw: Optional[str] = None,
        **kwargs: Any,
    ) -> Observation:
        """
        Start an episode on a new review task.

        Args:
            seed (`int`, *optional*):
                Reseed the task draw. The same seed gives the same task.
            episode_id (`str`, *optional*):
                Episode identifier, generated if omitted.
            task_id (`str`, *optional*):
                Run this expert task instead of drawing one.
            source (`str`, *optional*):
                `expert`, `generated` or `mixed` for this episode.
            flaw (`str`, *optional*):
                For generated tasks, the error planted in the submittal, one of
                `punching_shear.FLAWS`. Drawn at random if omitted.

        Returns:
            [`~openenv.core.env_server.types.Observation`]: The task, the keys
            of the expected answer and the tool names, in `metadata`.
        """
        if seed is not None:
            self._rng = random.Random(seed)
        if task_id is not None:
            task = self.bank.get(task_id)
        else:
            task = self.bank.sample(self._rng, source or self.source, flaw=flaw)

        self._task = task
        self.rubric = ReviewRubric(task["checks"])
        self._final_observation = None
        self._state = StructuralReviewState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            task_id=task["id"],
            family=task["family"],
            title=task["title"],
            submitted=False,
        )
        logger.info("Reset episode %s with task %s", self._state.episode_id, task["id"])
        return Observation(
            done=False,
            reward=0.0,
            metadata={
                "task_id": task["id"],
                "title": task["title"],
                "task": task["prompt"] + answer_instructions(task["answer_format"]),
                "answer_keys": list(task["answer_format"]),
                "available_tools": AVAILABLE_TOOLS.copy(),
                "step_count": 0,
            },
        )

    def _step_impl(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> Observation:
        """Reject non-MCP actions: this environment is driven by tools."""
        return Observation(
            done=False,
            reward=0.0,
            metadata={
                "error": f"Unknown action type: {type(action).__name__}. "
                "Use ListToolsAction or CallToolAction."
            },
        )

    def _finish(self, action: Action, observation: Observation) -> Observation:
        """Score a submitted review, or end the episode at the step limit."""
        if isinstance(action, CallToolAction) and action.tool_name == "submit_review":
            reward = self._apply_rubric(action, observation)
            self._state.submitted = True
            final = Observation(
                done=True,
                reward=reward,
                metadata={
                    **observation.metadata,
                    "task_id": self._task["id"],
                    "checks": self.rubric.results(),
                    "expert_notes": self._task["expert_notes"],
                },
            )
            logger.info("Episode %s scored %.3f", self._state.episode_id, reward)
            self._final_observation = final.model_copy(deep=True)
            return final
        if self._state.step_count >= self.max_steps:
            final = Observation(
                done=True,
                reward=0.0,
                metadata={
                    **observation.metadata,
                    "error": f"Max steps ({self.max_steps}) reached without a submitted review.",
                },
            )
            self._final_observation = final.model_copy(deep=True)
            return final
        return observation

    def _ended_or_not_started(self) -> Optional[Observation]:
        """The final observation again after the episode ends, or an error
        before the first reset (the stateless HTTP endpoint can step a fresh
        environment)."""
        if self._final_observation is not None:
            return self._final_observation.model_copy(deep=True)
        if not self._task:
            return Observation(
                done=False,
                reward=0.0,
                metadata={"error": "No task yet: call reset() before step()."},
            )
        return None

    def step(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> Observation:
        """Run a tool call; score the episode when the review is submitted."""
        early = self._ended_or_not_started()
        if early is not None:
            return early
        self._state.step_count += 1
        observation = super().step(action, timeout_s=timeout_s, **kwargs)
        return self._finish(action, observation)

    async def step_async(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> Observation:
        """Async variant used by the WebSocket handler; mirrors `step`."""
        early = self._ended_or_not_started()
        if early is not None:
            return early
        self._state.step_count += 1
        observation = await super().step_async(action, timeout_s=timeout_s, **kwargs)
        return self._finish(action, observation)

    @property
    def state(self) -> StructuralReviewState:
        """Current episode state."""
        return self._state
