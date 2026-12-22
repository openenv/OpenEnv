"""
GSTR-3B environment implementation.

Each episode is one month of a generated business's invoices. The agent reads
them through tools and files GSTR-3B once. A deterministic solver computes the
correct return, and the reward is the weighted share of fields filed right.
"""

import logging
import random
import uuid
from dataclasses import asdict
from typing import Any, Optional

from fastmcp import FastMCP
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolAction
from openenv.core.env_server.types import Action, Observation

from ..models import AVAILABLE_TOOLS, DIFFICULTIES, GSTR3BState
from .gstr3b import (
    BLOCKED_CATEGORIES,
    ELIGIBLE_CATEGORIES,
    generate_task,
    grade,
    HOME_STATE,
    RCM_CATEGORIES,
    STATES,
    Task,
)

logger = logging.getLogger(__name__)

PAGE_SIZE = 10

INSTRUCTIONS = """You are filing GSTR-3B for {gstin} ({state}) for period {period}.
Use the tools to read every sale and purchase invoice and the electronic credit ledger balance
brought forward, then call submit_return once with:
outward_taxable_value, nil_exempt_value, outward_tax{{igst,cgst,sgst}}, rcm_tax{{igst,cgst,sgst}},
itc_available{{igst,cgst,sgst}}, blocked_itc, total_cash_payable (all in whole rupees).
itc_available is this period's eligible ITC only. Set off liability using this period's ITC plus
the ledger balance, as per Rule 88A, minimising cash outflow. Tax under reverse charge must be
paid in cash. You can only submit once."""


class GSTR3BEnvironment(MCPEnvironment):
    """
    Monthly GST return filing for RL training and evaluation.

    Args:
        difficulty: Default difficulty for resets that don't name one
        max_steps: Tool calls allowed before the episode ends unscored
    """

    def __init__(self, difficulty: str = "medium", max_steps: int = 100):
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {DIFFICULTIES}")
        mcp = FastMCP("gstr3b_env")
        self.difficulty = difficulty
        self.max_steps = max_steps
        self._rng = random.Random()
        self._task: Optional[Task] = None

        @mcp.tool
        def list_invoices(kind: str, page: int = 1) -> dict:
            """
            List invoice IDs of one kind, 10 per page.

            Args:
                kind: "sale" or "purchase"
                page: Page number, from 1
            """
            ids = [i.invoice_id for i in self._task.invoices if i.kind == kind]
            start = (page - 1) * PAGE_SIZE
            return {
                "invoice_ids": ids[start : start + PAGE_SIZE],
                "page": page,
                "total_pages": max(1, -(-len(ids) // PAGE_SIZE)),
            }

        @mcp.tool
        def get_invoice(invoice_id: str) -> dict:
            """
            Return the full details of one invoice.

            Args:
                invoice_id: An ID from list_invoices
            """
            for inv in self._task.invoices:
                if inv.invoice_id == invoice_id:
                    return asdict(inv)
            return {"error": f"invoice {invoice_id} not found"}

        @mcp.tool
        def get_credit_ledger() -> dict:
            """Return the electronic credit ledger balance brought forward into this period."""
            return {"opening_balance": dict(self._task.opening_credit)}

        @mcp.tool
        def describe_category(category: str) -> dict:
            """
            Describe a purchase category code.

            Args:
                category: The category field of a purchase invoice
            """
            for table in (ELIGIBLE_CATEGORIES, BLOCKED_CATEGORIES):
                if category in table:
                    return {"category": category, "description": table[category]}
            if category in RCM_CATEGORIES:
                return {
                    "category": category,
                    "description": RCM_CATEGORIES[category][0],
                }
            return {"error": f"unknown category {category}"}

        @mcp.tool
        def submit_return(gstr3b: dict) -> dict:
            """
            Submit the completed GSTR-3B. Ends the episode.

            Args:
                gstr3b: The return's fields, as described in the instructions
            """
            return {"status": "submitted"}

        super().__init__(mcp)
        self._state = GSTR3BState()
        self._final_observation: Optional[Observation] = None

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        difficulty: Optional[str] = None,
        **kwargs: Any,
    ) -> Observation:
        """
        Generate a new month to file.

        Args:
            seed: The same seed and difficulty always give the same month
            episode_id: Optional episode identifier (generated if omitted)
            difficulty: "easy", "medium" or "hard"; defaults to the server's
        """
        difficulty = difficulty or self.difficulty
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {DIFFICULTIES}")
        if seed is None:
            seed = self._rng.randrange(100_000)
        self._task = generate_task(seed, difficulty)
        self._state = GSTR3BState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            task_id=self._task.task_id,
            difficulty=difficulty,
            seed=seed,
        )
        self._final_observation = None
        return Observation(
            done=False,
            reward=0.0,
            metadata={
                "instructions": INSTRUCTIONS.format(
                    gstin=self._task.filer_gstin,
                    state=STATES[HOME_STATE],
                    period=self._task.period,
                ),
                "task_id": self._task.task_id,
                "available_tools": AVAILABLE_TOOLS.copy(),
            },
        )

    def _step_impl(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> Observation:
        """Only MCP actions are supported."""
        return Observation(
            done=False,
            reward=0.0,
            metadata={
                "error": f"Unknown action type: {type(action).__name__}. "
                "Use ListToolsAction or CallToolAction."
            },
        )

    def _before_step(self, action: Action) -> Optional[Observation]:
        """The ended or not-yet-started episode answers every step itself."""
        if self._final_observation is not None:
            return self._final_observation.model_copy(deep=True)
        if self._task is None:
            return Observation(
                done=False,
                reward=0.0,
                metadata={"error": "call reset() before step()"},
            )
        self._state.step_count += 1
        return None

    def _after_step(self, action: Action, obs: Observation) -> Observation:
        """Score a submission, or end the episode when the step budget runs out."""
        if isinstance(action, CallToolAction) and action.tool_name == "submit_return":
            submitted = action.arguments.get("gstr3b")
            result = grade(self._task, submitted if isinstance(submitted, dict) else {})
            return self._end(
                Observation(
                    done=True,
                    reward=result["reward"],
                    metadata={
                        **obs.metadata,
                        "passed": result["passed"],
                        "fields": result["fields"],
                    },
                )
            )
        if self._state.step_count >= self.max_steps:
            return self._end(
                Observation(
                    done=True,
                    reward=0.0,
                    metadata={
                        **obs.metadata,
                        "error": f"Max steps ({self.max_steps}) reached without submitting.",
                    },
                )
            )
        return obs

    def _end(self, observation: Observation) -> Observation:
        """Keep the terminal observation; later steps return it again."""
        self._final_observation = observation.model_copy(deep=True)
        return observation

    def step(
        self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any
    ) -> Observation:
        early = self._before_step(action)
        if early is not None:
            return early
        return self._after_step(
            action, super().step(action, timeout_s=timeout_s, **kwargs)
        )

    async def step_async(
        self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any
    ) -> Observation:
        """WebSocket path; same rules as step()."""
        early = self._before_step(action)
        if early is not None:
            return early
        return self._after_step(
            action, await super().step_async(action, timeout_s=timeout_s, **kwargs)
        )

    @property
    def state(self) -> GSTR3BState:
        return self._state
