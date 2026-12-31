"""
Tests for the GSTR-3B environment.

Run from the OpenEnv repo root:
    PYTHONPATH=src:envs uv run pytest tests/envs/test_gstr3b_environment.py -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from envs.gstr3b_env.models import AVAILABLE_TOOLS
from envs.gstr3b_env.server.gstr3b import Invoice, solve, Task
from envs.gstr3b_env.server.gstr3b_environment import GSTR3BEnvironment
from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction


def call(env, tool, **arguments):
    return env.step(CallToolAction(tool_name=tool, arguments=arguments))


def data(obs):
    return obs.result.structured_content


def read_month(env, task_id, period):
    """Rebuild the month from the tools alone, as an agent would see it."""
    invoices = []
    for kind in ("sale", "purchase"):
        page, pages = 1, 1
        while page <= pages:
            listing = data(call(env, "list_invoices", kind=kind, page=page))
            pages = listing["total_pages"]
            for invoice_id in listing["invoice_ids"]:
                invoices.append(
                    Invoice(**data(call(env, "get_invoice", invoice_id=invoice_id)))
                )
            page += 1
    ledger = data(call(env, "get_credit_ledger"))["opening_balance"]
    return Task(
        task_id=task_id,
        difficulty="",
        period=period,
        filer_gstin="",
        invoices=invoices,
        opening_credit=ledger,
    )


@pytest.fixture
def env():
    return GSTR3BEnvironment()


class TestReset:
    def test_same_seed_and_difficulty_give_the_same_month(self, env):
        first = env.reset(seed=11, difficulty="hard").metadata
        second = env.reset(seed=11, difficulty="hard").metadata
        assert first == second
        assert first["task_id"] == "gstr3b-hard-00011"
        assert env.state.difficulty == "hard"
        assert env.state.seed == 11

    def test_instructions_name_the_filer_and_period(self, env):
        meta = env.reset(seed=1, difficulty="easy").metadata
        assert "GSTR-3B" in meta["instructions"]
        assert "2026-09" in meta["instructions"]
        assert meta["available_tools"] == AVAILABLE_TOOLS

    def test_unknown_difficulty_is_refused(self, env):
        with pytest.raises(ValueError):
            env.reset(seed=1, difficulty="impossible")

    def test_tools_listed_match_the_declared_tools(self, env):
        env.reset(seed=1)
        assert [t.name for t in env.step(ListToolsAction()).tools] == AVAILABLE_TOOLS


class TestFiling:
    @pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
    def test_a_return_computed_from_the_tools_alone_scores_full_reward(
        self, env, difficulty
    ):
        meta = env.reset(seed=42, difficulty=difficulty).metadata
        month = read_month(env, meta["task_id"], "2026-09")
        obs = call(env, "submit_return", gstr3b=solve(month))
        assert obs.done is True
        assert obs.reward == 1.0
        assert obs.metadata["passed"] is True

    def test_an_empty_return_on_a_hard_month_scores_nothing(self, env):
        env.reset(seed=42, difficulty="hard")
        obs = call(env, "submit_return", gstr3b={})
        assert obs.done is True
        assert obs.reward == 0.0
        assert obs.metadata["passed"] is False

    def test_a_malformed_return_is_scored_not_crashed(self, env):
        env.reset(seed=42, difficulty="easy")
        obs = env.step(
            CallToolAction(tool_name="submit_return", arguments={"gstr3b": "oops"})
        )
        assert obs.done is True
        assert obs.reward == 0.0

    def test_steps_after_the_submission_return_the_final_observation(self, env):
        meta = env.reset(seed=5, difficulty="easy").metadata
        month = read_month(env, meta["task_id"], "2026-09")
        first = call(env, "submit_return", gstr3b=solve(month))
        steps = env.state.step_count
        again = call(env, "submit_return", gstr3b={})
        assert again.reward == first.reward == 1.0
        assert env.state.step_count == steps


class TestLimits:
    def test_the_step_budget_ends_the_episode_unscored(self):
        env = GSTR3BEnvironment(max_steps=2)
        env.reset(seed=1, difficulty="easy")
        assert call(env, "get_credit_ledger").done is False
        obs = call(env, "get_credit_ledger")
        assert obs.done is True
        assert obs.reward == 0.0
        assert "Max steps" in obs.metadata["error"]

    def test_a_step_before_reset_is_an_error_not_a_crash(self, env):
        obs = call(env, "get_credit_ledger")
        assert obs.done is False
        assert "reset" in obs.metadata["error"]

    def test_an_unknown_invoice_is_reported(self, env):
        env.reset(seed=1, difficulty="easy")
        assert "error" in data(call(env, "get_invoice", invoice_id="S-999"))
