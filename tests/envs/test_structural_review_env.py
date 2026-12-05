# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the structural review environment.

Run from the OpenEnv repo root:
    PYTHONPATH=src:envs python -m pytest tests/envs/test_structural_review_env.py -v
"""

import json
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from envs.structural_review_env.server import punching_shear as ps
from envs.structural_review_env.server.calculator import CalculatorError, evaluate
from envs.structural_review_env.server.rubric import (
    check_one,
    parse_answer,
    ReviewRubric,
)
from envs.structural_review_env.server.tasks import TaskBank
from openenv.core.env_server.mcp_types import CallToolAction


def perfect_answer(task):
    return {check["field"]: check["expected"] for check in task["checks"]}


def submit(answer):
    return CallToolAction(tool_name="submit_review", arguments={"answer": answer})


# ---------------------------------------------------------------------------
# Calculator
# ---------------------------------------------------------------------------


class TestCalculator:
    def test_arithmetic_and_functions(self):
        assert evaluate("0.33 * sqrt(30)") == pytest.approx(0.33 * math.sqrt(30))
        assert evaluate("2^3 + max(1, 4)") == 12
        assert evaluate("-(3 - 5) * pi") == pytest.approx(2 * math.pi)

    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('true')",
            "open('/etc/passwd')",
            "(1).__class__",
            "x + 1",
            "[1, 2]",
            "lambda: 1",
            "sqrt(x=4)",
        ],
    )
    def test_rejects_anything_but_arithmetic(self, expression):
        with pytest.raises(CalculatorError):
            evaluate(expression)

    @pytest.mark.parametrize(
        "expression", ["9 ** 9 ** 9", "1 / 0", "10.0 ** 200", "sqrt(-1)"]
    )
    def test_rejects_unbounded_or_invalid_results(self, expression):
        with pytest.raises(CalculatorError):
            evaluate(expression)

    def test_rejects_long_input(self):
        with pytest.raises(CalculatorError):
            evaluate("1+" * 300 + "1")


# ---------------------------------------------------------------------------
# Punching shear generator
# ---------------------------------------------------------------------------


class TestPunchingShear:
    def test_lambda_s_matches_eq_22_5_5_1_3(self):
        assert ps.lambda_s(200) == 1.0
        assert ps.lambda_s(250) == pytest.approx(1.0)
        assert ps.lambda_s(300) == pytest.approx(math.sqrt(2 / 2.2))

    def test_interior_key_matches_a_hand_calculation(self):
        params = {
            "location": "interior",
            "c1": 400,
            "c2": 400,
            "d": 300,
            "fc": 30,
            "vu_kn": 900,
            "msc_knm": 60.0,
        }
        key = ps._evaluate(params)
        bo = 2 * (700 + 700)
        ls = math.sqrt(2 / (1 + 0.004 * 300))
        vc = 0.33 * ls * math.sqrt(30)  # (a) governs: square column, alpha_s d / bo > 2
        b1 = b2 = 700
        gv = 1 - 1 / (1 + 2 / 3)
        jc = 300 * b1**3 / 6 + b1 * 300**3 / 6 + 300 * b2 * b1**2 / 2
        vu = 900e3 / (bo * 300) + gv * 60e6 * (b1 / 2) / jc
        assert key["bo_mm"] == bo
        assert key["governing_expression"] == "a"
        assert key["vc_MPa"] == pytest.approx(vc)
        assert key["vu_MPa"] == pytest.approx(vu)
        assert key["adequate"] == (vu <= 0.75 * vc)

    def test_edge_and_corner_perimeters(self):
        assert ps.critical_perimeter("edge", 400, 600, 200) == 2 * 500 + 800
        assert ps.critical_perimeter("corner", 400, 600, 200) == 500 + 700

    def test_same_seed_same_task(self):
        first = ps.generate_task(random.Random(3))
        second = ps.generate_task(random.Random(3))
        assert first == second

    @pytest.mark.parametrize("flaw", ps.FLAWS)
    def test_each_flaw_changes_the_submittal(self, flaw):
        for seed in range(20):
            task = ps.generate_task(random.Random(seed), flaw=flaw)
            params = task["params"]
            key, submitted = ps._evaluate(params), ps._evaluate(params, flaw)
            ratio = key["vu_MPa"] / key["phi_vc_MPa"]
            assert 0.70 <= ratio <= 0.94 or 1.06 <= ratio <= 1.30
            expected = {c["field"]: c["expected"] for c in task["checks"]}
            assert expected["submittal_correct"] is (flaw == "none")
            if flaw != "none":
                assert any(
                    abs(submitted[k] / key[k] - 1) > 0.03 for k in ("vc_MPa", "vu_MPa")
                )

    def test_some_flawed_submittals_pass_an_inadequate_slab(self):
        rng = random.Random(0)
        unsafe = 0
        for _ in range(200):
            task = ps.generate_task(rng)
            flaw = task["params"]["flaw"]
            if flaw == "none":
                continue
            key = ps._evaluate(task["params"])
            submitted = ps._evaluate(task["params"], flaw)
            unsafe += submitted["adequate"] and not key["adequate"]
        assert unsafe >= 30

    def test_inch_pound_expression_b_passes_the_vc_check(self):
        # The SI 0.17 of expression (b) is 2.4% above the exact conversion.
        params = {
            "location": "interior",
            "c1": 300,
            "c2": 1200,
            "d": 200,
            "fc": 30,
            "vu_kn": 500,
            "msc_knm": 0.0,
        }
        key = ps._evaluate(params)
        assert key["governing_expression"] == "b"
        mpa_per_psi = 0.006894757293168361
        vc_us = (2 + 4 / 4) * math.sqrt(30 / mpa_per_psi) * mpa_per_psi
        check = next(c for c in ps.build_checks(key, True) if c["field"] == "vc_MPa")
        assert check_one(check, {"vc_MPa": vc_us})[0]

    def test_prompt_shows_the_submitted_numbers(self):
        task = ps.generate_task(random.Random(1), flaw="omit_lambda_s")
        assert "lambda_s = 1.000" in task["prompt"]
        assert "ACI 318-19" in task["prompt"]


# ---------------------------------------------------------------------------
# Rubric
# ---------------------------------------------------------------------------


class TestRubric:
    def test_parse_answer_forms(self):
        assert parse_answer({"a": 1}) == {"a": 1}
        assert parse_answer('{"a": 1}') == {"a": 1}
        assert parse_answer("no json here") is None
        assert parse_answer("[1, 2]") is None

    def test_number_bool_and_choice_checks(self):
        assert check_one(
            {"field": "x", "type": "number", "expected": 10, "tol_rel": 0.02},
            {"x": "10.1"},
        )[0]
        assert not check_one(
            {"field": "x", "type": "number", "expected": 10, "tol_abs": 0.05},
            {"x": 10.1},
        )[0]
        assert check_one(
            {"field": "ok", "type": "bool", "expected": False}, {"ok": "false"}
        )[0]
        assert check_one(
            {"field": "g", "type": "choice", "expected": "c"}, {"g": " C "}
        )[0]

    @pytest.mark.parametrize("got", [1.0, 0, "inadequate", "", None, "maybe"])
    def test_bool_check_fails_a_non_answer(self, got):
        check = {"field": "ok", "type": "bool", "expected": False}
        assert not check_one(check, {"ok": got})[0]

    @pytest.mark.parametrize("got", [False, "false", " No "])
    def test_bool_check_reads_false_and_no(self, got):
        check = {"field": "ok", "type": "bool", "expected": False}
        assert check_one(check, {"ok": got})[0]

    def test_non_answer_verdict_scores_zero(self):
        task = ps.generate_task(random.Random(5), flaw="omit_lambda_s")
        answer = dict(perfect_answer(task), adequate="inadequate")
        assert ReviewRubric(task["checks"])(submit(answer), None) == 0.0

    def test_critical_check_gates_the_reward(self):
        task = ps.generate_task(random.Random(5))
        rubric = ReviewRubric(task["checks"])
        answer = perfect_answer(task)
        assert rubric(submit(answer), None) == 1.0
        wrong_verdict = dict(answer, adequate=not answer["adequate"])
        assert rubric(submit(wrong_verdict), None) == 0.0
        partial = dict(answer, bo_mm=1.0)
        assert rubric(submit(partial), None) == pytest.approx(7 / 8)
        assert [r["field"] for r in rubric.results() if not r["passed"]] == ["bo_mm"]


# ---------------------------------------------------------------------------
# Expert tasks
# ---------------------------------------------------------------------------


class TestExpertTasks:
    def test_bundled_tasks_are_well_formed(self):
        bank = TaskBank()
        assert len(bank.expert) == 26
        for task in bank.expert:
            fields = {check["field"] for check in task["checks"]}
            assert fields <= set(task["answer_format"]), task["id"]
            assert task["prompt"] and task["expert_notes"]
            rubric = ReviewRubric(task["checks"])
            assert rubric(submit(perfect_answer(task)), None) == 1.0, task["id"]

    def test_bool_findings_are_critical(self):
        task = TaskBank().get("str-lp-cantilever-uplift")
        critical = [c["field"] for c in task["checks"] if c.get("critical")]
        assert critical == ["holddown_needed_at_A"]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


@pytest.fixture
def env():
    from envs.structural_review_env.server.structural_review_environment import (
        StructuralReviewEnvironment,
    )

    environment = StructuralReviewEnvironment(max_steps=5)
    yield environment
    environment.close()


class TestEnvironment:
    def test_reset_is_seeded(self, env):
        first = env.reset(seed=11, source="generated").metadata["task"]
        second = env.reset(seed=11, source="generated").metadata["task"]
        assert first == second
        assert "submit_review" in first

    def test_calculate_tool(self, env):
        env.reset(seed=1, source="generated")
        obs = env.step(
            CallToolAction(tool_name="calculate", arguments={"expression": "2 ^ 10"})
        )
        assert not obs.done
        assert "1024" in str(obs.result)

    def test_submitting_the_key_earns_full_reward(self, env):
        env.reset(task_id="str-ld-llr-column")
        task = env.bank.get("str-ld-llr-column")
        obs = env.step(submit(json.dumps(perfect_answer(task))))
        assert obs.done
        assert obs.reward == 1.0
        assert all(check["passed"] for check in obs.metadata["checks"])
        assert env.state.submitted

    def test_episode_ends_after_submission(self, env):
        env.reset(seed=4, source="generated")
        final = env.step(submit({}))
        assert final.done and final.reward == 0.0
        again = env.step(
            CallToolAction(tool_name="calculate", arguments={"expression": "1"})
        )
        assert again.done and again.reward == final.reward

    def test_step_limit_ends_the_episode_unscored(self, env):
        env.reset(seed=2, source="generated")
        for _ in range(4):
            obs = env.step(
                CallToolAction(tool_name="calculate", arguments={"expression": "1+1"})
            )
            assert not obs.done
        obs = env.step(
            CallToolAction(tool_name="calculate", arguments={"expression": "1+1"})
        )
        assert obs.done and obs.reward == 0.0
        assert "Max steps" in obs.metadata["error"]

    def test_step_before_reset(self, env):
        obs = env.step(submit({}))
        assert not obs.done
        assert "reset" in obs.metadata["error"]

    def test_generated_flaw_can_be_requested(self, env):
        obs = env.reset(seed=8, source="generated", flaw="no_gamma_v")
        assert obs.metadata["task_id"].endswith("no_gamma_v")
        assert env.state.family == "punching_shear"
