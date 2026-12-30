"""The three `task.md` fixtures, graded by real trials on the local Docker daemon."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from openenv.validation.runner import run_validation
from openenv.validation.types import Level, Verdict

pytestmark = pytest.mark.docker

FIXTURES = Path(__file__).parents[2] / "fixtures/validation"


@pytest.fixture(autouse=True)
def docker():
    try:
        subprocess.run(["docker", "info"], capture_output=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        if os.environ.get("OPENENV_REQUIRE_DOCKER") == "1":
            pytest.fail("Required task.md trials need a Docker daemon")
        pytest.skip("task.md trials need a Docker daemon")


def statuses(report):
    return {result.check_id: result.status.value for result in report.results}


@pytest.mark.parametrize(
    "fixture,verdict,expected",
    [
        (
            "posttrain_task_valid",
            Verdict.WARN,
            {
                "runtime.startup": "pass",
                "runtime.reward_well_formed": "pass",
                "runtime.episode_determinism": "pass",
                "semantic.oracle_max": "pass",
                "semantic.floor_gap": "pass",
                "semantic.canary_floor": "pass",
            },
        ),
        (
            "posttrain_task_vacuous_verifier",
            Verdict.FAIL,
            {
                "runtime.startup": "pass",
                "semantic.oracle_max": "pass",
                "semantic.floor_gap": "fail",
            },
        ),
        (
            "posttrain_task_bad_structure",
            Verdict.FAIL,
            {"static.manifest": "fail", "runtime.startup": "skip"},
        ),
    ],
    ids=["valid", "vacuous_verifier", "bad_structure"],
)
def test_task_md_fixture_grades_as_designed(tmp_path, fixture, verdict, expected):
    task = tmp_path / fixture
    shutil.copytree(FIXTURES / fixture, task)
    report = run_validation(
        task, max_level=Level.SEMANTIC, artifacts_dir=tmp_path / "bundle"
    )
    observed = statuses(report)
    assert {check: observed[check] for check in expected} == expected
    assert report.verdict is verdict
    startup = next(r for r in report.results if r.check_id == "runtime.startup")
    tag = startup.measured.get("retained_image_tag")
    try:
        if observed["runtime.startup"] == "pass":
            evidence = json.loads(
                (tmp_path / "bundle/posttrain-evidence.json").read_text()
            )
            assert evidence["cleanup"]["verified"]
            run_id = evidence["run_id"]
            left = subprocess.run(
                [
                    "docker",
                    "ps",
                    "--all",
                    "--quiet",
                    "--filter",
                    f"label=org.openenv.validation.run={run_id}",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            assert not left.stdout.strip(), "task.md validation leaked a container"
            # A FAIL removes the run-owned tag; a passing run keeps it.
            assert (tag is not None) is (verdict is not Verdict.FAIL)
    finally:
        if tag is not None:
            subprocess.run(
                ["docker", "image", "rm", "--no-prune", tag],
                capture_output=True,
                timeout=60,
            )
