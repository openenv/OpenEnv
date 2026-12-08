"""The `task.md` parser reads packages as BenchFlow 0.10.5 does, without running them."""

import shutil

import pytest
from conftest import FIXTURES
from openenv.validation.manifest import ManifestError
from openenv.validation.parsers.posttrain_md import (
    PostTrainTaskParser,
    read_posttrain_task,
)
from openenv.validation.signature import UnsupportedPackageError
from openenv.validation.types import SignatureKind

HEADER = """---
version: "1.0"
metadata:
  category: file-operations
agent:
  timeout_sec: 120
environment:
  cpus: 1
  memory_mb: 512
---

## prompt

Write the answer.
"""


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "task"
    shutil.copytree(FIXTURES / "posttrain_task_valid", root)
    return root


def write(root, header=HEADER, body=None):
    text = header if body is None else header.split("\n## prompt")[0] + body
    (root / "task.md").write_text(text)
    return root


def problems(root):
    with pytest.raises(ManifestError) as exc_info:
        PostTrainTaskParser().parse(root)
    return exc_info.value.errors


def test_valid_fixture_normalizes_to_the_profile_contract():
    manifest = PostTrainTaskParser().parse(FIXTURES / "posttrain_task_valid")
    assert manifest.manifest_schema_version == "2"
    assert manifest.name == "posttrain_task_valid"
    assert manifest.signature is SignatureKind.POSTTRAIN_TASK
    assert manifest.reward.range == (0.0, 1.0)
    assert manifest.reward.oracle_tolerance == 0.01
    assert manifest.reward.floor_margin == 0.9
    assert manifest.resources.model_dump() == {
        "cpu": 1.0,
        "memory_mb": 512,
        "disk_mb": 1024,
        "episode_timeout_s": 120.0,
        "gpus": 0,
        "gpu_types": [],
    }
    assert manifest.network.mode == "no-network"
    assert manifest.types.tags == ["file-io"]
    capabilities = manifest.capabilities
    assert capabilities.verifier.entry == "verifier/test.sh"
    assert capabilities.oracle.location == "oracle/solve.sh"
    assert capabilities.canaries == "validation/canaries"
    assert manifest.execution.model_dump() == {
        "kind": "posttrain_task",
        "agent_boundary": "process",
        "profile": "posttrain-task-md-v1",
        "requires_credentials": False,
    }
    task = read_posttrain_task(FIXTURES / "posttrain_task_valid")
    assert task.verifier_strategy == "./test.sh"
    assert task.instruction.startswith("Write the JSON object")


def test_structurally_bad_fixture_names_every_finding():
    assert problems(FIXTURES / "posttrain_task_bad_structure") == [
        "task.md has unknown key 'verifer'",
        "task.md has unknown key 'agent.timeout'",
        "task.md needs agent.timeout_sec: the oracle's time budget",
        "environment/Dockerfile must start with FROM (after any ARG)",
        "missing verifier/test.sh (or the legacy tests/test.sh)",
    ]


def test_current_spellings_and_defaults(package):
    write(
        package,
        "---\nschema_version: '1.3'\ntask:\n  name: org/answer\n  version: 2.1.0\n"
        "metadata:\n  tags: [a, b]\nagent:\n  timeout_sec: 900\nverifier:\n"
        "  timeout_sec: 1200\n  reward_range: [-1, 1]\nsandbox:\n  network_mode: public\n"
        "---\nWrite the answer.\n",
    )
    manifest = PostTrainTaskParser().parse(package)
    assert (manifest.name, manifest.version) == ("org/answer", "2.1.0")
    assert manifest.reward.range == (-1.0, 1.0)
    assert manifest.resources.episode_timeout_s == 1200
    assert (manifest.resources.cpu, manifest.resources.memory_mb) == (1.0, 2048)
    assert manifest.network.mode == "public"
    assert manifest.types.tags == ["a", "b"]
    assert read_posttrain_task(package).instruction == "Write the answer."


def test_legacy_solution_and_tests_folders(package):
    (package / "oracle").rename(package / "solution")
    (package / "verifier").rename(package / "tests")
    write(package, HEADER.replace("agent:", "solution:\n  timeout_sec: 30\nagent:"))
    manifest = PostTrainTaskParser().parse(package)
    assert manifest.capabilities.oracle.location == "solution/solve.sh"
    assert manifest.capabilities.verifier.entry == "tests/test.sh"


def test_name_and_image_shorthands(package):
    shutil.rmtree(package / "environment")
    image = "python@sha256:" + "a" * 64
    write(
        package, HEADER.replace("version:", f"name: answer\nimage: {image}\nversion:")
    )
    task = read_posttrain_task(package)
    assert task.table("task")["name"] == "answer"
    assert task.table("sandbox")["docker_image"] == image


def test_missing_oracle_is_a_valid_manifest(package):
    shutil.rmtree(package / "oracle")
    assert PostTrainTaskParser().parse(package).capabilities.oracle is None


def test_arg_may_precede_from(package):
    (package / "environment/Dockerfile").write_text(
        "# syntax=docker/dockerfile:1\nARG BASE=python:3.12-slim\nFROM ${BASE}\n"
    )
    PostTrainTaskParser().parse(package)


@pytest.mark.parametrize(
    "text,finding",
    [
        ("# Task\n", "task.md must start with YAML frontmatter (---)"),
        ("---\nversion: '1.0'\n", "task.md frontmatter is missing its closing ---"),
        ("---\n[unclosed\n---\n", "task.md frontmatter is not valid YAML at line 3"),
        ("---\n- a list\n---\n", "task.md frontmatter must be a mapping"),
    ],
)
def test_frontmatter_errors(package, text, finding):
    write(package, text)
    assert problems(package) == [finding]


@pytest.mark.parametrize(
    "old,new,finding",
    [
        ("environment:", "sandbox: {}\nenvironment:", "task.md declares both"),
        ('version: "1.0"', 'version: "3.0"', "task.md schema_version '3.0' must be"),
        ('version: "1.0"', "version: 1.0", "task.md schema_version 1.0 must be"),
        ("timeout_sec: 120", "timeout_sec: 0", "task.md agent.timeout_sec must be"),
        ("cpus: 1", "cpus: 1.5", "task.md sandbox.cpus must be an integer >= 1"),
        ("cpus: 1", "cpus: true", "task.md sandbox.cpus must be an integer >= 1"),
        ("cpus: 1", "network_mode: offline", "task.md sandbox.network_mode 'offline'"),
        (
            "cpus: 1",
            "allow_internet: false\n  network_mode: public",
            "task.md sandbox.allow_internet false contradicts",
        ),
        ("category: file-operations", "tags: []", "task.md needs metadata.tags"),
        ("category: file-operations", "tags: [1]", "task.md metadata.tags must be"),
        ("agent:", "profile: code-change\nagent:", "task.md profile: is an authoring"),
        ("agent:", "verifier: verifier/\nagent:", "task.md verifier: 'verifier/' is a"),
        ("agent:", "steps_typo: []\nagent:", "task.md has unknown key 'steps_typo'"),
        ("cpus: 1", "cpu: 1", "task.md has unknown key 'sandbox.cpu'"),
        (
            "agent:",
            "verifier:\n  reward_range: [0.2, 1]\nagent:",
            "task.md verifier.reward_range must be",
        ),
    ],
)
def test_header_findings(package, old, new, finding):
    write(package, HEADER.replace(old, new, 1))
    assert any(problem.startswith(finding) for problem in problems(package)), problems(
        package
    )


@pytest.mark.parametrize(
    "body,finding",
    [
        ("\n", "task.md prompt is empty"),
        ("\n## prompt\n\n", "task.md prompt is empty"),
        ("\n## prompt\nA\n## prompt\nB\n", "task.md has a duplicate ## prompt section"),
    ],
)
def test_prompt_findings(package, body, finding):
    write(package, body=body)
    assert finding in problems(package)


def test_layout_findings(package):
    (package / "environment/Dockerfile").unlink()
    (package / "verifier/test.sh").unlink()
    (package / "validation/canaries/notes.txt").write_text("not a canary\n")
    assert problems(package) == [
        "missing environment/Dockerfile (or name a prebuilt image in "
        "sandbox.docker_image)",
        "missing verifier/test.sh (or the legacy tests/test.sh)",
        "validation/canaries: the canaries directory may hold only regular *.sh files",
    ]


def test_allow_internet_false_and_denylist(package):
    write(package, HEADER.replace("cpus: 1", "network_mode: denylist"))
    with pytest.raises(ManifestError, match="denylist"):
        PostTrainTaskParser().parse(package)


def test_host_substitutions_require_credentials(package):
    write(
        package, HEADER.replace("cpus: 1", "env:\n    TOKEN: ${API_TOKEN}\n  cpus: 1")
    )
    assert PostTrainTaskParser().parse(package).execution.requires_credentials


@pytest.mark.parametrize(
    "header,body,category",
    [
        (HEADER.replace("agent:", "agents:\n  roles: {}\nagent:"), None, "multi-agent"),
        (HEADER, "\n## role:solver\nSolve it.\n", "multi-agent"),
        (HEADER.replace("agent:", "user:\n  model: m\nagent:"), None, "simulated-user"),
        (HEADER, "\n## prompt\nGo.\n## user-persona\nA user.\n", "simulated-user"),
        (
            HEADER.replace("agent:", "verifier:\n  type: llm-judge\nagent:"),
            None,
            "hosted-verifier",
        ),
    ],
)
def test_unsupported_categories(package, header, body, category):
    write(package, header, body)
    with pytest.raises(UnsupportedPackageError) as exc_info:
        PostTrainTaskParser().parse(package)
    assert exc_info.value.category == category


def test_judge_strategy_in_verifier_md_is_a_hosted_verifier(package):
    document = package / "verifier/verifier.md"
    document.write_text(document.read_text().replace("type: script", "type: llm-judge"))
    with pytest.raises(UnsupportedPackageError) as exc_info:
        read_posttrain_task(package)
    assert exc_info.value.category == "hosted-verifier"


@pytest.mark.parametrize(
    "old,new,strategy",
    [
        ("command: ./test.sh", "command: python3 grade.py", "verifier.md strategy"),
        (
            "reward_text: /logs/verifier/reward.txt",
            "reward_text: /tmp/reward.txt",
            "verifier.md reward outputs outside /logs/verifier",
        ),
    ],
)
def test_other_verifier_md_strategies_are_recorded(package, old, new, strategy):
    document = package / "verifier/verifier.md"
    document.write_text(document.read_text().replace(old, new))
    assert read_posttrain_task(package).verifier_strategy.startswith(strategy)


def test_broken_verifier_md_is_a_finding(package):
    (package / "verifier/verifier.md").write_text("no frontmatter\n")
    assert problems(package) == [
        "verifier/verifier.md: verifier.md must start with YAML frontmatter (---)"
    ]
