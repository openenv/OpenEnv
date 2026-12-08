"""`task.md` trials mock only the container boundary; parsing and grading are real."""

import io
import json
import shutil
import subprocess
import tarfile
from types import SimpleNamespace

import pytest
from conftest import FIXTURES
from openenv.validation import posttrain
from openenv.validation.runner import run_validation
from openenv.validation.types import CheckStatus, Level, Verdict

IMAGE = "sha256:" + "a" * 64
PINNED = "python@sha256:" + "b" * 64


@pytest.fixture
def task(tmp_path):
    root = tmp_path / "task"
    shutil.copytree(FIXTURES / "posttrain_task_valid", root)
    return root


@pytest.fixture
def boundary(monkeypatch):
    """A container boundary that scores each role from `state.rewards`."""
    state = SimpleNamespace(
        rewards={"nop": b"0\n", "oracle": b"1\n", "canary": b"0\n"},
        json_rewards={},
        oracle_exit=0,
        replay_exit=0,
        replay_reward=None,
        timeout_phase=None,
        build_error=None,
        cleanup_ok=True,
        setup_fails=False,
        mutate=None,
        calls=[],
        runners=[],
        removed_image=False,
    )

    class Trials:
        def __init__(self, run_id, resources, *args):
            self.run_id = run_id
            self.resources = resources
            self.tag = f"openenv-validation:{run_id}"
            self.image = None
            self.uploaded = {}
            state.runners.append(self)

        def preflight(self):
            return {"os": "linux"}

        def prepare(self, root, source_image, budget, log):
            log.write_bytes(b"build output\n")
            if state.build_error is not None:
                raise state.build_error
            self.image = IMAGE
            return IMAGE

        def start(self, role, network, workdir):
            state.calls.append(("start", role, network, workdir))
            return role + "-container", {"image_ref": IMAGE, "network_mode": network}

        def put(self, container, source, target):
            state.calls.append(("put", container, target))
            self.uploaded[(container, target)] = sorted(
                path.name for path in source.iterdir()
            )
            if target == "/oracle":
                self.uploaded[(container, "solve.sh")] = (
                    source / "solve.sh"
                ).read_bytes()

        def run(self, container, argv, *, log, timeout, user=None, cwd=None, env=None):
            role = container.removesuffix("-container")
            state.calls.append(("run", container, tuple(argv), user, cwd, env))
            if argv[0] == "sh" and "test.sh" not in argv[-1]:
                return 1 if state.setup_fails else 0
            phase = "oracle" if "solve.sh" in argv[-1] else "verifier"
            log.write_bytes(f"{phase} output\n".encode())
            if state.mutate == role:
                (state.task / "task.md").write_text("changed")
            if state.timeout_phase == (role, phase):
                return None
            if phase == "oracle":
                return (
                    state.replay_exit if role == "oracle-replay" else state.oracle_exit
                )
            return 0

        def get(self, container, path):
            role = container.removesuffix("-container")
            if role.startswith("canary"):
                role = "canary"
            if path.endswith("reward.json"):
                return state.json_rewards.get(role)
            if role == "oracle-replay" and state.replay_reward is not None:
                return state.replay_reward
            return state.rewards.get(role, state.rewards["oracle"])

        def remove(self, container):
            state.calls.append(("remove", container))
            return {"verified": state.cleanup_ok}

        def sweep(self):
            return {"verified": True, "removed": 0}

        def remove_image(self):
            state.removed_image = True

    class HFTrials(Trials):
        pass

    monkeypatch.setattr(posttrain, "DockerTrials", Trials)
    monkeypatch.setattr(posttrain, "HFSandboxTrials", HFTrials)
    return state


def results(report):
    return {result.check_id: result for result in report.results}


def validate(root, **kwargs):
    return run_validation(root, max_level=Level.SEMANTIC, **kwargs)


def test_valid_task_passes_every_measured_check(task, boundary, tmp_path):
    report = validate(task, artifacts_dir=tmp_path / "bundle")
    checks = results(report)
    for check_id in (
        "static.manifest",
        "runtime.startup",
        "runtime.reward_well_formed",
        "runtime.episode_determinism",
        "semantic.oracle_max",
        "semantic.floor_gap",
        "semantic.canary_floor",
    ):
        assert checks[check_id].status is CheckStatus.PASS, checks[check_id]
    assert report.verdict is Verdict.WARN
    assert checks["runtime.startup"].measured["roles"] == [
        "nop",
        "oracle",
        "oracle-replay",
        "canary-1",
    ]
    tag = checks["runtime.startup"].measured["retained_image_tag"]
    assert tag.startswith("openenv-validation:") and not boundary.removed_image
    assert checks["semantic.no_solution_leakage"].evidence == [
        "not implemented for the posttrain_task binding (posttrain-task-md-v1)"
    ]
    evidence = json.loads((tmp_path / "bundle/posttrain-evidence.json").read_text())
    assert [trial["role"] for trial in evidence["trials"]] == [
        "nop",
        "oracle",
        "oracle-replay",
        "canary-1",
    ]
    assert evidence["cleanup"]["verified"] and evidence["retained_image_tag"] == tag
    sums = (tmp_path / "bundle/SHA256SUMS").read_text()
    for name in (
        "posttrain-evidence.json",
        "posttrain-trials/build.log",
        "posttrain-trials/oracle/reward.txt",
        "posttrain-trials/oracle/oracle.log",
        "posttrain-trials/nop/verifier.log",
    ):
        assert f"  {name}\n" in sums


def test_trials_follow_the_benchflow_runtime_contract(task, boundary):
    validate(task)
    runner = boundary.runners[0]
    calls = [call for call in boundary.calls if call[1].startswith("oracle-container")]
    # The oracle runs before the tests reach the container.
    kinds = [(call[0], call[2] if call[0] == "put" else None) for call in calls]
    assert kinds.index(("put", "/oracle")) < kinds.index(("put", "/verifier"))
    oracle = next(
        call for call in calls if call[0] == "run" and "solve.sh" in call[2][-1]
    )
    assert oracle[2] == ("bash", "/oracle/solve.sh")
    assert oracle[5] == {"DEBIAN_FRONTEND": "noninteractive"}
    clear, test = [call for call in calls if call[0] == "run"][-2:]
    assert clear[2][-1].startswith("rm -rf /logs/verifier && mkdir -p /logs/verifier")
    assert "ln -s /verifier /tests" in clear[2][-1] and clear[3] == 0
    assert test[2] == (
        "sh",
        "-c",
        "chmod +x /verifier/test.sh && exec /verifier/test.sh",
    )
    assert (test[3], test[4], test[5]) == (0, "/verifier", {"TEST_DIR": "/verifier"})
    assert ("start", "nop", "no-network", None) in boundary.calls
    assert not any(
        call[0] == "put" and call[2] == "/oracle" and call[1] == "nop-container"
        for call in boundary.calls
    )
    canary = runner.uploaded[("canary-1-container", "solve.sh")]
    assert canary == (task / "validation/canaries/wrong-answer.sh").read_bytes()
    assert (
        runner.uploaded[("oracle-container", "solve.sh")]
        == (task / "oracle/solve.sh").read_bytes()
    )
    assert ("remove", "canary-1-container") in boundary.calls


def test_vacuous_verifier_fails_the_floor_gap(boundary):
    boundary.rewards["nop"] = b"1\n"
    report = validate(FIXTURES / "posttrain_task_vacuous_verifier")
    checks = results(report)
    assert checks["semantic.floor_gap"].status is CheckStatus.FAIL
    assert checks["semantic.oracle_max"].status is CheckStatus.PASS
    assert checks["semantic.canary_floor"].evidence == [
        "no canaries declared in validation/canaries/"
    ]
    assert report.verdict is Verdict.FAIL and boundary.removed_image


@pytest.mark.parametrize(
    "change,failed",
    [
        ({"rewards": {"nop": b"0", "oracle": b"0.5", "canary": b"0"}}, "oracle_max"),
        ({"oracle_exit": 2, "replay_exit": 2}, "oracle_max"),
        ({"rewards": {"nop": b"0", "oracle": b"1", "canary": b"1"}}, "canary_floor"),
        ({"rewards": {"nop": b"0.2", "oracle": b"1", "canary": b"0"}}, "floor_gap"),
    ],
)
def test_semantic_failures(task, boundary, change, failed):
    vars(boundary).update(change)
    checks = results(validate(task))
    assert checks[f"semantic.{failed}"].status is CheckStatus.FAIL
    assert checks["runtime.startup"].status is CheckStatus.PASS


def test_a_ninety_nine_percent_oracle_meets_the_tolerance(task, boundary):
    boundary.rewards["oracle"] = b"0.99"
    boundary.rewards["canary"] = b"0"
    checks = results(validate(task))
    assert checks["semantic.oracle_max"].status is CheckStatus.PASS
    assert checks["semantic.floor_gap"].status is CheckStatus.PASS


def test_replay_divergence_fails_determinism_and_skips_semantics(task, boundary):
    boundary.replay_reward = b"0.5"
    checks = results(validate(task))
    assert checks["runtime.episode_determinism"].status is CheckStatus.FAIL
    for check_id in ("semantic.oracle_max", "semantic.floor_gap"):
        assert checks[check_id].status is CheckStatus.SKIP
        assert "runtime.episode_determinism" in checks[check_id].evidence[0]


@pytest.mark.parametrize(
    "txt,json_reward,reason",
    [
        (b"one", None, "the verifier's reward output is not parseable"),
        (None, None, "the verifier wrote no reward to /logs/verifier"),
        (b"1.5", None, "the reward must be a finite, nonboolean number"),
        (b"nan", None, "the reward must be a finite, nonboolean number"),
        (None, b'{"reward": true}', "the reward must be a finite, nonboolean number"),
        (None, b"[1]", "the reward must be a finite, nonboolean number"),
        (b"1", b'{"reward": 0}', "reward.json and reward.txt disagree"),
        (None, b'{"reward": 0, "reward": 1}', "the verifier's reward output is not"),
    ],
)
def test_malformed_rewards(task, boundary, txt, json_reward, reason):
    boundary.rewards["nop"] = txt
    boundary.json_rewards["nop"] = json_reward
    report = validate(task)
    checks = results(report)
    assert checks["runtime.reward_well_formed"].status is CheckStatus.FAIL
    assert reason in checks["runtime.reward_well_formed"].evidence[0]
    assert checks["runtime.episode_determinism"].status is CheckStatus.SKIP
    assert report.verdict is Verdict.FAIL


def test_reward_json_details_beside_the_reward_are_kept(task, boundary):
    boundary.json_rewards["oracle"] = b'{"reward": 1.0, "passed": "3/3"}'
    assert results(validate(task))["runtime.reward_well_formed"].status is (
        CheckStatus.PASS
    )


@pytest.mark.parametrize(
    "phase,reason",
    [
        (("oracle", "oracle"), "oracle: solve.sh exceeded its 120-second budget"),
        (("nop", "verifier"), "nop: test.sh exceeded its 60-second budget"),
    ],
)
def test_phase_timeouts_fail_startup(task, boundary, phase, reason):
    boundary.timeout_phase = phase
    checks = results(validate(task))
    assert checks["runtime.startup"].status is CheckStatus.FAIL
    assert reason in checks["runtime.startup"].evidence[0]


@pytest.mark.parametrize(
    "error,status",
    [
        (posttrain.SubjectError("image build failed"), CheckStatus.FAIL),
        (subprocess.TimeoutExpired("docker", 1), CheckStatus.ERROR),
    ],
)
def test_build_failures(task, boundary, error, status):
    boundary.build_error = error
    checks = results(validate(task))
    assert checks["runtime.startup"].status is status
    assert checks["semantic.oracle_max"].status is CheckStatus.SKIP


def test_unverified_cleanup_is_an_error(task, boundary):
    boundary.cleanup_ok = False
    checks = results(validate(task))
    assert checks["runtime.startup"].status is CheckStatus.ERROR
    assert "CleanupNotVerified" in checks["runtime.startup"].evidence[0]
    assert boundary.removed_image


def test_failed_setup_is_an_error(task, boundary):
    boundary.setup_fails = True
    checks = results(validate(task))
    assert checks["runtime.startup"].status is CheckStatus.ERROR


def test_source_drift_invalidates_the_run(task, boundary):
    boundary.task = task
    boundary.mutate = "oracle"
    checks = results(validate(task))
    assert checks["runtime.startup"].status is CheckStatus.ERROR
    assert checks["semantic.oracle_max"].evidence == [
        "unmet dependency: unchanged task source"
    ]


def test_missing_oracle_fails_without_trials(task, boundary):
    shutil.rmtree(task / "oracle")
    checks = results(validate(task))
    assert checks["semantic.oracle_max"].status is CheckStatus.FAIL
    assert checks["runtime.startup"].evidence == ["task.md trials need oracle/solve.sh"]
    assert not boundary.calls


@pytest.mark.parametrize(
    "edit,reason",
    [
        (("agent:", "steps:\n  - name: one\nagent:"), "multi-step tasks"),
        (("cpus: 1", "docker_image: python:3.12"), "without a sha256 digest pin"),
        (("cpus: 1", "gpus: 1"), "GPU/TPU or external MCP requirements"),
        (("cpus: 1", "env:\n    MODE: fast"), "task environment variables"),
        (("cpus: 1", "env:\n    KEY: ${KEY}"), "external credential requirements"),
        (("timeout_sec: 120", "timeout_sec: 120\n  network_mode: public"), "differing"),
        (("cpus: 1", "setup_commands:\n    - command: x"), "setup command"),
        (("timeout_sec: 60", "timeout_sec: 60\n  service: db"), "separate verifier"),
    ],
)
def test_unsupported_shapes_skip_startup(task, boundary, edit, reason):
    text = (task / "task.md").read_text()
    (task / "task.md").write_text(text.replace(*edit, 1))
    report = validate(task)
    startup = results(report)["runtime.startup"]
    assert startup.status is CheckStatus.SKIP and reason in startup.evidence[0]
    assert report.verdict is Verdict.WARN and not boundary.calls


def test_compose_services_and_other_verifier_strategies_skip(task, boundary):
    (task / "environment/docker-compose.yaml").write_text("services: {}\n")
    startup = results(validate(task))["runtime.startup"]
    assert "task-authored Compose services" in startup.evidence[0]
    (task / "environment/docker-compose.yaml").unlink()
    document = task / "verifier/verifier.md"
    document.write_text(document.read_text().replace("./test.sh", "python3 x.py"))
    startup = results(validate(task))["runtime.startup"]
    assert "this profile runs test.sh" in startup.evidence[0]


def test_skip_build_and_static_failures_run_no_trials(task, boundary):
    startup = results(validate(task, skip_build=True))["runtime.startup"]
    assert startup.evidence == [
        "unsupported by posttrain-task-md-v1: image build skipped by --skip-build"
    ]
    report = validate(FIXTURES / "posttrain_task_bad_structure")
    assert results(report)["static.manifest"].status is CheckStatus.FAIL
    assert not boundary.calls


def test_hf_sandbox_needs_a_pinned_image(task, boundary):
    startup = results(validate(task, sandbox="hf-sandbox"))["runtime.startup"]
    assert "hf-sandbox tasks without sandbox.docker_image" in startup.evidence[0]
    shutil.rmtree(task / "environment")
    text = (task / "task.md").read_text()
    (task / "task.md").write_text(text.replace("cpus: 1", f"docker_image: {PINNED}"))
    report = validate(task, sandbox="hf-sandbox")
    assert results(report)["runtime.startup"].status is CheckStatus.PASS
    assert results(report)["runtime.startup"].measured["sandbox"] == "hf-sandbox"
    assert "retained_image_tag" not in results(report)["runtime.startup"].measured


def test_reward_parsing_reads_benchflow_precedence():
    assert posttrain._reward({"reward.txt": b" 0.25\n"}, 0, 1) == 0.25
    assert posttrain._reward({"reward.json": b'{"reward": 1}'}, 0, 1) == 1
    assert posttrain._reward({"reward.json": b'{"reward": -1}'}, -1, 1) == -1
    with pytest.raises(posttrain.SubjectError):
        posttrain._reward({"reward.json": b'{"score": 1}'}, 0, 1)


def _tar(name, data, kind=tarfile.REGTYPE):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        info = tarfile.TarInfo(name)
        info.type = kind
        info.size = len(data) if kind == tarfile.REGTYPE else 0
        archive.addfile(info, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "stream,expected",
    [
        (b"", None),
        (_tar("reward.txt", b"1\n"), b"1\n"),
        (_tar("reward.txt", b"", tarfile.SYMTYPE), posttrain.SubjectError),
        (_tar("reward.txt", b"1" * (2 * 1024 * 1024)), posttrain.SubjectError),
    ],
)
def test_docker_reward_reads_are_bounded_regular_files(monkeypatch, stream, expected):
    class Process:
        def __init__(self, *args, **kwargs):
            self.stdout = io.BytesIO(stream)

        def kill(self):
            pass

        def wait(self):
            pass

    monkeypatch.setattr(posttrain.subprocess, "Popen", Process)
    trials = posttrain.DockerTrials("run", None)
    if isinstance(expected, type):
        with pytest.raises(expected):
            trials.get("container", "/logs/verifier/reward.txt")
    else:
        assert trials.get("container", "/logs/verifier/reward.txt") == expected


def test_docker_containers_carry_the_declared_sandbox(monkeypatch):
    commands = []

    def docker(self, *args, timeout=30):
        commands.append(args)
        if args[0] == "inspect":
            return json.dumps(
                [
                    {
                        "Image": IMAGE,
                        "State": {"Running": True},
                        "HostConfig": {
                            "NetworkMode": "none",
                            "NanoCpus": 2_000_000_000,
                            "Memory": 512 * 1024 * 1024,
                        },
                    }
                ]
            )
        return "container-id"

    monkeypatch.setattr(posttrain.DockerTrials, "_docker", docker)
    resources = SimpleNamespace(cpu=2.0, memory_mb=512)
    trials = posttrain.DockerTrials("run", resources)
    trials.image = IMAGE
    container, configuration = trials.start("oracle", "no-network", "/app")
    assert container == "container-id" and configuration["network_mode"] == "none"
    run = commands[0]
    for flag in (
        "--label=org.openenv.validation.run=run",
        "--label=org.openenv.validation.role=oracle",
        "--cpus=2",
        "--memory=512m",
        "--memory-swap=512m",
        "--network=none",
        "--workdir=/app",
    ):
        assert flag in run
    assert run[-4:] == ("--entrypoint=sh", IMAGE, "-c", "sleep infinity")
