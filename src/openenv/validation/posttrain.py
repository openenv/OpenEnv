"""One-shot execution of PostTrain/BenchFlow `task.md` packages, graded through RFC 008.

Every trial is a fresh container from one immutable image: a do-nothing trial, the
oracle, an oracle replay and one trial per canary. A trial follows BenchFlow 0.10.5's
runtime contract. The oracle folder is uploaded to `/oracle` and `solve.sh` runs;
then `/logs/verifier` is cleared, the verifier folder is uploaded to `/verifier` and
`test.sh` writes `/logs/verifier/reward.txt` or `reward.json`. On local Docker the
image is built from `environment/` or pulled by digest. On `hf-sandbox` each trial
is a Hugging Face Job started from the task's digest-pinned image.
"""

import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

from .graders import GraderRegistry
from .graders.semantic import CanaryFloorGrader, FloorGapGrader, OracleMaxGrader
from .parsers.harbor_toml import _unique_object, canary_scripts
from .parsers.posttrain_md import POSTTRAIN_PROFILE, read_posttrain_task
from .policy import apply_policy
from .report import CheckResult, ValidationReportV2
from .runtime.artifacts import write_runtime_bundle
from .runtime.contracts import OracleEvidence
from .runtime.json_values import dumps
from .runtime.scheduler import execute_graders
from .types import CheckStatus, Lane, Level

_PINNED_IMAGE = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}\Z")
_MAX_REWARD_BYTES = 1024 * 1024
_MAX_LOG_BYTES = 64 * 1024
_SETUP_TIMEOUT_S = 60
_TERMINAL_STAGES = {"COMPLETED", "CANCELED", "ERROR", "DELETED"}
_RUN_LABEL = "org.openenv.validation.run"
# Checks this binding measures; every other local check is a named SKIP.
_IMPLEMENTED = {
    "runtime.startup",
    "runtime.reward_well_formed",
    "runtime.episode_determinism",
    "semantic.oracle_max",
    "semantic.floor_gap",
    "semantic.canary_floor",
}


class TrialError(ValueError):
    """A credential-safe diagnostic about the trials, written by the validator."""


class SubjectError(TrialError):
    """The task failed: its image build, a phase budget or its reward output."""


def _tail(path):
    with open(path, "rb") as stream:
        stream.seek(max(0, stream.seek(0, 2) - _MAX_LOG_BYTES))
        return stream.read()


class DockerTrials:
    """Run-owned containers on the local Docker daemon, driven by the `docker` CLI."""

    def __init__(self, run_id, resources):
        self.run_id = run_id
        self.resources = resources
        self.tag = f"openenv-validation:{run_id}"
        self.image = None
        self._tagged = False

    def _docker(self, *args, timeout=30):
        result = subprocess.run(
            ["docker", *args], capture_output=True, timeout=timeout, check=True
        )
        return result.stdout.decode().strip()

    def preflight(self):
        info = json.loads(self._docker("info", "--format", "{{json .}}"))
        if info["OSType"] != "linux":
            raise TrialError("task.md trials need a Linux Docker daemon")
        return {
            "os": info["OSType"],
            "daemon_id": info["ID"],
            "server_version": info["ServerVersion"],
        }

    def prepare(self, root, source_image, budget, log):
        """Build `environment/`, or pull the pinned image, and tag it run-owned."""
        if source_image:
            command = ["docker", "pull", source_image]
        else:
            command = ["docker", "build", "--tag", self.tag, str(root / "environment")]
        with open(log, "wb") as output:
            try:
                status = subprocess.run(
                    command, stdout=output, stderr=subprocess.STDOUT, timeout=budget
                ).returncode
            except subprocess.TimeoutExpired:
                raise SubjectError(
                    f"image build exceeded its {budget:g}-second budget"
                ) from None
        if status != 0:
            raise SubjectError("image build or pull failed")
        self.image = self._docker(
            "image", "inspect", "--format", "{{.Id}}", source_image or self.tag
        )
        if source_image:
            self._docker("image", "tag", self.image, self.tag)
        self._tagged = True
        return self.image

    def start(self, role, network, workdir):
        container = self._docker(
            "run",
            "--detach",
            f"--name=openenv-validation-{self.run_id}-{role}",
            f"--label={_RUN_LABEL}={self.run_id}",
            f"--label=org.openenv.validation.role={role}",
            f"--cpus={self.resources.cpu:g}",
            f"--memory={self.resources.memory_mb}m",
            f"--memory-swap={self.resources.memory_mb}m",
            *(["--network=none"] if network == "no-network" else []),
            *([f"--workdir={workdir}"] if workdir else []),
            "--entrypoint=sh",
            self.image,
            "-c",
            "sleep infinity",
        )
        item = json.loads(self._docker("inspect", container))[0]
        if item["Image"] != self.image or not item["State"]["Running"]:
            raise TrialError("the container is not running the validated image")
        host = item["HostConfig"]
        return container, {
            "image_ref": item["Image"],
            "network_mode": host["NetworkMode"],
            "nano_cpus": host["NanoCpus"],
            "memory": host["Memory"],
        }

    def put(self, container, source, target):
        self._docker("cp", f"{source}/.", f"{container}:{target}", timeout=300)

    def run(self, container, argv, *, log, timeout, user=None, cwd=None, env=None):
        command = [
            "docker",
            "exec",
            *([f"--user={user}"] if user is not None else []),
            *([f"--workdir={cwd}"] if cwd else []),
            *(f"--env={key}={value}" for key, value in (env or {}).items()),
            container,
            *argv,
        ]
        with open(log, "ab") as output:
            try:
                return subprocess.run(
                    command, stdout=output, stderr=subprocess.STDOUT, timeout=timeout
                ).returncode
            except subprocess.TimeoutExpired:
                return None

    def get(self, container, path):
        # `docker cp` reads the file on the host side, as a one-member tar stream.
        process = subprocess.Popen(
            ["docker", "cp", f"{container}:{path}", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        try:
            raw = process.stdout.read(_MAX_REWARD_BYTES + 64 * 1024)
            extra = process.stdout.read(1)
        finally:
            process.kill()
            process.wait()
        if not raw:
            return None
        if extra:
            raise SubjectError("reward output exceeded its size bound")
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            members = archive.getmembers()
            if len(members) != 1 or not members[0].isfile():
                raise SubjectError("reward output must be one regular file")
            return archive.extractfile(members[0]).read()

    def remove(self, container):
        self._docker("rm", "--force", "--volumes", container)
        left = self._docker("ps", "--all", "--quiet", "--filter", f"id={container}")
        return {"verified": not left}

    def sweep(self):
        """Remove any container left with this run's label, such as a failed start."""
        label = f"label={_RUN_LABEL}={self.run_id}"
        left = self._docker("ps", "--all", "--quiet", "--filter", label).split()
        if left:
            self._docker("rm", "--force", "--volumes", *left)
        remaining = self._docker("ps", "--all", "--quiet", "--filter", label)
        return {"verified": not remaining, "removed": len(left)}

    def remove_image(self):
        if self._tagged:
            self._docker("image", "rm", "--no-prune", self.tag)
            self._tagged = False


class HFSandboxTrials:
    """
    One Hugging Face Job per trial, started from the task's digest-pinned image.

    The image identity is the digest requested from HF Jobs and read back from the
    job; no digest is measured inside the sandbox.
    """

    def __init__(self, run_id, resources, flavor, namespace):
        self.run_id = run_id
        self.resources = resources
        self.flavor = flavor
        self.namespace = namespace
        self.image = None
        self._sandboxes = {}
        self._api = None

    def preflight(self):
        from huggingface_hub import HfApi

        self._api = HfApi()
        if self.namespace is None:
            self.namespace = self._api.whoami()["name"]
        hardware = {item.name: item for item in self._api.list_jobs_hardware()}
        if self.flavor not in hardware:
            raise TrialError(f"unknown HF Jobs flavor {self.flavor}")
        item = hardware[self.flavor]
        # The Hub lists specs as "2 vCPU", "16 GB" and "50 GB".
        cpu, memory_gb, disk_gb = (
            int(spec.split()[0])
            for spec in (item.cpu, item.ram, item.ephemeral_storage)
        )
        if (
            cpu < self.resources.cpu
            or memory_gb * 1024 < self.resources.memory_mb
            or disk_gb * 1024 < self.resources.disk_mb
        ):
            raise TrialError(
                f"HF Jobs flavor {self.flavor} is smaller than the task's sandbox"
            )
        return {"flavor": self.flavor, "namespace": self.namespace}

    def prepare(self, root, source_image, budget, log):
        self.image = source_image
        return source_image

    def start(self, role, network, workdir):
        from huggingface_hub import Sandbox

        sandbox = Sandbox.create(
            image=self.image,
            flavor=self.flavor,
            namespace=self.namespace,
            labels={
                "openenv-validation-run": self.run_id,
                "openenv-validation-role": role,
                # A name derived from a digest-pinned image can exceed the Hub's limit.
                "name": f"openenv-validation-{self.run_id}-{role}",
            },
            network="none" if network == "no-network" else None,
            start_timeout=540,
        )
        self._sandboxes[sandbox.id] = sandbox
        job = self._api.inspect_job(job_id=sandbox.id, namespace=self.namespace)
        if job.docker_image != self.image or job.status.stage != "RUNNING":
            raise TrialError("the HF Sandbox job is not running the pinned image")
        if workdir:
            sandbox.files.mkdir(workdir)
        return sandbox.id, {
            "image_ref": job.docker_image,
            "network_mode": network,
            "flavor": job.flavor,
        }

    def put(self, container, source, target):
        files = self._sandboxes[container].files
        for path in sorted(Path(source).rglob("*")):
            if path.is_file():
                files.upload(path, f"{target}/{path.relative_to(source).as_posix()}")

    def run(self, container, argv, *, log, timeout, user=None, cwd=None, env=None):
        result = self._sandboxes[container].run(
            argv, env=env, cwd=cwd, timeout=timeout, check=False
        )
        with open(log, "ab") as output:
            output.write((result.stdout + result.stderr).encode())
        return None if result.timed_out else result.exit_code

    def get(self, container, path):
        files = self._sandboxes[container].files
        if not files.exists(path):
            return None
        entry = files.stat(path)
        if entry.type != "file" or entry.size > _MAX_REWARD_BYTES:
            raise SubjectError("reward output must be one bounded regular file")
        return files.read(path)

    def _wait(self, job_ids):
        deadline = time.monotonic() + 60
        while True:
            stages = {
                job_id: self._api.inspect_job(
                    job_id=job_id, namespace=self.namespace
                ).status.stage
                for job_id in job_ids
            }
            done = all(stage in _TERMINAL_STAGES for stage in stages.values())
            if done or time.monotonic() > deadline:
                return {"verified": done, "stages": stages}
            time.sleep(2)

    def remove(self, container):
        self._sandboxes[container].kill()
        return self._wait([container])

    def sweep(self):
        """Cancel any job left with this run's label, such as a failed start."""
        jobs = self._api.list_jobs(
            labels={"openenv-validation-run": self.run_id}, namespace=self.namespace
        )
        left = [job.id for job in jobs if job.status.stage not in _TERMINAL_STAGES]
        for job_id in left:
            self._api.cancel_job(job_id=job_id, namespace=self.namespace)
        return {**self._wait(left), "removed": len(left)}

    def remove_image(self):
        pass  # Nothing is pulled or tagged on this host.


def _unsupported(task, manifest, root, sandbox):
    env, agent, verifier = (
        task.table(name) for name in ("sandbox", "agent", "verifier")
    )
    image = env.get("docker_image")
    if task.header.get("steps"):
        return "multi-step tasks"
    if env.get("os", "linux") != "linux":
        return "non-Linux tasks"
    if image and not _PINNED_IMAGE.fullmatch(image):
        return "sandbox.docker_image without a sha256 digest pin"
    if (root / "environment/docker-compose.yaml").exists():
        return "task-authored Compose services"
    if manifest.resources.gpus or env.get("tpu") or env.get("mcp_servers"):
        return "GPU/TPU or external MCP requirements"
    if manifest.execution.requires_credentials:
        return "external credential requirements"
    if manifest.network.mode == "allowlist" or any(
        phase.get("network_mode") not in (None, manifest.network.mode)
        for phase in (agent, verifier)
    ):
        return "allowlist or differing phase network policies"
    if env.get("env") or verifier.get("env") or task.table("oracle").get("env"):
        return "task environment variables"
    if (
        any(env.get(key) for key in ("healthcheck", "setup_commands", "skills_dir"))
        or verifier.get("collect")
        or task.header.get("artifacts")
    ):
        return "healthcheck, setup command, skills, verifier collect or artifact extensions"
    if (
        verifier.get("sandbox_mode") == "separate"
        or verifier.get("sandbox")
        or verifier.get("service", "main") != "main"
    ):
        return "separate verifier sandboxes or services"
    if {"verifier", "environment"} & (task.header.get("benchflow") or {}).keys():
        return "benchflow.verifier or benchflow.environment extensions"
    if task.verifier_strategy not in (None, "./test.sh"):
        return f"{task.verifier_strategy}; this profile runs test.sh"
    if sandbox == "hf-sandbox":
        if not image:
            return (
                "hf-sandbox tasks without sandbox.docker_image; build and push the "
                "image, then pin it as name@sha256:<digest>"
            )
        if agent.get("user") is not None or verifier.get("user") is not None:
            return "agent or verifier users on hf-sandbox, which cannot switch users"
    return None


def _reward(raw, low, high):
    """The reward BenchFlow grades: `reward.json`'s `reward`, else `reward.txt`."""
    values = []
    try:
        if "reward.txt" in raw:
            values.append(Decimal(raw["reward.txt"].decode().strip()))
        if "reward.json" in raw:
            data = json.loads(
                raw["reward.json"],
                object_pairs_hook=_unique_object,
                parse_float=Decimal,
            )
            if isinstance(data, dict) and "reward" in data:
                values.append(data["reward"])
            elif not isinstance(data, dict):
                values.append(None)
    except (UnicodeError, ValueError, InvalidOperation, RecursionError):
        raise SubjectError("the verifier's reward output is not parseable") from None
    if not values:
        raise SubjectError("the verifier wrote no reward to /logs/verifier")
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, Decimal))
            or not Decimal(value).is_finite()
            or not Decimal(str(low)) <= value <= Decimal(str(high))
        ):
            raise SubjectError(
                "the reward must be a finite, nonboolean number in the declared range"
            )
    if len(values) == 2 and abs(values[0] - values[1]) > Decimal("1e-9"):
        raise SubjectError("reward.json and reward.txt disagree")
    return values[-1]


def _setup(runner, container, script, log):
    code = runner.run(
        container, ["sh", "-c", script], user=0, log=log, timeout=_SETUP_TIMEOUT_S
    )
    if code != 0:
        raise TrialError("a sandbox setup command failed")


def _trial(runner, task, manifest, work, role, canary=None):
    """One fresh container: the oracle unless the role is `nop`, then the verifier."""
    record = {"role": role, "cleanup": {"verified": False}}
    raw, logs = {}, {}
    directory = work / role
    directory.mkdir()
    agent, verifier = task.table("agent"), task.table("verifier")
    workdir = task.table("sandbox").get("workdir")
    source = work / "task"
    verifier_mount = f"/{task.verifier_dir}"
    container = None
    try:
        container, record["configuration"] = runner.start(
            role, manifest.network.mode, workdir
        )
        record["container_id"] = container
        record["image_ref"] = record["configuration"]["image_ref"]
        _setup(
            runner,
            container,
            "mkdir -p /logs/agent /logs/verifier",
            directory / "setup.log",
        )
        if role != "nop":
            oracle = source / task.oracle_dir
            if canary is not None:
                # The canary replaces solve.sh in a private copy of the oracle folder.
                oracle = directory / "oracle"
                shutil.copytree(source / task.oracle_dir, oracle)
                script = (source / canary).read_bytes()
                (oracle / "solve.sh").write_bytes(script)
                record["canary"] = {
                    "path": canary,
                    "sha256": hashlib.sha256(script).hexdigest(),
                }
            mount = f"/{task.oracle_dir}"
            runner.put(container, oracle, mount)
            budget = agent["timeout_sec"]
            user = agent.get("user")
            logs["oracle.log"] = directory / "oracle.log"
            code = runner.run(
                container,
                ["bash", f"{mount}/solve.sh"],
                user=user if isinstance(user, str) else None,
                cwd=workdir,
                env={"DEBIAN_FRONTEND": "noninteractive"},
                log=logs["oracle.log"],
                timeout=budget,
            )
            if code is None:
                raise SubjectError(f"solve.sh exceeded its {budget:g}-second budget")
            record["oracle_exit_code"] = code
        # The agent's turn is over: drop any reward it wrote, then add the tests.
        _setup(
            runner,
            container,
            "rm -rf /logs/verifier && mkdir -p /logs/verifier && chmod 777 /logs/verifier"
            + (
                " && { [ -e /tests ] || ln -s /verifier /tests; }"
                if task.verifier_dir == "verifier"
                else ""
            ),
            directory / "setup.log",
        )
        runner.put(container, source / task.verifier_dir, verifier_mount)
        test = f"{verifier_mount}/test.sh"
        # A first-line #! picks the interpreter; any other script runs under bash.
        shebang = (source / task.verifier_dir / "test.sh").read_bytes()[:2] == b"#!"
        budget = verifier.get("timeout_sec", 600)
        logs["verifier.log"] = directory / "verifier.log"
        code = runner.run(
            container,
            ["sh", "-c", f"chmod +x {test} && exec {test}"]
            if shebang
            else ["bash", test],
            user=verifier.get("user", 0),
            cwd=verifier_mount if task.verifier_strategy == "./test.sh" else workdir,
            env={"TEST_DIR": verifier_mount},
            log=logs["verifier.log"],
            timeout=budget,
        )
        if code is None:
            raise SubjectError(f"test.sh exceeded its {budget:g}-second budget")
        record["verifier_exit_code"] = code
        for name in ("reward.txt", "reward.json"):
            value = runner.get(container, f"/logs/verifier/{name}")
            if value is not None:
                raw[name] = value
        record["reward_error"] = True
        record["reward"] = _reward(raw, *manifest.reward.range)
        record.pop("reward_error")
    except (Exception, KeyboardInterrupt) as exc:
        record["failure"] = type(exc).__name__
        if isinstance(exc, TrialError):
            record["reason"] = str(exc)
        if isinstance(exc, KeyboardInterrupt):
            raise
    finally:
        if container is not None:
            try:
                record["cleanup"] = runner.remove(container)
            except (Exception, KeyboardInterrupt) as exc:
                record["cleanup"] = {"verified": False, "failure": type(exc).__name__}
            if not record["cleanup"]["verified"]:
                record["failure"] = "CleanupNotVerified"
        for name, path in logs.items():
            if path.exists():
                raw[name] = _tail(path)
    return record, raw


def _collect(runner, task, manifest, work, canaries):
    plan = [
        ("nop", None),
        ("oracle", None),
        ("oracle-replay", None),
        *((f"canary-{index}", canary) for index, canary in enumerate(canaries, 1)),
    ]
    if isinstance(runner, HFSandboxTrials):
        # A pinned image needs no build, so every trial starts at once.
        with ThreadPoolExecutor(max_workers=len(plan)) as pool:
            futures = [
                pool.submit(_trial, runner, task, manifest, work, role, canary)
                for role, canary in plan
            ]
            return [future.result() for future in futures]
    outcomes = []
    for role, canary in plan:
        outcomes.append(_trial(runner, task, manifest, work, role, canary))
        if "failure" in outcomes[-1][0]:
            break
    return outcomes


def _result(check_id, status, reason, measured=None):
    return CheckResult(
        check_id=check_id,
        status=status,
        evidence=[reason],
        measured=measured or {},
        duration_s=0,
    )


def _skip_reason(entry, manifest):
    if entry.check_id not in _IMPLEMENTED:
        if entry.level is Level.STATIC:
            return "grader not implemented in this build"
        return f"not implemented for the posttrain_task binding ({POSTTRAIN_PROFILE})"
    if (
        entry.check_id == "semantic.canary_floor"
        and manifest.capabilities.canaries is None
    ):
        return "no canaries declared in validation/canaries/"
    return "unmet dependency: task.md trials"


def _grade(trials, canaries, sandbox, image, digest_before):
    """Map trial records onto startup, reward well-formedness, determinism and evidence."""
    broken = [t for t in trials if "failure" in t and not t.get("reward_error")]
    malformed = [t for t in trials if t.get("reward_error")]
    containers = [t.get("container_id") for t in trials]
    if broken or len(set(containers)) != len(containers):
        package_fault = broken and all(t["failure"] == "SubjectError" for t in broken)
        startup = _result(
            "runtime.startup",
            CheckStatus.FAIL if package_fault else CheckStatus.ERROR,
            "task.md trials failed: "
            + "; ".join(
                f"{t['role']}: {t.get('reason', t['failure'])}" for t in broken
            ),
        )
    else:
        startup = _result(
            "runtime.startup",
            CheckStatus.PASS,
            "fresh task.md trials ran from one immutable image with verified cleanup",
            {
                "profile": POSTTRAIN_PROFILE,
                "sandbox": sandbox,
                "image_ref": image,
                "roles": [t["role"] for t in trials],
                "task_effective_digest": digest_before,
            },
        )
    reward = _result(
        "runtime.reward_well_formed",
        CheckStatus.SKIP,
        "unmet dependency: complete task.md trials",
    )
    if malformed:
        reward = _result(
            "runtime.reward_well_formed",
            CheckStatus.FAIL,
            "the verifier's reward output violates the task.md contract: "
            + "; ".join(f"{t['role']}: {t['reason']}" for t in malformed),
        )
    elif not broken and len(trials) == 3 + len(canaries):
        reward = _result(
            "runtime.reward_well_formed",
            CheckStatus.PASS,
            "every trial's reward is a finite number in the declared range",
        )
    determinism = _result(
        "runtime.episode_determinism",
        CheckStatus.SKIP,
        "unmet dependency: complete nop, oracle and oracle replay trials",
    )
    evidence = None
    if len(trials) >= 3 and not any("failure" in t for t in trials[:3]):
        nop, oracle, replay, *canary_trials = trials
        same = (
            oracle["reward"] == replay["reward"]
            and oracle["oracle_exit_code"] == replay["oracle_exit_code"]
        )
        determinism = _result(
            "runtime.episode_determinism",
            CheckStatus.PASS if same else CheckStatus.FAIL,
            "the oracle replay in a fresh container "
            + (
                "reproduced the reward and the exit code"
                if same
                else "produced a different reward or exit code"
            ),
            {
                "rewards": [float(oracle["reward"]), float(replay["reward"])],
                "exit_codes": [oracle["oracle_exit_code"], replay["oracle_exit_code"]],
            },
        )
        evidence = OracleEvidence(
            floor=Fraction(nop["reward"]),
            oracle=(Fraction(oracle["reward"]), Fraction(replay["reward"])),
            oracle_exit_codes=(oracle["oracle_exit_code"], replay["oracle_exit_code"]),
            canaries=tuple(
                (t["canary"]["path"], Fraction(t["reward"]))
                for t in canary_trials
                if "failure" not in t
            ),
        )
    return startup, reward, determinism, evidence


def validate_posttrain(
    subject,
    *,
    max_level,
    policy,
    results,
    digest_before,
    artifacts_dir,
    report_target=None,
    skip_build=False,
    provider=None,
    sandbox="docker",
    flavor="cpu-basic",
    namespace=None,
):
    """Run fresh `task.md` trials and grade them up to the requested level."""
    from .runner import _DIGEST_EXCLUDED_DIRS, source_digest

    started = time.monotonic()
    manifest = subject.manifest
    task = read_posttrain_task(subject.root)
    semantic = max_level >= Level.SEMANTIC
    run_id = uuid.uuid4().hex
    runner = (
        HFSandboxTrials(run_id, manifest.resources, flavor, namespace)
        if sandbox == "hf-sandbox"
        else DockerTrials(run_id, manifest.resources)
    )
    canaries = (
        canary_scripts(subject.root, manifest.capabilities.canaries)
        if semantic and manifest.capabilities.canaries is not None
        else []
    )
    record = {
        "schema_version": "1",
        "profile": POSTTRAIN_PROFILE,
        "sandbox": sandbox,
        "run_id": run_id,
        "task_effective_digest": digest_before,
        "trials": [],
        "cleanup": {"verified": False},
        "limitations": [
            "The image is the digest requested from HF Jobs and read back from each "
            "job, not a digest measured at runtime.",
            "HF Sandbox runs every phase as the image's default user.",
        ]
        if sandbox == "hf-sandbox"
        else ["sandbox.storage_mb is recorded, not enforced."],
    }
    files = {}
    try:
        attempted = False
        problem = _unsupported(task, manifest, subject.root, sandbox)
        if skip_build:
            problem = "image build skipped by --skip-build"
        if provider is not None:
            problem = (
                "served-package providers, including --space; "
                "run task.md trials on HF Jobs with --sandbox hf-sandbox"
            )
        if any(result.status is not CheckStatus.PASS for result in results):
            problem = "unmet dependency: static.manifest"
        startup = _result(
            "runtime.startup",
            CheckStatus.SKIP,
            f"unsupported by {POSTTRAIN_PROFILE}: {problem}",
        )
        reward_result = determinism = None
        evidence = None
        checks = []
        semantic_graded = False
        if (
            semantic
            and manifest.capabilities.oracle is None
            and all(result.status is CheckStatus.PASS for result in results)
        ):
            # RFC 008: a missing oracle is a graded FAIL, never a SKIP.
            semantic_graded = True
            checks.append(
                CheckResult(
                    check_id="semantic.oracle_max",
                    status=CheckStatus.FAIL,
                    evidence=["the task has no oracle (oracle/solve.sh)"],
                    remediation=(
                        "Add oracle/solve.sh that drives the task to a correct solution."
                    ),
                    duration_s=0,
                )
            )
        if not problem and manifest.capabilities.oracle is None:
            startup = _result(
                "runtime.startup",
                CheckStatus.SKIP,
                "task.md trials need oracle/solve.sh",
            )
        elif not problem:
            attempted = True
            outcomes = []
            try:
                with tempfile.TemporaryDirectory(prefix="openenv-posttrain-") as temp:
                    work = Path(temp)
                    shutil.copytree(
                        subject.root,
                        work / "task",
                        ignore=shutil.ignore_patterns(*_DIGEST_EXCLUDED_DIRS),
                    )
                    if source_digest(work / "task") != digest_before:
                        raise TrialError(
                            "the private task copy differs from the source"
                        )
                    record["host"] = runner.preflight()
                    try:
                        record["image_ref"] = runner.prepare(
                            work / "task",
                            task.table("sandbox").get("docker_image"),
                            task.table("sandbox").get("build_timeout_sec", 600),
                            work / "build.log",
                        )
                        outcomes = _collect(runner, task, manifest, work, canaries)
                    finally:
                        if (work / "build.log").exists():
                            files["posttrain-trials/build.log"] = _tail(
                                work / "build.log"
                            )
                        record["sweep"] = runner.sweep()
                    if source_digest(work / "task") != digest_before:
                        raise TrialError(
                            "the private task copy changed during its trials"
                        )
            except Exception as exc:
                reason = f"task.md trials could not run ({type(exc).__name__})"
                if isinstance(exc, TrialError):
                    reason += ": " + str(exc)
                record["failure"] = reason
                startup = _result(
                    "runtime.startup",
                    CheckStatus.FAIL
                    if isinstance(exc, SubjectError)
                    else CheckStatus.ERROR,
                    reason,
                )
            for trial, raw in outcomes:
                record["trials"].append(trial)
                for name, value in raw.items():
                    relative = f"posttrain-trials/{trial['role']}/{name}"
                    files[relative] = value
                    kind = "raw_rewards" if name.startswith("reward") else "logs"
                    trial.setdefault(kind, {})[name] = {
                        "path": relative,
                        "sha256": hashlib.sha256(value).hexdigest(),
                    }
            record["cleanup"] = {
                "verified": bool(outcomes)
                and record.get("sweep", {}).get("verified", False)
                and all(trial["cleanup"]["verified"] for trial in record["trials"])
            }
            if outcomes and "failure" not in record:
                startup, reward_result, determinism, evidence = _grade(
                    record["trials"], canaries, sandbox, runner.image, digest_before
                )
                if (
                    not record["cleanup"]["verified"]
                    and startup.status is CheckStatus.PASS
                ):
                    startup = _result(
                        "runtime.startup",
                        CheckStatus.ERROR,
                        "trial cleanup not verified",
                    )
            if semantic:
                registry = GraderRegistry()
                for grader in (
                    OracleMaxGrader(),
                    FloorGapGrader(),
                    CanaryFloorGrader(),
                ):
                    registry.register(grader)
                selected = registry.select(manifest, max_level)
                if evidence is not None and len(evidence.canaries) != len(canaries):
                    selected = [
                        grader
                        for grader in selected
                        if grader.check_id != "semantic.canary_floor"
                    ]
                    checks.append(
                        _result(
                            "semantic.canary_floor",
                            CheckStatus.SKIP,
                            "unmet dependency: complete canary trials",
                        )
                    )
                checks.extend(
                    execute_graders(
                        selected,
                        replace(subject, oracle_evidence=evidence),
                        prior=[
                            check
                            for check in (startup, reward_result, determinism)
                            if check is not None
                        ],
                    )
                )
        runtime_checks = [
            check
            for check in (startup, reward_result, determinism)
            if check is not None
        ]
        try:
            unchanged = source_digest(subject.root) == digest_before
        except (ValueError, OSError):
            unchanged = False
        if not unchanged:
            record["failure"] = "SourceDrift"
            runtime_checks = [
                _result(
                    "runtime.startup",
                    CheckStatus.ERROR,
                    "the task source changed during task.md validation",
                ),
                *(
                    _result(
                        check.check_id,
                        CheckStatus.SKIP,
                        "unmet dependency: unchanged task source",
                    )
                    for check in (*runtime_checks[1:], *checks)
                ),
            ]
            checks = []
        runtime_checks[0].duration_s = time.monotonic() - started
        record["cleanup"].update(
            {"required": attempted, "completed": record["cleanup"]["verified"]}
        )
        results = [*results, *runtime_checks, *checks]
        present = {result.check_id for result in results}
        for entry in policy.entries_for_lane(Lane.LOCAL).values():
            if entry.level <= max_level and entry.check_id not in present:
                results.append(
                    _result(
                        entry.check_id, CheckStatus.SKIP, _skip_reason(entry, manifest)
                    )
                )
        startup = runtime_checks[0]
        if any(
            check.status in {CheckStatus.FAIL, CheckStatus.ERROR} for check in results
        ):
            try:
                runner.remove_image()
            except (Exception, KeyboardInterrupt) as exc:
                startup.status = CheckStatus.ERROR
                startup.evidence.append(
                    f"retained image removal failed ({type(exc).__name__})"
                )
                record["cleanup"].update(verified=False, completed=False)
        elif startup.status is CheckStatus.PASS and sandbox == "docker":
            startup.measured["retained_image_tag"] = runner.tag
            record["retained_image_tag"] = runner.tag
        levels = [Level.STATIC]
        if attempted:
            levels.append(Level.RUNTIME)
        if semantic and (attempted or semantic_graded):
            levels.append(Level.SEMANTIC)
        report = ValidationReportV2(
            report_schema_version="2",
            target=str(subject.root) if report_target is None else report_target,
            source_digest=digest_before,
            signature=manifest.signature,
            manifest=manifest,
            policy_version=policy.policy_version,
            lane=Lane.LOCAL,
            levels_run=levels,
            results=results,
            verdict=apply_policy(results, policy, Lane.LOCAL),
        )
        if artifacts_dir is not None:
            write_runtime_bundle(
                artifacts_dir,
                report,
                cleanup=record["cleanup"],
                provider={
                    "binding": "posttrain_task",
                    "profile": POSTTRAIN_PROFILE,
                    "sandbox": sandbox,
                },
            )
            files["posttrain-evidence.json"] = (dumps(record) + "\n").encode()
            checksums = (artifacts_dir / "SHA256SUMS").read_text()
            for name, raw in sorted(files.items()):
                path = artifacts_dir / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                path.chmod(0o600)
                checksums += f"{hashlib.sha256(raw).hexdigest()}  {name}\n"
            (artifacts_dir / "SHA256SUMS").write_text(checksums)
        return report
    except BaseException as original:
        try:
            runner.remove_image()
        except (Exception, KeyboardInterrupt) as exc:
            original.add_note(
                f"retained image removal failed ({type(exc).__name__}); cleanup incomplete"
            )
        raise
