"""Pure PostTrain/BenchFlow `task.md` parsing for the `posttrain-task-md-v1` profile.

The profile pins `task.md` as BenchFlow 0.10.5 reads it and narrows it to one-shot
tasks: one container, an oracle `solve.sh` and a `test.sh` verifier that writes
`/logs/verifier/reward.txt` or `reward.json`. Parsing reads files only; it never
builds, imports or runs package code.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError

from ..manifest import ManifestError, NormalizedManifestV2
from ..signature import UnsupportedPackageError
from ..types import SignatureKind
from .harbor_toml import canary_scripts

POSTTRAIN_PROFILE = "posttrain-task-md-v1"
# BenchFlow 0.10.5's acceptance gate: the oracle earns at least 0.99 of the range
# and doing nothing at most 0.1 of it.
ORACLE_TOLERANCE = 0.01
FLOOR_MARGIN = 0.9
CANARIES = "validation/canaries"
# Where test.sh writes its reward, as BenchFlow reads it.
REWARD_FILES = ("/logs/verifier/reward.txt", "/logs/verifier/reward.json")
REMEDIATION = (
    "fix each finding above; posttrain-task-md-v1 reads task.md, environment/, "
    "verifier/ and oracle/ as BenchFlow 0.10.5 does"
)

# The header keys BenchFlow 0.10.5 accepts; it refuses any other.
_HEADER_KEYS = {
    "schema_version",
    "task",
    "metadata",
    "verifier",
    "agent",
    "sandbox",
    "oracle",
    "source",
    "reward",
    "multi_step_reward_strategy",
    "steps",
    "artifacts",
    "preference",
    "agents",
    "scenes",
    "user",
    "benchflow",
}
_TABLE_KEYS = {
    "task": {"name", "version", "description", "authors", "keywords"},
    "metadata": None,
    "agent": {
        "prompt_prefix",
        "timeout_sec",
        "token_budget",
        "turn_budget",
        "user",
        "network_mode",
        "allowed_hosts",
    },
    "verifier": {
        "type",
        "submission_files",
        "workspace_recovery",
        "timeout_sec",
        "setup_timeout_sec",
        "env",
        "collect",
        "required_tools",
        "optional_tools",
        "reward_range",
        "user",
        "network_mode",
        "allowed_hosts",
        "sandbox_mode",
        "sandbox",
        "service",
        "judge",
        "memory",
        "hardening",
        "pytest_plugins",
        "pytest_plugin_releases",
    },
    "sandbox": {
        "network_mode",
        "allowed_hosts",
        "blocked_urls",
        "blocked_hosts",
        "build_timeout_sec",
        "setup_timeout_sec",
        "docker_image",
        "os",
        "cpus",
        "memory_mb",
        "storage_mb",
        "gpus",
        "gpu_types",
        "mcp_servers",
        "env",
        "tpu",
        "skills_dir",
        "healthcheck",
        "workdir",
        "setup_commands",
        "bugswarm_image_tag",
        "allow_cloud_metadata",
        "require_cloud_metadata_block",
        "allow_internet",
        "memory",
        "storage",
    },
    "oracle": {"env", "timeout_sec"},
}
_NETWORK_MODES = {"public", "no-network", "allowlist", "denylist"}
_SECTION = re.compile(
    r"^##\s+(prompt|role:[A-Za-z0-9_.-]+|scene:[A-Za-z0-9_.-]+|user-persona)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class PostTrainTask:
    """
    A parsed `task.md` package.

    Attributes:
        header (`dict`):
            The frontmatter with BenchFlow's legacy spellings renamed (`environment`
            to `sandbox`, `version` to `schema_version`, `solution` to `oracle`) and
            every table present as a mapping.
        instruction (`str`):
            The prompt the agent reads.
        verifier_dir (`str`):
            `verifier`, or the legacy `tests`.
        oracle_dir (`str`, *optional*):
            `oracle` or the legacy `solution`, when it holds `solve.sh`.
        verifier_strategy (`str`, *optional*):
            The strategy `verifier.md` selects: `"./test.sh"` runs `test.sh` from the
            verifier folder, `None` means there is no `verifier.md`, and any other
            value names a strategy this profile does not run.
    """

    header: dict
    instruction: str
    verifier_dir: str
    oracle_dir: str | None
    verifier_strategy: str | None

    def table(self, name: str) -> dict:
        return self.header[name]


def _number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _frontmatter(text, name):
    lines = text.replace("\r\n", "\n").splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{name} must start with YAML frontmatter (---)")
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            break
    else:
        raise ValueError(f"{name} frontmatter is missing its closing ---")
    try:
        header = yaml.safe_load("".join(lines[1:index])) or {}
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 2}" if mark else ""
        raise ValueError(f"{name} frontmatter is not valid YAML{where}") from None
    if not isinstance(header, dict):
        raise ValueError(f"{name} frontmatter must be a mapping")
    return header, "".join(lines[index + 1 :])


def _verifier_strategy(path):
    """The strategy `verifier.md` selects, as BenchFlow picks it."""
    header, _ = _frontmatter(path.read_text(encoding="utf-8"), "verifier.md")
    verifier = header.get("verifier") or {}
    strategies = verifier.get("strategies") if isinstance(verifier, dict) else None
    if not isinstance(strategies, dict) or not strategies:
        raise ValueError("verifier.md must declare verifier.strategies")
    name = verifier.get("default_strategy") or next(iter(strategies))
    strategy = strategies.get(name)
    if not isinstance(strategy, dict):
        raise ValueError("verifier.default_strategy must name a strategy")
    kind = strategy.get("type")
    if kind in {"llm-judge", "agent-judge"}:
        raise UnsupportedPackageError(
            "hosted-verifier", f"verifier.md selects the {kind} strategy {name!r}"
        )
    outputs = verifier.get("outputs") or {}
    if any(
        outputs.get(key) not in (None, *REWARD_FILES)
        for key in ("reward_text", "reward_json")
    ):
        return "verifier.md reward outputs outside /logs/verifier"
    if kind == "script" and str(strategy.get("command")).strip() == "./test.sh":
        return "./test.sh"
    return f"verifier.md strategy {name!r} ({kind})"


def _dockerfile_problem(path):
    if not path.is_file():
        return (
            "missing environment/Dockerfile (or name a prebuilt image in "
            "sandbox.docker_image)"
        )
    for line in path.read_text(encoding="utf-8").splitlines():
        words = line.split(None, 1)
        if not words or words[0].startswith("#") or words[0].upper() == "ARG":
            continue
        if words[0].upper() != "FROM":
            return "environment/Dockerfile must start with FROM (after any ARG)"
        return None
    return "environment/Dockerfile has no FROM instruction"


def _header_problems(header):
    """Normalize the header in place as BenchFlow 0.10.5 does; return its findings."""
    problems = []
    for old, new in (("environment", "sandbox"), ("solution", "oracle")):
        if old in header and new in header:
            problems.append(f"task.md declares both {old}: and {new}:; keep {new}:")
        if old in header:
            header.setdefault(new, header.pop(old))
            header.pop(old, None)
    if "version" in header:
        header.setdefault("schema_version", header.pop("version"))
        header.pop("version", None)
    shorthands = {
        ("task", "name"): header.pop("name", None),
        ("sandbox", "docker_image"): header.pop("image", None),
    }
    for key in ("profile", "profiles"):
        if header.pop(key, None) is not None:
            problems.append(
                f"task.md {key}: is an authoring preset this profile does not "
                "expand; write the canonical header"
            )
    problems.extend(
        f"task.md has unknown key {key!r}"
        for key in sorted(header.keys() - _HEADER_KEYS, key=str)
    )
    for table, keys in _TABLE_KEYS.items():
        value = header.get(table)
        if value is None:
            header[table] = {}
        elif isinstance(value, str) and table in ("verifier", "oracle"):
            problems.append(
                f"task.md {table}: {value!r} is a path shorthand this profile does "
                "not expand; write the canonical header"
            )
            header[table] = {}
        elif not isinstance(value, dict):
            problems.append(f"task.md {table}: must be a mapping")
            header[table] = {}
        elif keys is not None:
            problems.extend(
                f"task.md has unknown key '{table}.{key}'"
                for key in sorted(value.keys() - keys, key=str)
            )
    for (table, key), value in shorthands.items():
        if value is not None:
            header[table].setdefault(key, value)

    version = header.get("schema_version", "1.3")
    major = version.split(".")[0] if isinstance(version, str) else ""
    if not (major.isdigit() and int(major) in (1, 2)):
        problems.append(
            f"task.md schema_version {version!r} must be a quoted 1.x or 2.x version"
        )
    for table, key in (
        ("agent", "timeout_sec"),
        ("verifier", "timeout_sec"),
        ("oracle", "timeout_sec"),
        ("sandbox", "build_timeout_sec"),
    ):
        value = header[table].get(key)
        if value is not None and not (_number(value) and value > 0):
            problems.append(f"task.md {table}.{key} must be a positive number")
    if not _number(header["agent"].get("timeout_sec")):
        problems.append("task.md needs agent.timeout_sec: the oracle's time budget")
    for key, least in (("cpus", 1), ("memory_mb", 1), ("storage_mb", 1), ("gpus", 0)):
        value = header["sandbox"].get(key)
        if value is not None and not (
            isinstance(value, int) and not isinstance(value, bool) and value >= least
        ):
            problems.append(f"task.md sandbox.{key} must be an integer >= {least}")
    reward_range = header["verifier"].get("reward_range")
    if reward_range is not None and not (
        isinstance(reward_range, list)
        and len(reward_range) == 2
        and all(_number(value) for value in reward_range)
        and reward_range[0] <= 0 < 1 <= reward_range[1]
    ):
        problems.append(
            "task.md verifier.reward_range must be [lo, hi] with lo <= 0 and hi >= 1"
        )
    mode = header["sandbox"].get("network_mode")
    if mode is not None and mode not in _NETWORK_MODES:
        problems.append(f"task.md sandbox.network_mode {mode!r} is not a network mode")
    if header["sandbox"].get("allow_internet") is False and mode not in (
        None,
        "no-network",
    ):
        problems.append(
            f"task.md sandbox.allow_internet false contradicts network_mode {mode!r}"
        )
    tags = header["metadata"].get("tags")
    if tags is not None and not (
        isinstance(tags, list) and all(isinstance(tag, str) and tag for tag in tags)
    ):
        problems.append("task.md metadata.tags must be a list of strings")
    elif not tags and not isinstance(header["metadata"].get("category"), str):
        problems.append("task.md needs metadata.tags or metadata.category")
    return problems


def read_posttrain_task(package_root: Path) -> PostTrainTask:
    """
    Read and structurally check a `task.md` package without running any of it.

    Args:
        package_root (`Path`):
            The task directory.

    Returns:
        [`~openenv.validation.parsers.posttrain_md.PostTrainTask`]: the parsed task.

    Raises:
        [`~openenv.validation.manifest.ManifestError`]:
            Every structural finding at once, each naming its package-relative path.
        [`~openenv.validation.signature.UnsupportedPackageError`]:
            Multi-agent, simulated-user and hosted-verifier tasks.
    """
    root = Path(package_root)
    try:
        header, body = _frontmatter(
            (root / "task.md").read_text(encoding="utf-8"), "task.md"
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise ManifestError([str(exc)], remediation=REMEDIATION) from exc
    if {"agents", "scenes"} & header.keys() or re.search(
        r"^##\s+(role|scene):", body, re.IGNORECASE | re.MULTILINE
    ):
        raise UnsupportedPackageError("multi-agent", "task.md declares roles or scenes")
    if "user" in header or re.search(
        r"^##\s+user-persona\s*$", body, re.IGNORECASE | re.MULTILINE
    ):
        raise UnsupportedPackageError(
            "simulated-user", "task.md declares a simulated user"
        )

    problems = _header_problems(header)
    if header["verifier"].get("type") == "llm-judge":
        raise UnsupportedPackageError(
            "hosted-verifier", "verifier.type llm-judge grades with a hosted model"
        )
    sections = {}
    matches = list(_SECTION.finditer(body))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        key = match.group(1).lower()
        if key in sections:
            problems.append(f"task.md has a duplicate ## {key} section")
        sections[key] = body[match.end() : end]
    instruction = sections.get("prompt", "" if matches else body).strip()
    if not instruction:
        problems.append("task.md prompt is empty")
    if not header["sandbox"].get("docker_image"):
        problem = _dockerfile_problem(root / "environment/Dockerfile")
        if problem:
            problems.append(problem)

    verifier_dir = "verifier" if (root / "verifier").is_dir() else "tests"
    strategy = None
    if not (root / verifier_dir / "test.sh").is_file():
        problems.append("missing verifier/test.sh (or the legacy tests/test.sh)")
    if (root / verifier_dir / "verifier.md").is_file():
        try:
            strategy = _verifier_strategy(root / verifier_dir / "verifier.md")
        except (OSError, UnicodeError, ValueError, AttributeError) as exc:
            problems.append(f"{verifier_dir}/verifier.md: {exc}")
    oracle_dir = "oracle" if (root / "oracle").exists() else "solution"
    if not (root / oracle_dir / "solve.sh").is_file():
        oracle_dir = None
    if (root / CANARIES).exists():
        try:
            canary_scripts(root, CANARIES)
        except (OSError, ValueError) as exc:
            problems.append(f"{CANARIES}: {exc}")
    if problems:
        raise ManifestError(problems, remediation=REMEDIATION)
    return PostTrainTask(header, instruction, verifier_dir, oracle_dir, strategy)


class PostTrainTaskParser:
    """Normalize a `task.md` package's declarations; no build, container or subprocess."""

    signature = SignatureKind.POSTTRAIN_TASK

    def parse(self, package_root: Path) -> NormalizedManifestV2:
        root = Path(package_root)
        task = read_posttrain_task(root)
        sandbox, verifier = task.table("sandbox"), task.table("verifier")
        mode = sandbox.get("network_mode") or (
            "no-network" if sandbox.get("allow_internet") is False else "public"
        )
        if mode == "denylist":
            raise ManifestError(
                ["task.md sandbox.network_mode denylist has no RFC 008 network policy"],
                remediation="use network_mode public, no-network or allowlist",
            )
        metadata = task.table("metadata")
        envs = [
            task.table(name).get("env") or {}
            for name in ("sandbox", "verifier", "oracle")
        ]
        try:
            return NormalizedManifestV2.model_validate(
                {
                    "manifest_schema_version": "2",
                    "signature": self.signature,
                    "name": task.table("task").get("name") or root.resolve().name,
                    "version": task.table("task").get("version") or None,
                    "reward": {
                        "range": verifier.get("reward_range", (0.0, 1.0)),
                        "oracle_tolerance": ORACLE_TOLERANCE,
                        "floor_margin": FLOOR_MARGIN,
                    },
                    "resources": {
                        "cpu": sandbox.get("cpus", 1),
                        "memory_mb": sandbox.get("memory_mb", 2048),
                        "disk_mb": sandbox.get("storage_mb", 10240),
                        # Each phase runs under its own budget; this is the longest.
                        "episode_timeout_s": max(
                            task.table("agent")["timeout_sec"],
                            verifier.get("timeout_sec", 600),
                        ),
                        "gpus": sandbox.get("gpus", 0),
                        "gpu_types": sandbox.get("gpu_types") or [],
                    },
                    "types": {
                        "tags": metadata.get("tags") or [metadata.get("category")]
                    },
                    "network": {
                        "mode": mode,
                        "allowed_hosts": sandbox.get("allowed_hosts") or [],
                    },
                    "capabilities": {
                        "verifier": {
                            "kind": "script",
                            "entry": f"{task.verifier_dir}/test.sh",
                        },
                        "oracle": {
                            "form": "script",
                            "location": f"{task.oracle_dir}/solve.sh",
                        }
                        if task.oracle_dir
                        else None,
                        "canaries": CANARIES if (root / CANARIES).is_dir() else None,
                    },
                    "execution": {
                        "kind": "posttrain_task",
                        "agent_boundary": "process",
                        "profile": POSTTRAIN_PROFILE,
                        # BenchFlow fills ${VAR} in these values from the host.
                        "requires_credentials": any(
                            "${" in str(value) for env in envs for value in env.values()
                        ),
                    },
                }
            )
        except (ValidationError, TypeError, AttributeError) as exc:
            raise ManifestError(
                ["task.md declarations do not match the manifest schema"],
                remediation=REMEDIATION,
            ) from exc
