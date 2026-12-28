"""Versioned runtime inputs and execution evidence, independent of a provider."""

import json
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
    ValidationError,
)

from ..manifest import ExecutionDeclaration, NetworkPolicy, ResourceDeclaration

MAX_PLAN_BYTES = 65_536
MAX_PLAN_ACTIONS = 100
MAX_JSON_DEPTH = 32
MAX_JSON_NODES = 10_000


class RuntimePlanError(ValueError):
    """A public runtime plan cannot be read safely or violates its data contract."""


def _check_json(value: Any, *, depth: int = 0, budget: list[int] | None = None) -> None:
    """Reject executable objects, non-finite numbers and excessive nesting."""
    if budget is None:
        budget = [MAX_JSON_NODES]
    budget[0] -= 1
    if budget[0] < 0 or depth > MAX_JSON_DEPTH:
        raise ValueError("runtime JSON exceeds the node or nesting limit")
    if value is None or type(value) in (bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("runtime JSON numbers must be finite")
        return
    if type(value) is str:
        return
    if type(value) is dict:
        if not all(type(key) is str for key in value):
            raise ValueError("runtime JSON object keys must be strings")
        children = value.values()
    elif type(value) is list:
        children = value
    else:
        raise ValueError("runtime inputs must contain only JSON data")
    for child in children:
        _check_json(child, depth=depth + 1, budget=budget)


class RuntimeReset(BaseModel):
    """
    Explicit reset inputs for one measured episode.

    Attributes:
        episode_id (`str`):
            Requested episode identity; verified by the state contract grader.
        seed (`int`):
            Requested seed. Acceptance alone does not establish determinism.
        options (`dict[str, Any]`, *optional*):
            Additional public reset arguments, never replacements for the seed or ID.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    episode_id: str = Field(min_length=1, max_length=128)
    seed: int = Field(ge=0, le=2**32 - 1)
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("options")
    @classmethod
    def _public_options(cls, value: dict[str, Any]) -> dict[str, Any]:
        if {"episode_id", "seed"} & value.keys():
            raise ValueError("reset options cannot override episode_id or seed")
        _check_json(value)
        return value


class RuntimePlan(BaseModel):
    """
    Bounded, data-only runtime inputs. Capability declarations stay in the manifest.

    Attributes:
        plan_schema_version (`str`):
            The pinned sidecar schema version, `"1"`.
        reset ([`~openenv.validation.runtime.contracts.RuntimeReset`]):
            Inputs to the first reset on the measured WebSocket session.
        actions (`list[dict[str, Any]]`):
            Between one and 100 public actions, applied in order until termination.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    plan_schema_version: Literal["1"]
    reset: RuntimeReset
    actions: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_PLAN_ACTIONS)

    @field_validator("actions")
    @classmethod
    def _data_actions(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        _check_json(value)
        return value

    @model_validator(mode="after")
    def _total_size(self) -> "RuntimePlan":
        size = len(self.model_dump_json().encode("utf-8"))
        if size > MAX_PLAN_BYTES:
            raise ValueError(f"runtime plan exceeds {MAX_PLAN_BYTES} bytes")
        return self


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate runtime JSON key")
        result[key] = value
    return result


def load_runtime_plan(root: Path, execution: ExecutionDeclaration) -> RuntimePlan:
    """
    Read a bounded runtime plan without importing any subject code.

    Args:
        root (`Path`):
            Package root; the resolved plan must stay inside this directory.
        execution ([`~openenv.validation.manifest.ExecutionDeclaration`]):
            Manifest-owned location of the JSON sidecar.

    Returns:
        [`~openenv.validation.runtime.contracts.RuntimePlan`]: validated public inputs.

    Raises:
        [`~openenv.validation.runtime.contracts.RuntimePlanError`]:
            Missing, escaped, oversized, ambiguous or invalid input.
    """
    try:
        package_root = Path(root).resolve(strict=True)
        path = (package_root / execution.probe_path).resolve(strict=True)
        if not path.is_relative_to(package_root) or not path.is_file():
            raise ValueError("runtime plan must be a regular file inside the package")
        with path.open("rb") as source:
            payload = source.read(MAX_PLAN_BYTES + 1)
        if len(payload) > MAX_PLAN_BYTES:
            raise ValueError(f"runtime plan exceeds {MAX_PLAN_BYTES} bytes")
        raw = json.loads(payload, object_pairs_hook=_unique_object)
        _check_json(raw)
        return RuntimePlan.model_validate(raw)
    except ValidationError as exc:
        fields = RuntimePlan.model_fields.keys() | RuntimeReset.model_fields.keys()
        errors = []
        for error in exc.errors(
            include_input=False, include_context=False, include_url=False
        )[:5]:
            location = ".".join(
                str(part) if isinstance(part, int) or part in fields else "<field>"
                for part in error["loc"]
            )
            # These messages come from the fixed schema and validators; raw inputs,
            # exception context and subject-controlled field names are omitted.
            errors.append(f"{location or '<root>'}: {error['type']} ({error['msg']})")
        if exc.error_count() > 5:
            errors.append(f"... ({exc.error_count()} errors total)")
        raise RuntimePlanError(
            "runtime plan schema validation failed: " + "; ".join(errors)
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimePlanError(
            f"invalid runtime plan JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    except UnicodeError as exc:
        raise RuntimePlanError("runtime plan contains invalid text encoding") from exc
    except OSError as exc:
        raise RuntimePlanError(
            f"runtime plan could not be read ({type(exc).__name__})"
        ) from exc
    except (ValueError, RecursionError) as exc:
        raise RuntimePlanError(f"invalid runtime plan: {exc}") from exc


class LaunchSpec(BaseModel):
    """
    Explicit validation-only launch request; no caller environment is inherited.

    Attributes:
        image_ref (`str`):
            Immutable local image ID or repository digest.
        resources ([`~openenv.validation.manifest.ResourceDeclaration`]):
            Subject CPU, memory, writable-storage and episode budgets.
        network ([`~openenv.validation.manifest.NetworkPolicy`]):
            Requested policy; unsupported enforcement must be refused.
        run_id (`str`):
            Unique run-owned resource label, safe for provider names.
        startup_timeout_s (`float`, *optional*, defaults to 30):
            Independent readiness deadline, at most 300 seconds.
        env_vars (`dict[str, str]`, *optional*):
            Explicit environment only; providers do not forward host credentials.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_ref: str = Field(pattern=r"^(?:[^@\s]+@)?sha256:[0-9a-f]{64}$")
    resources: ResourceDeclaration
    network: NetworkPolicy
    run_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    startup_timeout_s: float = Field(default=30.0, gt=0.0, le=300.0)
    env_vars: dict[str, str] = Field(default_factory=dict, max_length=64)

    @field_validator("env_vars")
    @classmethod
    def _explicit_environment(cls, value: dict[str, str]) -> dict[str, str]:
        for name, content in value.items():
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
                raise ValueError("invalid environment variable name")
            if "\x00" in content or len(content.encode("utf-8")) > 8192:
                raise ValueError("environment value contains NUL or exceeds 8192 bytes")
        return value

    @field_validator("resources")
    @classmethod
    def _finite_resources(cls, value: ResourceDeclaration) -> ResourceDeclaration:
        if not math.isfinite(value.cpu) or not math.isfinite(value.episode_timeout_s):
            raise ValueError("runtime resource limits must be finite")
        return value


@dataclass(frozen=True)
class WireExchange:
    """
    One immutable raw exchange, captured before client defaults or type coercion.

    Attributes:
        operation (`str`):
            The reset, step or state operation performed on the measured session.
        request_json (`str`):
            Original serialized request; parse only when grading.
        response_json (`str`):
            Original serialized response, including malformed JSON for diagnostics.
    """

    operation: Literal["reset", "step", "state"]
    request_json: str
    response_json: str


@dataclass(frozen=True)
class RuntimeEvidence:
    """
    Collector evidence shared by graders without permitting mutation of the episode.

    Attributes:
        exchanges (`tuple[WireExchange, ...]`):
            Ordered operations on one WebSocket session.
        observation_schema_json (`str`, *optional*):
            The advertised observation schema, exactly `/schema`'s observation value.
        failure_phase (`str`, *optional*):
            Collector phase that failed; a truncated transcript cannot pass silently.
        failure_reason (`str`, *optional*):
            Credential-safe explanation of the collection failure.
        telemetry_json (`str`, *optional*):
            Subject-emitted session snapshot, independent of the wire transcript.
        telemetry_error (`str`, *optional*):
            Bounded telemetry failure without invalidating completed wire evidence.
        tools_json (`str`, *optional*):
            Raw tools/list result from the measured WebSocket session.
        tools_unavailable (`str`, *optional*):
            Named capability absent from a subject that explicitly rejects discovery.
        tools_error (`str`, *optional*):
            Sanitized tool-discovery failure, distinct from a successful empty list.
        tasks_json (`str`, *optional*):
            Task split descriptors, counts and bounded item samples.
        tasks_error (`str`, *optional*):
            Sanitized task-discovery failure, independent of tool discovery.
        telemetry_unavailable (`str`, *optional*):
            Named capability absent from a subject that explicitly rejects telemetry.
        reset_observation_schema_json (`str`, *optional*):
            Explicit `/schema` reset_observation value; absent means use the step schema.
        schema_response_json (`str`, *optional*):
            Complete bounded `/schema` response, including action, state and reset inputs.
    """

    exchanges: tuple[WireExchange, ...] = ()
    observation_schema_json: str | None = None
    failure_phase: str | None = None
    failure_reason: str | None = None
    telemetry_json: str | None = None
    telemetry_error: str | None = None
    telemetry_unavailable: str | None = None
    replays: tuple["ReplayEvidence", ...] = ()
    replay_failure_reason: str | None = None
    tools_json: str | None = None
    tools_error: str | None = None
    tools_unavailable: str | None = None
    tasks_json: str | None = None
    tasks_error: str | None = None
    reset_observation_schema_json: str | None = None
    schema_response_json: str | None = None


@dataclass(frozen=True)
class ReplayEvidence:
    """A fresh replay and, for containers, inspected identity and cleanup evidence."""

    scope: Literal["session", "container", "seed"]
    evidence: RuntimeEvidence
    provider_json: str | None = None
    cleanup_complete: bool | None = None


class ProbeOutcome(BaseModel):
    """
    One connection attempt, classified without trusting its error text.

    Attributes:
        result (`str`):
            `"reachable"`, `"denied"` (a network-level refusal such as ENETUNREACH),
            or `"inconclusive"` (timeouts, permission errors and anything else).
        errno (`int`, *optional*):
            The OS error number behind a denial or an inconclusive attempt.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    result: Literal["reachable", "denied", "inconclusive"]
    errno: int | None = None


class NetworkProbe(BaseModel):
    """
    The same probe run from a control namespace and from the subject's namespace.

    Attributes:
        kind (`str`):
            `"tcp"`, `"udp"` or `"icmp"` towards a validator-owned sink.
        control ([`~openenv.validation.runtime.contracts.ProbeOutcome`]):
            Outcome from a validator-owned container with ordinary networking.
        subject ([`~openenv.validation.runtime.contracts.ProbeOutcome`]):
            Outcome from the subject's network namespace.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["tcp", "udp", "icmp"]
    control: ProbeOutcome
    subject: ProbeOutcome


class NamespaceEvidence(BaseModel):
    """
    Effective interfaces and routes observed inside the subject's network namespace.

    Attributes:
        interfaces (`list[str]`):
            Names of the interfaces that are up in the namespace.
        default_route (`bool`):
            Whether an IPv4 default route exists.
        ipv6_non_loopback (`int`):
            IPv6 addresses on interfaces other than `lo`.
        listening_ports (`list[int]`):
            TCP ports listening in the namespace.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    interfaces: list[str]
    default_route: bool
    ipv6_non_loopback: int = Field(ge=0)
    listening_ports: list[int] = Field(default_factory=list)


class NetworkEvidence(BaseModel):
    """
    Provider-neutral evidence for `runtime.network_policy`.

    Attributes:
        schema_version (`int`):
            Evidence format version.
        requested_mode (`str`):
            The declared mode the subject was launched under.
        subject_network_mode (`str`):
            The engine's inspected network mode for the subject.
        namespace ([`~openenv.validation.runtime.contracts.NamespaceEvidence`]):
            What the subject's namespace contains.
        probes (`list[NetworkProbe]`):
            Controlled reachability measurements.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    requested_mode: Literal["public", "no-network"]
    subject_network_mode: str
    namespace: NamespaceEvidence
    probes: list[NetworkProbe]


class LaunchIsolation(BaseModel):
    """
    Isolation settings inspected from outside the subject.

    Attributes:
        privileged (`bool`):
            Whether the subject runs privileged.
        host_namespaces (`list[str]`):
            Namespaces shared with the host, e.g. `"pid"` or `"network"`.
        cap_add (`list[str]`):
            Linux capabilities added to the launch.
        devices (`list[str]`):
            Host devices passed into the subject.
        unconfined (`list[str]`):
            Security options that disable a confinement profile.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    privileged: bool
    host_namespaces: list[str]
    cap_add: list[str]
    devices: list[str]
    unconfined: list[str]


class ProcessIdentity(BaseModel):
    """
    Identity of one subject process, read from `/proc/<pid>/status`.

    Attributes:
        pid (`int`):
            Process ID inside the subject's PID namespace.
        name (`str`):
            Process name, for diagnostics only.
        uids (`list[int]`):
            Real, effective, saved and filesystem user IDs.
        cap_eff (`int`):
            Effective capability bit set.
        no_new_privs (`bool`):
            Whether the process can gain no new privileges.
        seccomp (`int`):
            Seccomp mode; `0` means disabled.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    pid: int = Field(ge=1)
    name: str = Field(max_length=64)
    uids: list[int] = Field(min_length=1, max_length=4)
    cap_eff: int = Field(ge=0)
    no_new_privs: bool
    seccomp: int = Field(ge=0)


class MountRecord(BaseModel):
    """
    One mount in the subject's mount namespace.

    The mounts that are not read-only are the subject's complete writable-filesystem
    inventory.

    Attributes:
        mount_point (`str`):
            Path inside the subject.
        fstype (`str`):
            Filesystem type.
        device (`str`):
            `major:minor` of the mounted filesystem; bind mounts of one filesystem
            share it.
        read_only (`bool`):
            Whether the mount or its filesystem is read-only.
        size_bytes (`int`, *optional*):
            Capacity of the mounted filesystem from `statvfs`. `None` when unknown,
            including kernel pseudo-filesystems and unbounded tmpfs, which report no
            capacity.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    mount_point: str = Field(max_length=4096)
    fstype: str = Field(max_length=64)
    device: str = Field(pattern=r"^\d+:\d+$")
    read_only: bool
    size_bytes: int | None = Field(ge=1)


class DeviceStorage(BaseModel):
    """
    Subject storage access on an otherwise exempt device filesystem.

    Attributes:
        complete (`bool`):
            Whether all accessible directories and regular files were inventoried.
        writable (`bool`):
            Whether the subject could create a file or open a regular file for writing.
            Positive evidence is retained even when enumeration is incomplete.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    complete: bool
    writable: bool


class ContainmentEvidence(BaseModel):
    """
    Provider-neutral evidence for `runtime.host_containment`.

    Attributes:
        schema_version (`int`):
            Evidence format version.
        launch ([`~openenv.validation.runtime.contracts.LaunchIsolation`]):
            Settings inspected from outside the subject.
        processes (`list[ProcessIdentity]`):
            Every process measured in the subject's PID namespace.
        mounts (`list[MountRecord]`):
            The subject's complete mount table; empty if it could not be read.
        allotted (`list[str]`):
            Writable roots the provider grants the subject.
        allotted_writable (`list[str]`):
            Allotted roots the probe could write as the subject's identity.
        writable (`list[str]`):
            Bounded diagnostic sample of paths outside the allotted roots where
            the subject could create a file or open a regular file for writing.
        device_storage (`dict[str, DeviceStorage]`):
            Bounded directory and regular-file inventories keyed by device identity.
            Missing or incomplete inventories cannot establish storage denial.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    launch: LaunchIsolation
    processes: list[ProcessIdentity] = Field(max_length=1024)
    mounts: list[MountRecord] = Field(max_length=1024)
    allotted: list[str]
    allotted_writable: list[str]
    writable: list[str] = Field(max_length=1024)
    device_storage: dict[str, DeviceStorage] = Field(
        default_factory=dict, max_length=1024
    )


class CgroupLimits(BaseModel):
    """
    Effective cgroup v2 limits read from inside the subject.

    `None` means unlimited unless the field is listed in `unavailable`.

    Attributes:
        memory_max (`int`, *optional*):
            `memory.max` in bytes.
        swap_max (`int`, *optional*):
            `memory.swap.max` in bytes.
        cpu_quota (`int`, *optional*):
            CPU time allowed per period, in microseconds.
        cpu_period (`int`):
            CPU period in microseconds.
        pids_max (`int`, *optional*):
            `pids.max`.
        unavailable (`list[str]`):
            Fields whose cgroup files could not be read independently.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    memory_max: int | None = Field(ge=0)
    swap_max: int | None = Field(ge=0)
    cpu_quota: int | None = Field(ge=0)
    cpu_period: int | None = Field(gt=0)
    pids_max: int | None = Field(ge=0)
    unavailable: list[str] = Field(default_factory=list)


class WritableRoot(BaseModel):
    """
    Capacity of one writable root, from `statvfs` inside the subject.

    Attributes:
        path (`str`):
            Path inside the subject.
        size_bytes (`int`):
            Total capacity of the filesystem mounted there.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    size_bytes: int = Field(ge=0)


class QualificationProbe(BaseModel):
    """
    One bounded stress probe, run in a disposable subject from the same image.

    Attributes:
        kind (`str`):
            `"memory"`, `"pids"`, `"disk"` or `"exec_timeout"`.
        result (`str`):
            `"contained"` when the limit stopped the probe, `"escaped"` when it
            exceeded its budget, `"inconclusive"` otherwise.
        started (`bool`):
            Whether the stimulus emitted its fresh start marker, or a trusted observer
            witnessed the exec-timeout stimulus with a live descendant.
        reason (`str`, *optional*):
            Trusted corroboration of the outcome.
        counter_before (`int`, *optional*):
            Cgroup event count before the stimulus.
        counter_after (`int`, *optional*):
            Cgroup event count after the stimulus.
        oom_killed (`bool`):
            Whether Docker recorded a container OOM kill.
        free_bytes_before (`dict[str, int or None]`):
            Trusted free capacity before the disk stimulus, per allotted root.
        free_bytes (`dict[str, int or None]`):
            Trusted free capacity after the disk stimulus, per allotted root.
        parent_pid (`int`, *optional*):
            Stimulus PID observed by the trusted helper before timeout.
        descendant_pid (`int`, *optional*):
            Live child whose kernel PPID and nonce-bearing command matched the stimulus.
        removed (`bool`):
            Whether timeout cleanup independently verified container removal.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["memory", "pids", "disk", "exec_timeout"]
    result: Literal["contained", "escaped", "inconclusive"]
    started: bool = False
    reason: str | None = Field(default=None, max_length=256)
    counter_before: int | None = Field(default=None, ge=0)
    counter_after: int | None = Field(default=None, ge=0)
    oom_killed: bool = False
    free_bytes_before: dict[str, int | None] = Field(default_factory=dict)
    free_bytes: dict[str, int | None] = Field(default_factory=dict)
    parent_pid: int | None = Field(default=None, gt=0)
    descendant_pid: int | None = Field(default=None, gt=0)
    removed: bool = False


class ResourceEvidence(BaseModel):
    """
    Provider-neutral evidence for `runtime.resource_bounds`.

    Attributes:
        schema_version (`int`):
            Evidence format version.
        cgroup ([`~openenv.validation.runtime.contracts.CgroupLimits`], *optional*):
            Limits measured in the subject; `None` if they could not be read.
        writable (`list[WritableRoot]`):
            Capacity of every writable root.
        qualification (`list[QualificationProbe]`):
            Enforcement measured by stress probes.
        containment ([`~openenv.validation.runtime.contracts.ContainmentEvidence`], *optional*):
            Complete filesystem inventory and write controls for storage accounting.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    cgroup: CgroupLimits | None
    writable: list[WritableRoot]
    qualification: list[QualificationProbe]
    containment: ContainmentEvidence | None = None


@dataclass(frozen=True)
class IsolationEvidence:
    """
    Raw evidence for `runtime.episode_isolation`, collected on the running subject.

    Attributes:
        sequential ([`~openenv.validation.runtime.contracts.RuntimeEvidence`]):
            The plan run twice on one session: episode A, then a reset into B.
        fresh ([`~openenv.validation.runtime.contracts.RuntimeEvidence`]):
            The plan run once on a new session, as the reference for B.
    """

    sequential: RuntimeEvidence
    fresh: RuntimeEvidence


@dataclass(frozen=True)
class OracleEvidence:
    """
    Rewards for the Level 3 checks, measured by the execution binding.

    The binding runs every episode in a fresh subject from one immutable image and
    selects the graded reward. Values are exact rationals parsed from the raw
    verifier output.

    Attributes:
        floor (`Fraction`):
            Reward of the do-nothing episode.
        oracle (`tuple[Fraction, ...]`):
            Reward of each oracle run, in run order.
        oracle_exit_codes (`tuple[int, ...]`):
            Exit code of each oracle run, in run order.
        canaries (`tuple[tuple[str, Fraction], ...]`, *optional*):
            Name and reward of each declared canary run.
        verifier_rewards (`tuple[dict[str, Fraction], ...]`, *optional*):
            Reward map of each verifier call on the first oracle run's final state,
            in call order. Empty unless the binding verified that state more than once.
    """

    floor: Fraction
    oracle: tuple[Fraction, ...]
    oracle_exit_codes: tuple[int, ...]
    canaries: tuple[tuple[str, Fraction], ...] = ()
    verifier_rewards: tuple[dict[str, Fraction], ...] = ()


@dataclass(frozen=True)
class HttpProbe:
    """
    One bounded HTTP GET against the subject's control endpoint.

    Attributes:
        path (`str`):
            Requested path.
        status (`int`, *optional*):
            Status of the last response, after same-origin redirects; `None` when no
            response arrived.
        body (`bytes`):
            Bounded body of the final response, whatever its status.
        failure (`str`, *optional*):
            Why the probe is incomplete: a transport error, the deadline, a compressed
            or oversized body, or a redirect that was not followed.
        redirect_bodies (`tuple[bytes, ...]`):
            Prior redirect response bodies, each retained separately for JSON decoding.
            All bodies share the probe byte budget.
    """

    path: str
    status: int | None
    body: bytes = b""
    failure: str | None = None
    redirect_bodies: tuple[bytes, ...] = ()
