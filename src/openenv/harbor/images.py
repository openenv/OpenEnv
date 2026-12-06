"""Build, append, push, and verify OCI container images for Harbor tasks.

HF Sandbox (and other prebuilt-image Harbor runtimes) require each task's
``task.toml`` to set ``[environment].docker_image`` to an already-published,
publicly pullable ``linux/amd64`` image. This module provides a Spaces-free
workflow targeting standard OCI registries (Hugging Face Container Registry
``cr.hf.co``, GHCR, Docker Hub, private/local OCI v2 registries):

1. **Audit** each task's ``environment/`` directory for symlinks, unsafe
   ``COPY``/``ADD`` paths, verifier/solution leakage, and embedded credentials.
2. **Classify & deduplicate** environments by content hash:
   - Tasks with no ``environment/Dockerfile`` and an existing ``docker_image``
     only verify and digest-pin the shared image (Harbor uploads
     ``environment/`` at sandbox start).
   - Tasks whose ``Dockerfile`` is declarative ``COPY``/``WORKDIR``/``ENV``
     only (no ``RUN``) take the pure-Python **OCI layer append** fast path —
     no Docker daemon and no remote build VM, <1 s per task with full base
     layer deduplication.
   - Tasks whose ``Dockerfile`` runs ``RUN`` instructions build via either
     **Kaniko on Hugging Face Jobs** (``--builder kaniko``, no persistent VM
     or cluster) or **Docker Buildx** (``--builder docker``).
3. **Pin & verify** every resulting manifest as ``<repo>@sha256:<digest>``
   (confirming ``linux/amd64`` config and anonymous public pullability) and
   write ``[environment].docker_image`` into ``task.toml``.
"""

from __future__ import annotations

import base64
import copy
import dataclasses
import gzip
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from concurrent.futures import as_completed, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable
from urllib.parse import quote, urljoin, urlsplit

import httpx

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

from .tasks import _task_dirs_from_directory

DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
PINNED_IMAGE_RE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
DEFAULT_KANIKO_IMAGE = "ghcr.io/osscontainertools/kaniko:debug"
KANIKO_DIGEST_MARKER = "OPENENV_KANIKO_DIGEST="
HF_REGISTRY = "cr.hf.co"
HF_REGISTRY_REALM = "https://huggingface.co/api/registry/token"
_HF_REPO_SEGMENT_RE = re.compile(r"^[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?$")

_OCI_INDEX = "application/vnd.oci.image.index.v1+json"
_OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
_OCI_CONFIG = "application/vnd.oci.image.config.v1+json"
_OCI_LAYER_GZIP = "application/vnd.oci.image.layer.v1.tar+gzip"
_DOCKER_MANIFEST_LIST = "application/vnd.docker.distribution.manifest.list.v2+json"
_DOCKER_MANIFEST_V2 = "application/vnd.docker.distribution.manifest.v2+json"
_DOCKER_CONFIG = "application/vnd.docker.container.image.v1+json"
_DOCKER_LAYER_GZIP = "application/vnd.docker.image.rootfs.diff.tar.gzip"

_ACCEPT_MANIFEST = ", ".join(
    (
        _OCI_INDEX,
        _OCI_MANIFEST,
        _DOCKER_MANIFEST_LIST,
        _DOCKER_MANIFEST_V2,
    )
)

_COPY_ONLY_INSTRUCTIONS = frozenset(
    {"FROM", "WORKDIR", "ENV", "COPY", "LABEL", "ARG", "EXPOSE"}
)

_FHS_BASE_DIRS = frozenset(
    {
        "bin",
        "dev",
        "etc",
        "home",
        "lib",
        "lib64",
        "opt",
        "proc",
        "root",
        "run",
        "sbin",
        "srv",
        "sys",
        "tmp",
        "usr",
        "usr/local",
        "var",
        "var/tmp",
    }
)

_HEREDOC_RE = re.compile(
    r"<<(-?)\s*(?:\"([A-Za-z_][A-Za-z0-9_-]*)\"|'([A-Za-z_][A-Za-z0-9_-]*)'|([A-Za-z_][A-Za-z0-9_-]*))"
)

_CREDENTIAL_PATTERNS = (
    ("huggingface token", re.compile(rb"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github classic token", re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github fine-grained token", re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    (
        "private key",
        re.compile(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
    ),
)

_HIDDEN_VERIFIER_FILES = frozenset(
    {
        "test.sh",
        "grade.py",
        "contract.json",
        "test_driver.py",
        "test_results.py",
        "expected.json",
        "cases.json",
    }
)


class HarborImageError(RuntimeError):
    """Raised when auditing, building, pushing, or verifying a Harbor image fails."""


@dataclass(frozen=True)
class ImageRef:
    """Parsed OCI image reference."""

    registry: str
    display_registry: str
    repository: str
    tag: str | None = None
    digest: str | None = None

    @property
    def canonical_repo(self) -> str:
        return f"{self.display_registry}/{self.repository}"

    @property
    def reference(self) -> str:
        if self.digest:
            return self.digest
        return self.tag or "latest"

    def with_tag(self, tag: str) -> "ImageRef":
        return ImageRef(
            registry=self.registry,
            display_registry=self.display_registry,
            repository=self.repository,
            tag=tag,
            digest=None,
        )

    def pinned(self, digest: str) -> str:
        if not DIGEST_RE.fullmatch(digest):
            raise ValueError(f"Invalid OCI digest: {digest!r}")
        return f"{self.canonical_repo}@{digest}"

    def tagged(self, tag: str | None = None) -> str:
        chosen = tag or self.tag or "latest"
        return f"{self.canonical_repo}:{chosen}"


@dataclass(frozen=True)
class CopyOp:
    """One declarative Dockerfile COPY operation."""

    sources: tuple[str, ...]
    destination: str
    workdir: str
    uid: int = 0
    gid: int = 0
    explicit_workdir: bool = True


@dataclass(frozen=True)
class ParsedDockerfile:
    """Structured view of a Dockerfile for classification and OCI layer append."""

    base_image: str
    is_copy_only: bool
    reason: str
    copy_ops: tuple[CopyOp, ...] = ()
    workdir: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    exposed_ports: tuple[str, ...] = ()
    declared_dirs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedImage:
    """An immutable, verified linux/amd64 OCI image manifest."""

    image: str
    registry_digest: str
    index_digest: str | None
    config: dict[str, Any]
    public_pull_verified: bool = False
    tag: str | None = None


@dataclass(frozen=True)
class TaskImagePlan:
    """Planned image operation for a single Harbor task."""

    task_id: str
    task_dir: Path
    action: str  # "keep_pinned" | "verify_shared" | "oci_append" | "build"
    env_hash: str
    reason: str
    base_image: str | None = None
    existing_docker_image: str | None = None
    target_tag: str | None = None
    parsed_dockerfile: ParsedDockerfile | None = None
    context_files: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskImageReceipt:
    """Recorded build/verification result for one Harbor task."""

    task_id: str
    status: str  # "resolved" | "built_no_push" | "failed"
    action: str
    builder: str
    env_hash: str
    image: str | None = None
    registry_digest: str | None = None
    tag: str | None = None
    config: dict[str, Any] | None = None
    public_pull_verified: bool = False
    context_files: dict[str, str] = field(default_factory=dict)
    job_id: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_localhost(registry: str) -> bool:
    host = registry.split(":", 1)[0].lower()
    return host in {"localhost", "127.0.0.1", "[::1]", "::1"}


def _is_valid_hf_repository(repository: str) -> bool:
    parts = repository.split("/")
    return len(parts) == 2 and all(
        ".." not in part and _HF_REPO_SEGMENT_RE.fullmatch(part) is not None
        for part in parts
    )


def parse_image_ref(raw: str) -> ImageRef:
    """Parse an OCI image reference into normalized registry, repo, tag, and digest."""
    value = raw.strip()
    if not value or any(ch.isspace() for ch in value):
        raise ValueError(f"Invalid OCI image reference: {raw!r}")

    digest: str | None = None
    if "@" in value:
        value, digest = value.split("@", 1)
        if not DIGEST_RE.fullmatch(digest):
            raise ValueError(f"Invalid digest in image reference: {raw!r}")

    slash_idx = value.find("/")
    colon_idx = value.rfind(":")
    tag: str | None = None
    if colon_idx != -1 and colon_idx > slash_idx:
        tag = value[colon_idx + 1 :]
        value = value[:colon_idx]
        if not tag:
            raise ValueError(f"Empty tag in image reference: {raw!r}")

    parts = value.split("/")
    first = parts[0]
    if len(parts) == 1 or (
        "." not in first and ":" not in first and first != "localhost"
    ):
        display_registry = "docker.io"
        registry = "registry-1.docker.io"
        repository = f"library/{value}" if len(parts) == 1 else value
    else:
        raw_registry = first.lower()
        repository = "/".join(parts[1:])
        if raw_registry in {"docker.io", "index.docker.io", "registry-1.docker.io"}:
            display_registry = "docker.io"
            registry = "registry-1.docker.io"
            if repository and "/" not in repository:
                repository = f"library/{repository}"
        else:
            display_registry = raw_registry
            registry = raw_registry

    if not repository or repository.startswith("/") or "//" in repository:
        raise ValueError(f"Invalid repository path in image reference: {raw!r}")

    if display_registry == HF_REGISTRY and not _is_valid_hf_repository(repository):
        raise ValueError(
            f"Invalid {HF_REGISTRY} image reference {raw!r}: "
            f"expected lowercase '{HF_REGISTRY}/<namespace>/<name>'"
        )

    return ImageRef(
        registry=registry,
        display_registry=display_registry,
        repository=repository,
        tag=tag,
        digest=digest,
    )


def sanitize_tag(name: str, *, prefix: str = "") -> str:
    """Convert an arbitrary task ID into a valid OCI tag (<= 128 chars)."""
    raw = f"{prefix}{name}"
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).lstrip(".-")
    if not cleaned:
        cleaned = "task"
    if len(cleaned) <= 128 and cleaned == raw:
        return cleaned
    if len(cleaned) > 110:
        digest = _sha256_bytes(raw.encode("utf-8"))[:12]
        cleaned = f"{cleaned[:110].rstrip('.-')}-{digest}"
    elif cleaned != raw:
        digest = _sha256_bytes(raw.encode("utf-8"))[:8]
        cleaned = f"{cleaned[:118].rstrip('.-')}-{digest}"
    return cleaned[:128]


def discover_task_dirs(root: Path) -> list[tuple[str, Path]]:
    """Return sorted ``(task_id, task_dir)`` pairs for a task or dataset directory."""
    resolved = root.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Task or dataset directory does not exist: {root}")
    if (resolved / "task.toml").is_file():
        return [(resolved.name, resolved)]

    task_dirs = _task_dirs_from_directory(resolved, validate=False)
    valid = [p for p in task_dirs if (p / "task.toml").is_file()]
    if not valid:
        raise HarborImageError(f"No Harbor tasks (task.toml) found under {root}")

    base = resolved / "tasks" if (resolved / "tasks").is_dir() else resolved
    seen: set[str] = set()
    out: list[tuple[str, Path]] = []
    for task_dir in valid:
        rel = task_dir.relative_to(base).as_posix()
        task_id = rel.replace("/", "__") if "/" in rel else task_dir.name
        if task_id in seen:
            raise HarborImageError(f"Duplicate task ID discovered: {task_id}")
        seen.add(task_id)
        out.append((task_id, task_dir))
    return out


def _heredoc_end_index(raw_lines: list[str], start_idx: int, line: str) -> int | None:
    """Return the line index closing all heredocs on ``line``, or ``None`` if unmatched."""
    op = line.split(None, 1)[0].upper()
    if op not in {"RUN", "COPY", "ADD"} or "<<" not in line:
        return None
    specs = [
        (m.group(1) == "-", m.group(2) or m.group(3) or m.group(4))
        for m in _HEREDOC_RE.finditer(line)
    ]
    if not specs or not all(delim for _, delim in specs):
        return None
    idx = start_idx
    for strip_tabs, delim in specs:
        found = False
        while idx < len(raw_lines):
            candidate = raw_lines[idx].rstrip("\r\n")
            if strip_tabs:
                candidate = candidate.lstrip("\t")
            idx += 1
            if candidate == delim:
                found = True
                break
        if not found:
            return None
    return idx


def _join_dockerfile_lines(text: str) -> list[str]:
    """Join backslash-continued Dockerfile lines and strip comments, blanks, and heredoc bodies."""
    raw_lines = text.splitlines()
    logical: list[str] = []
    buf = ""
    idx = 0
    while idx < len(raw_lines):
        raw_line = raw_lines[idx]
        idx += 1
        stripped = raw_line.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if buf and stripped.startswith("#"):
            # Dockerfile parsers allow comment lines between continuations.
            continue
        if raw_line.rstrip().endswith("\\"):
            buf += raw_line.rstrip()[:-1] + " "
        else:
            buf += raw_line
            joined = buf.strip()
            buf = ""
            if joined:
                logical.append(joined)
                after_heredoc = _heredoc_end_index(raw_lines, idx, joined)
                if after_heredoc is not None:
                    idx = after_heredoc
    if buf.strip():
        logical.append(buf.strip())
    return logical


def _expand_args(value: str, args: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        return args.get(name, match.group(0))

    return re.sub(
        r"(?<!\\)(?:\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*))",
        replace,
        value,
    )


def _parse_chown(spec: str) -> tuple[int, int] | None:
    parts = spec.split(":", 1)
    uid_str = parts[0]
    gid_str = parts[1] if len(parts) == 2 else uid_str
    if uid_str.isdigit() and gid_str.isdigit():
        return int(uid_str), int(gid_str)
    return None


def _parse_kv_pairs(rest: str, args: dict[str, str]) -> dict[str, str]:
    tokens = shlex.split(rest)
    if not tokens:
        return {}
    if "=" in tokens[0]:
        out: dict[str, str] = {}
        for token in tokens:
            if "=" not in token:
                raise ValueError(f"Malformed KEY=VALUE pair: {rest!r}")
            key, val = token.split("=", 1)
            out[key] = _expand_args(val, args)
        return out
    # Legacy single-pair syntax: ENV KEY value with whitespace
    kv_parts = rest.strip().split(None, 1)
    key = kv_parts[0]
    val = kv_parts[1].strip() if len(kv_parts) > 1 else ""
    if val and val[0] in {'"', "'"}:
        parsed_vals = shlex.split(val)
        if len(parsed_vals) != 1:
            raise ValueError(f"Complex quoted legacy value: {rest!r}")
        val = parsed_vals[0]
    elif any(ch in val for ch in ('"', "'", "\\")):
        raise ValueError(f"Complex legacy value: {rest!r}")
    return {key: _expand_args(val, args)}


def _normalize_container_path(path: str, workdir: str) -> str:
    if path.startswith("/"):
        joined = PurePosixPath(path)
    else:
        joined = PurePosixPath(workdir) / path
    parts: list[str] = []
    for part in joined.parts:
        if part in {"", "/", "."}:
            continue
        if part == "..":
            if parts:
                parts.pop()
        else:
            parts.append(part)
    normalized = "/" + "/".join(parts)
    if path.endswith("/") and not normalized.endswith("/"):
        normalized += "/"
    return normalized


def classify_dockerfile(text: str) -> ParsedDockerfile:
    """Parse a Dockerfile and decide if pure-Python OCI layer append suffices."""
    instructions = _join_dockerfile_lines(text)
    if not instructions:
        raise HarborImageError("Dockerfile is empty")

    global_args: dict[str, str] = {}
    args: dict[str, str] = {}
    from_count = 0
    base_image: str | None = None
    is_copy_only = True
    reasons: list[str] = []
    escape_match = re.search(r"(?im)^\s*#\s*escape\s*=\s*(\S+)", text)
    if escape_match and escape_match.group(1) != "\\":
        is_copy_only = False
        reasons.append("custom escape directive")
    workdir = "/"
    explicit_workdir: str | None = None
    env: dict[str, str] = {}
    labels: dict[str, str] = {}
    exposed_ports: list[str] = []
    declared_dirs: list[str] = []
    copy_ops: list[CopyOp] = []

    for line in instructions:
        parts = line.split(None, 1)
        op = parts[0].upper()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if op == "ARG":
            target_args = global_args if from_count == 0 else args
            try:
                arg_tokens = shlex.split(rest)
            except ValueError:
                is_copy_only = False
                reasons.append("complex ARG")
                continue
            for tok in arg_tokens:
                if "=" in tok:
                    key, val = tok.split("=", 1)
                    scope = global_args if from_count == 0 else {**args, **env}
                    target_args[key] = _expand_args(val, scope)
                elif from_count > 0 and tok in global_args:
                    args[tok] = global_args[tok]
            continue

        if op == "FROM":
            from_count += 1
            tokens = shlex.split(rest)
            filtered: list[str] = []
            idx = 0
            while idx < len(tokens):
                tok = tokens[idx]
                if tok.startswith("--platform="):
                    idx += 1
                    continue
                if tok.upper() == "AS":
                    # Stage alias is fine for single-stage, multi-stage is caught by from_count > 1.
                    idx += 2
                    continue
                filtered.append(tok)
                idx += 1
            if not filtered:
                raise HarborImageError(f"Malformed FROM instruction: {line!r}")
            expanded = _expand_args(filtered[0], global_args)
            args = {}
            if "$" in expanded:
                is_copy_only = False
                reasons.append("unresolved variable in FROM")
            if from_count == 1:
                base_image = expanded
            else:
                is_copy_only = False
                reasons.append("multi-stage Dockerfile")
            continue

        if from_count == 0:
            raise HarborImageError(f"Instruction before FROM: {line!r}")

        if op not in _COPY_ONLY_INSTRUCTIONS:
            is_copy_only = False
            if op not in reasons:
                reasons.append(f"contains {op}")
            continue

        variables = {**args, **env}
        if op == "WORKDIR":
            try:
                wd_tokens = shlex.split(rest) if rest else []
            except ValueError:
                is_copy_only = False
                reasons.append("complex WORKDIR")
                continue
            if len(wd_tokens) > 1:
                is_copy_only = False
                reasons.append("complex WORKDIR")
                continue
            raw_wd = _expand_args(wd_tokens[0], variables) if wd_tokens else "/"
            if "$" in raw_wd:
                is_copy_only = False
                reasons.append("unresolved variable in WORKDIR")
            if explicit_workdir is None and not raw_wd.startswith("/"):
                is_copy_only = False
                reasons.append("relative WORKDIR before absolute WORKDIR")
            workdir = _normalize_container_path(raw_wd, workdir).rstrip("/") or "/"
            explicit_workdir = workdir
            cur_dir = ""
            for part in PurePosixPath(workdir.strip("/")).parts:
                if part in {"", "."}:
                    continue
                cur_dir = f"{cur_dir}/{part}" if cur_dir else part
                if cur_dir not in declared_dirs:
                    declared_dirs.append(cur_dir)
        elif op == "ENV":
            try:
                parsed_env = _parse_kv_pairs(rest, variables)
            except ValueError:
                is_copy_only = False
                reasons.append("complex ENV")
                continue
            if any("$" in val for val in parsed_env.values()):
                is_copy_only = False
                reasons.append("unresolved variable in ENV")
            env.update(parsed_env)
        elif op == "LABEL":
            try:
                parsed_labels = _parse_kv_pairs(rest, variables)
            except ValueError:
                is_copy_only = False
                reasons.append("complex LABEL")
                continue
            if any("$" in val for val in parsed_labels.values()):
                is_copy_only = False
                reasons.append("unresolved variable in LABEL")
            labels.update(parsed_labels)
        elif op == "EXPOSE":
            try:
                expose_tokens = shlex.split(rest)
            except ValueError:
                is_copy_only = False
                reasons.append("complex EXPOSE")
                continue
            if not expose_tokens:
                is_copy_only = False
                reasons.append("complex EXPOSE")
                continue
            for raw_port in expose_tokens:
                expanded_port = _expand_args(raw_port, variables)
                if "$" in expanded_port or "-" in expanded_port:
                    is_copy_only = False
                    reasons.append("complex EXPOSE")
                    continue
                port_num, _, proto = expanded_port.partition("/")
                proto_norm = (proto or "tcp").lower()
                if (
                    not port_num.isdigit()
                    or not (1 <= int(port_num) <= 65535)
                    or proto_norm not in {"tcp", "udp", "sctp"}
                ):
                    is_copy_only = False
                    reasons.append("complex EXPOSE")
                    continue
                port_key = f"{int(port_num)}/{proto_norm}"
                if port_key not in exposed_ports:
                    exposed_ports.append(port_key)
        elif op == "COPY":
            uid, gid = 0, 0
            copy_rest = rest
            # Strip leading COPY flags like --chown=... or --from=...
            flag_tokens: list[str] = []
            while copy_rest.startswith("--"):
                flag_parts = copy_rest.split(None, 1)
                flag_tokens.append(flag_parts[0])
                copy_rest = flag_parts[1].lstrip() if len(flag_parts) > 1 else ""

            unsupported_flag = False
            for flag in flag_tokens:
                if flag.startswith("--chown="):
                    parsed_ids = _parse_chown(flag.split("=", 1)[1])
                    if parsed_ids is None:
                        is_copy_only = False
                        unsupported_flag = True
                        reasons.append(f"non-numeric {flag}")
                    else:
                        uid, gid = parsed_ids
                elif flag.startswith("--chmod="):
                    is_copy_only = False
                    unsupported_flag = True
                    reasons.append("COPY --chmod")
                else:
                    is_copy_only = False
                    unsupported_flag = True
                    reasons.append(f"COPY {flag.split('=', 1)[0]}")

            if copy_rest.startswith("["):
                try:
                    items = json.loads(copy_rest)
                except json.JSONDecodeError as exc:
                    raise HarborImageError(
                        f"Invalid JSON COPY syntax: {line!r}"
                    ) from exc
                if not isinstance(items, list) or len(items) < 2:
                    raise HarborImageError(f"Malformed COPY instruction: {line!r}")
                items = [_expand_args(str(item), variables) for item in items]
            else:
                try:
                    raw_items = shlex.split(copy_rest)
                except ValueError as exc:
                    raise HarborImageError(
                        f"Malformed COPY instruction: {line!r}"
                    ) from exc
                items = [_expand_args(tok, variables) for tok in raw_items]
                if len(items) < 2:
                    raise HarborImageError(f"Malformed COPY instruction: {line!r}")

            if any(source.startswith("<<") for source in items[:-1]):
                is_copy_only = False
                unsupported_flag = True
                reasons.append("COPY heredoc")

            if any("$" in item for item in items):
                is_copy_only = False
                unsupported_flag = True
                reasons.append("unresolved variable in COPY")

            if any(
                "**" in PurePosixPath(source.lstrip("/")).parts for source in items[:-1]
            ):
                is_copy_only = False
                unsupported_flag = True
                reasons.append("recursive '**' COPY glob")

            if not unsupported_flag:
                copy_ops.append(
                    CopyOp(
                        sources=tuple(items[:-1]),
                        destination=items[-1],
                        workdir=workdir,
                        uid=uid,
                        gid=gid,
                        explicit_workdir=explicit_workdir is not None,
                    )
                )

    if base_image is None:
        raise HarborImageError("Dockerfile is missing a FROM instruction")

    reason = (
        "declarative COPY/WORKDIR/ENV only (OCI layer append)"
        if is_copy_only
        else "; ".join(reasons)
    )
    return ParsedDockerfile(
        base_image=base_image,
        is_copy_only=is_copy_only,
        reason=reason,
        copy_ops=tuple(copy_ops),
        workdir=explicit_workdir,
        env=env,
        labels=labels,
        exposed_ports=tuple(exposed_ports),
        declared_dirs=tuple(declared_dirs),
    )


def audit_environment(
    task_dir: Path,
    *,
    extra_dockerfile: str | None = None,
) -> dict[str, str]:
    """Audit a task's ``environment/`` directory before building/pushing a public image.

    Returns a mapping of relative POSIX paths in ``environment/`` to their SHA-256
    hex digests. Raises ``HarborImageError`` on any safety or leakage violation.
    """
    env_dir = task_dir / "environment"
    if env_dir.is_symlink():
        raise HarborImageError(
            f"{task_dir.name}: environment audit failed: symlink in environment/: ."
        )
    if not env_dir.is_dir():
        return {}

    problems: list[str] = []
    file_hashes: dict[str, str] = {}
    env_blobs: dict[str, bytes] = {}

    for path in sorted(env_dir.rglob("*")):
        rel = path.relative_to(env_dir).as_posix()
        if path.is_symlink():
            problems.append(f"symlink in environment/: {rel}")
            continue
        if path.is_dir():
            continue
        data = path.read_bytes()
        file_hashes[rel] = _sha256_bytes(data)
        env_blobs[rel] = data
        for label, pattern in _CREDENTIAL_PATTERNS:
            if pattern.search(data):
                problems.append(f"possible {label} in environment/{rel}")

    dockerfile_path = env_dir / "Dockerfile"
    if dockerfile_path.is_file():
        df_text = dockerfile_path.read_text(encoding="utf-8")
        if extra_dockerfile:
            df_text = df_text.rstrip() + "\n" + extra_dockerfile.strip() + "\n"
        for line in _join_dockerfile_lines(df_text):
            parts = line.split(None, 1)
            op = parts[0].upper()
            if op not in {"COPY", "ADD"} or len(parts) < 2:
                continue
            rest = parts[1].strip()
            flags: list[str] = []
            while rest.startswith("--"):
                flag_parts = rest.split(None, 1)
                flags.append(flag_parts[0])
                rest = flag_parts[1].lstrip() if len(flag_parts) > 1 else ""
            has_from_stage = any(f.startswith("--from=") for f in flags)
            try:
                items = json.loads(rest) if rest.startswith("[") else shlex.split(rest)
            except (json.JSONDecodeError, ValueError):
                items = rest.split()
            for src in items[:-1]:
                src_str = str(src)
                if src_str.startswith("<<"):
                    continue
                if op == "ADD" and src_str.startswith(("http://", "https://")):
                    problems.append(f"remote URL in ADD instruction: {src_str}")
                posix = PurePosixPath(src_str)
                if ".." in posix.parts:
                    problems.append(f"parent traversal in {op}: {src_str}")
                if (
                    not has_from_stage
                    and posix.parts
                    and posix.parts[0] in {"tests", "solution"}
                ):
                    problems.append(f"Dockerfile {op} references {posix.parts[0]}/")

    # Check against hidden verifier/solution files if present alongside environment/.
    tests_dir = task_dir / "tests"
    if tests_dir.is_dir():
        hidden_digests: dict[str, str] = {}
        for name in _HIDDEN_VERIFIER_FILES:
            candidate = tests_dir / name
            if candidate.is_file() and not candidate.is_symlink():
                raw = candidate.read_bytes()
                if len(raw) >= 32:
                    hidden_digests[_sha256_bytes(raw)] = f"tests/{name}"
        for rel, digest in file_hashes.items():
            if digest in hidden_digests:
                problems.append(
                    f"environment/{rel} matches hidden {hidden_digests[digest]}"
                )

    solution_dir = task_dir / "solution"
    if solution_dir.is_dir():
        sol_digests: dict[str, str] = {}
        for p in sorted(solution_dir.rglob("*")):
            if p.is_file() and not p.is_symlink():
                raw = p.read_bytes()
                if len(raw) >= 16:
                    sol_digests[_sha256_bytes(raw)] = (
                        "solution/" + p.relative_to(solution_dir).as_posix()
                    )
        for rel, digest in file_hashes.items():
            if digest in sol_digests:
                problems.append(f"environment/{rel} matches {sol_digests[digest]}")

    if problems:
        raise HarborImageError(
            f"{task_dir.name}: environment audit failed: {'; '.join(problems)}"
        )
    return file_hashes


def _context_sources(dockerfile_text: str) -> list[str] | None:
    """Return literal context sources, or None when the syntax is ambiguous."""
    if re.search(r"(?im)^\s*#\s*(?:escape|syntax)\s*=", dockerfile_text):
        return None

    sources: list[str] = []
    for raw_line in dockerfile_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "<<" in line or line.endswith("\\"):
            return None
        op, rest = (line.split(None, 1) + [""])[:2]
        op = op.upper()
        if op == "ONBUILD" or (op == "RUN" and "--mount" in rest):
            return None
        if op not in {"COPY", "ADD"}:
            continue

        if rest.startswith("--"):
            return None
        try:
            if rest.startswith("["):
                items = json.loads(rest)
            elif any(char in rest for char in ("\\", '"', "'")):
                return None
            else:
                items = rest.split()
        except ValueError:
            return None
        if len(items) < 2 or not all(isinstance(item, str) and item for item in items):
            return None
        for source in items[:-1]:
            if any(char in source for char in "$*?[\\") or "://" in source:
                return None
            sources.append(source)
    return sources


def compute_environment_hash(
    task_dir: Path,
    *,
    extra_dockerfile: str | None = None,
    existing_docker_image: str | None = None,
    assume_static_context: bool = False,
) -> str:
    """Hash the context, optionally limiting it to literal Dockerfile inputs."""
    env_dir = (task_dir / "environment").resolve()
    digest = hashlib.sha256()
    if extra_dockerfile:
        digest.update(b"EXTRA_DOCKERFILE\0")
        digest.update(extra_dockerfile.strip().encode("utf-8") + b"\0")
    if not env_dir.is_dir() or not (env_dir / "Dockerfile").is_file():
        digest.update(b"SHARED_IMAGE\0")
        digest.update((existing_docker_image or "").encode("utf-8") + b"\0")
        return digest.hexdigest()

    dockerfile = env_dir / "Dockerfile"
    paths = None
    if assume_static_context:
        text = dockerfile.read_text(encoding="utf-8")
        if extra_dockerfile:
            text = text.rstrip() + "\n" + extra_dockerfile.strip() + "\n"
        sources = _context_sources(text)
        if sources is not None:
            paths = {
                dockerfile,
                env_dir / ".dockerignore",
                env_dir / "Dockerfile.dockerignore",
            } & set(env_dir.iterdir())
            try:
                for source in sources:
                    for match in _resolve_copy_sources(env_dir, source):
                        paths.add(match)
                        if match.is_dir():
                            paths.update(match.rglob("*"))
            except HarborImageError:
                paths = None
    if paths is None:
        paths = set(env_dir.rglob("*"))
    for path in sorted(paths):
        if path.is_dir() or path.is_symlink():
            continue
        rel = path.relative_to(env_dir).as_posix()
        mode = 0o755 if (path.stat().st_mode & 0o111) else 0o644
        raw = path.read_bytes()
        digest.update(f"{rel}\0{mode:o}\0".encode("utf-8"))
        digest.update(hashlib.sha256(raw).digest())
    return digest.hexdigest()


def _read_docker_config_auth(registry: str) -> tuple[str, str] | None:
    """Read inline Basic auth from ~/.docker/config.json if present."""
    config_path = (
        Path(os.environ.get("DOCKER_CONFIG", str(Path.home() / ".docker")))
        / "config.json"
    )
    if not config_path.is_file():
        return None
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    auths = data.get("auths") or {}
    candidates = [
        registry,
        f"https://{registry}",
        f"https://{registry}/v1/",
        f"https://{registry}/v2/",
    ]
    if registry in {"registry-1.docker.io", "docker.io"}:
        candidates.extend(
            [
                "https://index.docker.io/v1/",
                "index.docker.io",
                "docker.io",
                "registry-1.docker.io",
            ]
        )
    for host in candidates:
        entry = auths.get(host)
        if isinstance(entry, dict) and entry.get("auth"):
            try:
                decoded = base64.b64decode(entry["auth"]).decode("utf-8")
                if ":" in decoded:
                    user, pwd = decoded.split(":", 1)
                    return user, pwd
            except Exception:  # noqa: BLE001
                continue
    return None


def resolve_registry_credentials(
    registry: str,
    *,
    username: str | None = None,
    password: str | None = None,
    registry_scoped: bool = True,
) -> tuple[str, str] | None:
    """Resolve registry credentials from explicit args, env vars, or Docker config.

    Explicit arguments and the registry-agnostic ``REGISTRY_*`` variables are only
    used when ``registry_scoped`` is true, i.e. when ``registry`` is the push target.
    """
    if not registry_scoped:
        username = password = None
    if username and password:
        return username, password

    if password:
        if registry == HF_REGISTRY:
            return username or "hf", password
        if registry == "ghcr.io":
            user = (
                username
                or os.environ.get("GHCR_USERNAME")
                or os.environ.get("GITHUB_ACTOR")
                or os.environ.get("GITHUB_USER")
                or "x-access-token"
            )
            return user, password
        if registry in {"registry-1.docker.io", "docker.io"}:
            user = username or os.environ.get("DOCKER_USERNAME")
            if user:
                return user, password

    if registry_scoped:
        env_user = (
            username
            or os.environ.get("OPENENV_REGISTRY_USERNAME")
            or os.environ.get("REGISTRY_USERNAME")
        )
        env_pass = (
            password
            or os.environ.get("OPENENV_REGISTRY_PASSWORD")
            or os.environ.get("REGISTRY_PASSWORD")
        )
        if env_user and env_pass:
            return env_user, env_pass

    if registry == "ghcr.io":
        token = (
            password
            or os.environ.get("GHCR_TOKEN")
            or os.environ.get("CR_PAT")
            or os.environ.get("GITHUB_TOKEN")
        )
        user = (
            username
            or os.environ.get("GHCR_USERNAME")
            or os.environ.get("GITHUB_ACTOR")
            or os.environ.get("GITHUB_USER")
            or "x-access-token"
        )
        if token:
            return user, token
    elif registry in {"registry-1.docker.io", "docker.io"}:
        user = username or os.environ.get("DOCKER_USERNAME")
        pwd = (
            password
            or os.environ.get("DOCKER_PASSWORD")
            or os.environ.get("DOCKER_TOKEN")
        )
        if user and pwd:
            return user, pwd
    elif registry == HF_REGISTRY:
        from huggingface_hub import get_token

        token = password or os.environ.get("HF_TOKEN") or get_token()
        user = username or "hf"
        if token:
            return user, token

    return _read_docker_config_auth(registry)


def ensure_hf_container_repo(
    repository: str,
    *,
    private: bool | None = None,
    token: str | None = None,
    session: Any | None = None,
    endpoint: str | None = None,
) -> str:
    """
    Create a container repository on Hugging Face Hub if it does not exist.

    Matches `hf containers create --exist-ok`: posts to `/api/containers/<namespace>/<name>`,
    leaves visibility unset when `private` is `None` so the namespace default applies, and
    accepts HTTP 409 when the repository already exists. Like `HfApi.create_repo(exist_ok=True)`,
    it also accepts HTTP 401, 402 and 403 when the repository exists, so a token that can push
    but cannot create repositories still works.

    Args:
        repository (`str`):
            Lowercase `<namespace>/<name>` repository path on `cr.hf.co`.
        private (`bool`, *optional*):
            Repository visibility when created. Unset uses the namespace default.
        token (`str`, *optional*):
            Hugging Face write token. Falls back to `$HF_TOKEN` or `hf auth login`.
        session (`Any`, *optional*):
            HTTP session override for testing.
        endpoint (`str`, *optional*):
            Hub endpoint URL override.

    Returns:
        `str`: Hub URL of the container repository.
    """
    from huggingface_hub import constants, get_token
    from huggingface_hub.errors import HfHubHTTPError
    from huggingface_hub.utils import build_hf_headers, get_session, hf_raise_for_status

    if not _is_valid_hf_repository(repository):
        raise ValueError(
            f"Invalid {HF_REGISTRY} repository {repository!r}: "
            "expected lowercase '<namespace>/<name>'"
        )
    namespace = repository.split("/", 1)[0]
    resolved_token = token or os.environ.get("HF_TOKEN") or get_token()
    if not resolved_token:
        raise HarborImageError(
            f"Cannot create or push to {HF_REGISTRY}/{repository} without a Hugging Face token: "
            "run `hf auth login` or set HF_TOKEN."
        )
    body: dict[str, Any] = {}
    if private is not None:
        body["private"] = private
    hub_endpoint = (endpoint or constants.ENDPOINT).rstrip("/")
    http_session = session or get_session()
    api_url = f"{hub_endpoint}/api/containers/{repository}"
    headers = build_hf_headers(token=resolved_token)
    try:
        resp = http_session.post(api_url, headers=headers, json=body)
        if resp.status_code in {401, 402, 403}:
            existing = http_session.get(api_url, headers=headers)
            if existing.status_code == 200:
                return f"{hub_endpoint}/containers/{repository}"
            # OCI names are lowercase, but Hub's creation API requires the
            # canonical account casing. Retry only for an authenticated match.
            if resp.status_code == 403:
                identity = http_session.get(
                    f"{hub_endpoint}/api/whoami-v2", headers=headers
                )
                if identity.status_code == 200:
                    account = identity.json()
                    names = [account.get("name")] + [
                        org.get("name") for org in account.get("orgs", [])
                    ]
                    canonical = next(
                        (name for name in names if name and name.lower() == namespace),
                        None,
                    )
                    if canonical and canonical != namespace:
                        repo_name = repository.split("/", 1)[1]
                        resp = http_session.post(
                            f"{hub_endpoint}/api/containers/{canonical}/{repo_name}",
                            headers=headers,
                            json=body,
                        )
    except Exception as exc:
        raise HarborImageError(
            f"Could not reach Hugging Face Hub to create {HF_REGISTRY}/{repository} "
            f"({type(exc).__name__})"
        ) from exc
    if resp.status_code != 409:
        try:
            hf_raise_for_status(resp)
        except (HfHubHTTPError, httpx.HTTPStatusError) as exc:
            if resp.status_code in {401, 403}:
                raise HarborImageError(
                    f"Could not create container repository {HF_REGISTRY}/{repository} "
                    f"(HTTP {resp.status_code}): check that your Hugging Face token has write "
                    f"access to '{namespace}' and that Container Repos are enabled in Hub Account settings."
                ) from exc
            if resp.status_code == 404:
                raise HarborImageError(
                    f"Could not create container repository {HF_REGISTRY}/{repository} "
                    f"(HTTP 404): check that namespace '{namespace}' exists and Container Repos are enabled."
                ) from exc
            raise HarborImageError(
                f"Could not create container repository {HF_REGISTRY}/{repository} "
                f"(HTTP {resp.status_code})"
            ) from exc
    try:
        url = resp.json().get("url")
    except (ValueError, AttributeError):
        url = None
    return url or f"{hub_endpoint}/containers/{repository}"


def build_docker_config_json(registry: str, username: str, password: str) -> bytes:
    """Build a minimal Docker ``config.json`` with Basic auth for one registry."""
    host = (
        "https://index.docker.io/v1/"
        if registry == "registry-1.docker.io"
        else registry
    )
    encoded = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    payload = {"auths": {host: {"auth": encoded}}}
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _parse_www_authenticate(header: str) -> tuple[str, dict[str, str]]:
    header = header.strip()
    if " " not in header:
        return header.lower(), {}
    scheme, rest = header.split(" ", 1)
    fields = dict(re.findall(r'(\w+)="([^"]*)"', rest))
    return scheme.lower(), fields


class OCIRegistryClient:
    """Minimal OCI Distribution v2 client for manifest verification and layer append."""

    def __init__(
        self,
        *,
        http: httpx.Client | None = None,
        username: str | None = None,
        password: str | None = None,
        anonymous: bool = False,
        credential_registry: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._credential_registry = credential_registry
        self._owns_http = http is None
        self._http = http or httpx.Client(timeout=timeout, follow_redirects=False)
        self._username = None if anonymous else username
        self._password = None if anonymous else password
        self._anonymous = anonymous
        self._tokens: dict[tuple[str, str], str] = {}
        self._token_expiries: dict[tuple[str, str], float] = {}
        self._token_lock = threading.Lock()

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> "OCIRegistryClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _base_url(self, registry: str) -> str:
        scheme = "http" if _is_localhost(registry) else "https"
        return f"{scheme}://{registry}"

    def _credentials_for(self, registry: str) -> tuple[str, str] | None:
        if self._anonymous:
            return None
        return resolve_registry_credentials(
            registry,
            username=self._username,
            password=self._password,
            registry_scoped=self._credential_registry in {None, registry},
        )

    def _send_with_redirects(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        content: bytes | None = None,
        params: dict[str, str] | list[tuple[str, str]] | None = None,
        auth: httpx.Auth | None = None,
    ) -> httpx.Response:
        cur_method = method
        cur_url = url
        cur_headers = dict(headers or {})
        cur_content = content
        cur_params = params
        cur_auth = auth
        for _ in range(8):
            parsed = urlsplit(cur_url)
            if parsed.scheme not in {"https", "http"} or (
                parsed.scheme == "http" and not _is_localhost(parsed.netloc)
            ):
                raise HarborImageError(f"Refusing insecure registry URL: {cur_url}")
            req = self._http.build_request(
                cur_method,
                cur_url,
                headers=cur_headers,
                content=cur_content,
                params=cur_params,
            )
            resp = self._http.send(req, auth=cur_auth, follow_redirects=False)
            if resp.status_code not in {301, 302, 303, 307, 308}:
                return resp
            location = resp.headers.get("Location")
            if not location:
                return resp
            dest = urljoin(cur_url, location)
            if urlsplit(dest).netloc != parsed.netloc:
                cur_headers.pop("Authorization", None)
                cur_auth = None
            if resp.status_code == 303 and cur_method not in {"GET", "HEAD"}:
                cur_method = "GET"
                cur_content = None
            cur_url = dest
            cur_params = None
        raise HarborImageError(f"Too many redirects requesting {url}")

    def _send_once_or_retry(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        content: bytes | None = None,
        params: dict[str, str] | list[tuple[str, str]] | None = None,
        auth: httpx.Auth | None = None,
    ) -> httpx.Response:
        attempts = 4 if method in {"GET", "HEAD"} else 1
        backoff = 0.25
        for attempt in range(attempts):
            resp = self._send_with_redirects(
                method,
                url,
                headers=headers,
                content=content,
                params=params,
                auth=auth,
            )
            if attempt + 1 >= attempts or resp.status_code not in {429, 502, 503, 504}:
                return resp
            retry_after = resp.headers.get("Retry-After", "").strip()
            if retry_after.isascii() and retry_after.isdigit():
                wait = float(retry_after)
                if wait > 30.0:
                    return resp
            else:
                wait = backoff
                backoff *= 2
            time.sleep(wait)
        return resp  # pragma: no cover

    def _request(
        self,
        method: str,
        registry: str,
        path_or_url: str,
        *,
        scope_key: str,
        headers: dict[str, str] | None = None,
        content: bytes | None = None,
        params: dict[str, str] | list[tuple[str, str]] | None = None,
    ) -> httpx.Response:
        url = (
            path_or_url
            if path_or_url.startswith(("http://", "https://"))
            else f"{self._base_url(registry)}{path_or_url}"
        )
        req_headers = dict(headers or {})
        token_cache_key = (registry, scope_key)
        is_registry_url = urlsplit(url).netloc.lower() == registry.lower()
        cached: str | None = None
        if is_registry_url:
            with self._token_lock:
                exp = self._token_expiries.get(token_cache_key)
                if exp is not None and time.monotonic() >= exp:
                    self._tokens.pop(token_cache_key, None)
                    self._token_expiries.pop(token_cache_key, None)
                cached = self._tokens.get(token_cache_key)
            if cached:
                req_headers["Authorization"] = cached

        resp = self._send_once_or_retry(
            method, url, headers=req_headers, content=content, params=params
        )
        if resp.status_code != 401 or not is_registry_url:
            return resp

        if cached is not None:
            with self._token_lock:
                if self._tokens.get(token_cache_key) == cached:
                    self._tokens.pop(token_cache_key, None)
                    self._token_expiries.pop(token_cache_key, None)

        challenge = resp.headers.get("WWW-Authenticate", "")
        scheme, fields = _parse_www_authenticate(challenge)
        creds = self._credentials_for(registry)

        if scheme == "basic":
            if not creds or registry == HF_REGISTRY:
                return resp
            encoded = base64.b64encode(f"{creds[0]}:{creds[1]}".encode("utf-8")).decode(
                "ascii"
            )
            auth_header = f"Basic {encoded}"
            with self._token_lock:
                self._tokens[token_cache_key] = auth_header
                self._token_expiries.pop(token_cache_key, None)
            req_headers["Authorization"] = auth_header
            return self._send_once_or_retry(
                method, url, headers=req_headers, content=content, params=params
            )

        if scheme != "bearer" or "realm" not in fields:
            return resp

        realm = fields["realm"]
        realm_parsed = urlsplit(realm)
        if realm_parsed.scheme not in {"https", "http"} or (
            realm_parsed.scheme == "http" and not _is_localhost(realm_parsed.netloc)
        ):
            raise HarborImageError(f"Refusing insecure token realm URL: {realm}")

        send_creds = creds
        if send_creds is not None:
            realm_host = (realm_parsed.hostname or "").lower()
            if registry == HF_REGISTRY:
                if realm != HF_REGISTRY_REALM:
                    raise HarborImageError(
                        f"Refusing to send Hugging Face token to unexpected realm: {realm}"
                    )
            elif not _is_localhost(registry) and (
                realm_host in {"huggingface.co", "hf.co"}
                or realm_host.endswith((".huggingface.co", ".hf.co"))
            ):
                send_creds = None

        token_params: list[tuple[str, str]] = []
        if "service" in fields:
            token_params.append(("service", fields["service"]))
        scope = fields.get("scope", "")
        if scope_key.startswith("push:") and ":pull:" not in scope_key:
            repo_name = scope_key.split(":", 1)[1]
            if not scope or scope == f"repository:{repo_name}:pull":
                scope = f"repository:{repo_name}:pull,push"
        for scope_item in scope.split():
            token_params.append(("scope", scope_item))

        token_req = self._http.build_request("GET", realm, params=token_params)
        auth_resp = self._http.send(
            token_req,
            auth=httpx.BasicAuth(send_creds[0], send_creds[1]) if send_creds else None,
            follow_redirects=False,
        )
        if auth_resp.status_code != 200:
            return resp
        payload = auth_resp.json()
        bearer = payload.get("token") or payload.get("access_token")
        if not bearer:
            return resp
        auth_header = f"Bearer {bearer}"
        expires_in = payload.get("expires_in")
        ttl: float | None = None
        if (
            not isinstance(expires_in, bool)
            and isinstance(expires_in, (int, float))
            and expires_in > 0
        ):
            ttl = time.monotonic() + min(
                float(expires_in), max(10.0, float(expires_in) - 30.0)
            )
        with self._token_lock:
            self._tokens[token_cache_key] = auth_header
            if ttl is not None:
                self._token_expiries[token_cache_key] = ttl
            else:
                self._token_expiries.pop(token_cache_key, None)
        req_headers["Authorization"] = auth_header
        return self._send_once_or_retry(
            method, url, headers=req_headers, content=content, params=params
        )

    def _get_manifest_raw(
        self, ref: ImageRef, reference: str | None = None
    ) -> tuple[str, bytes, str]:
        target_ref = reference or ref.reference
        resp = self._request(
            "GET",
            ref.registry,
            f"/v2/{ref.repository}/manifests/{target_ref}",
            scope_key=f"pull:{ref.repository}",
            headers={"Accept": _ACCEPT_MANIFEST},
        )
        if resp.status_code != 200:
            raise HarborImageError(
                f"Failed to read manifest {ref.canonical_repo}:{target_ref} "
                f"(HTTP {resp.status_code})"
            )
        raw = resp.content
        computed = f"sha256:{_sha256_bytes(raw)}"
        header_digest = resp.headers.get("Docker-Content-Digest")
        if header_digest and header_digest != computed:
            raise HarborImageError(
                f"Manifest digest mismatch for {ref.canonical_repo}: "
                f"header={header_digest} computed={computed}"
            )
        if DIGEST_RE.fullmatch(target_ref) and target_ref != computed:
            raise HarborImageError(
                f"Pinned manifest digest mismatch for {ref.canonical_repo}@{target_ref}"
            )
        media_type = resp.headers.get("Content-Type", "").split(";", 1)[0].strip()
        return computed, raw, media_type

    def _get_blob(self, ref: ImageRef, digest: str) -> bytes:
        resp = self._request(
            "GET",
            ref.registry,
            f"/v2/{ref.repository}/blobs/{digest}",
            scope_key=f"pull:{ref.repository}",
        )
        if resp.status_code != 200:
            raise HarborImageError(
                f"Failed to read blob {ref.canonical_repo}@{digest} "
                f"(HTTP {resp.status_code})"
            )
        raw = resp.content
        if f"sha256:{_sha256_bytes(raw)}" != digest:
            raise HarborImageError(
                f"Blob digest mismatch for {ref.canonical_repo}@{digest}"
            )
        return raw

    def resolve_linux_amd64(
        self, image: str | ImageRef
    ) -> tuple[ResolvedImage, dict[str, Any], dict[str, Any]]:
        """Resolve an image reference to a verified linux/amd64 manifest & config."""
        ref = parse_image_ref(image) if isinstance(image, str) else image
        digest, raw, media_type = self._get_manifest_raw(ref)
        document = json.loads(raw)
        index_digest: str | None = None

        if "manifests" in document:
            index_digest = digest
            matches = [
                child
                for child in (document.get("manifests") or [])
                if (child.get("platform") or {}).get("os") == "linux"
                and (child.get("platform") or {}).get("architecture") == "amd64"
                and not (child.get("annotations") or {}).get(
                    "vnd.docker.reference.type"
                )
            ]
            if not matches:
                raise HarborImageError(
                    f"Image {ref.canonical_repo}:{ref.reference} has no linux/amd64 manifest"
                )
            child = matches[0]
            digest, raw, media_type = self._get_manifest_raw(ref, child["digest"])
            if "size" in child and len(raw) != child["size"]:
                raise HarborImageError("Child manifest size mismatch")
            document = json.loads(raw)

        if document.get("schemaVersion") != 2 or "config" not in document:
            raise HarborImageError(
                f"Schema-2 OCI/Docker manifest required for {ref.canonical_repo}"
            )
        if not document.get("mediaType") and media_type:
            document["mediaType"] = media_type

        config_desc = document["config"]
        config_raw = self._get_blob(ref, config_desc["digest"])
        if len(config_raw) != config_desc["size"]:
            raise HarborImageError("Image config blob size mismatch")
        config_doc = json.loads(config_raw)
        if config_doc.get("os") != "linux" or config_doc.get("architecture") != "amd64":
            raise HarborImageError(
                f"Image {ref.canonical_repo}@{digest} is "
                f"{config_doc.get('os')}/{config_doc.get('architecture')}, expected linux/amd64"
            )

        resolved = ResolvedImage(
            image=ref.pinned(digest),
            registry_digest=digest,
            index_digest=index_digest,
            config={
                "digest": config_desc["digest"],
                "sha256": _sha256_bytes(config_raw),
                "os": "linux",
                "architecture": "amd64",
            },
            public_pull_verified=self._anonymous,
            tag=ref.tag,
        )
        return resolved, document, config_doc

    def _blob_exists(self, ref: ImageRef, digest: str) -> bool:
        resp = self._request(
            "HEAD",
            ref.registry,
            f"/v2/{ref.repository}/blobs/{digest}",
            scope_key=f"pull:{ref.repository}",
        )
        return resp.status_code == 200

    def _mount_blob(self, target: ImageRef, source: ImageRef, digest: str) -> bool:
        if target.registry != source.registry:
            return False
        resp = self._request(
            "POST",
            target.registry,
            f"/v2/{target.repository}/blobs/uploads/",
            scope_key=f"push:{target.repository}:pull:{source.repository}",
            params={"mount": digest, "from": source.repository},
        )
        return resp.status_code == 201

    def _upload_blob(self, target: ImageRef, digest: str, data: bytes) -> None:
        if self._blob_exists(target, digest):
            return
        init = self._request(
            "POST",
            target.registry,
            f"/v2/{target.repository}/blobs/uploads/",
            scope_key=f"push:{target.repository}",
        )
        if init.status_code not in {202, 201}:
            raise HarborImageError(
                f"Failed to initiate blob upload to {target.canonical_repo} "
                f"(HTTP {init.status_code}): {init.text[:300]}"
            )
        if init.status_code == 201:
            return
        location = init.headers.get("Location")
        if not location:
            raise HarborImageError("Registry did not return upload Location header")
        upload_url = urljoin(f"{self._base_url(target.registry)}/", location)
        sep = "&" if "?" in upload_url else "?"
        final_url = f"{upload_url}{sep}digest={quote(digest, safe=':')}"
        put = self._request(
            "PUT",
            target.registry,
            final_url,
            scope_key=f"push:{target.repository}",
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(data)),
            },
            content=data,
        )
        if put.status_code not in {201, 202}:
            raise HarborImageError(
                f"Failed to upload blob {digest} to {target.canonical_repo} "
                f"(HTTP {put.status_code}): {put.text[:300]}"
            )

    def _put_manifest(
        self, target: ImageRef, tag: str, manifest_bytes: bytes, media_type: str
    ) -> str:
        resp = self._request(
            "PUT",
            target.registry,
            f"/v2/{target.repository}/manifests/{tag}",
            scope_key=f"push:{target.repository}",
            headers={"Content-Type": media_type},
            content=manifest_bytes,
        )
        if resp.status_code not in {200, 201}:
            raise HarborImageError(
                f"Failed to push manifest {target.tagged(tag)} "
                f"(HTTP {resp.status_code}): {resp.text[:300]}"
            )
        computed = f"sha256:{_sha256_bytes(manifest_bytes)}"
        returned = resp.headers.get("Docker-Content-Digest")
        if returned and returned != computed:
            raise HarborImageError(
                f"Pushed manifest digest mismatch: returned={returned} computed={computed}"
            )
        return computed

    def tag_manifest(self, target: ImageRef, source_ref: str, new_tag: str) -> str:
        """Point ``new_tag`` at an existing manifest in ``target``."""
        _, raw, media_type = self._get_manifest_raw(target, source_ref)
        content_type = json.loads(raw).get("mediaType") or media_type or _OCI_MANIFEST
        return self._put_manifest(target, new_tag, raw, content_type)

    def inspect_base_filesystem(
        self,
        base_image: str | ImageRef,
        *,
        scan_layers: bool = False,
        base_client: "OCIRegistryClient | None" = None,
    ) -> tuple[set[str], str]:
        """Return ``(known_dirs, workdir)`` for ``base_image``."""
        base_ref = (
            parse_image_ref(base_image) if isinstance(base_image, str) else base_image
        )
        reader = base_client or self
        try:
            _, base_manifest, base_config = reader.resolve_linux_amd64(base_ref)
        except HarborImageError:
            if reader is self:
                raise
            reader = self
            _, base_manifest, base_config = reader.resolve_linux_amd64(base_ref)

        base_workdir = (
            _normalize_container_path(
                (base_config.get("config") or {}).get("WorkingDir") or "/", "/"
            ).rstrip("/")
            or "/"
        )
        dirs: set[str] = set(_FHS_BASE_DIRS)
        _add_dir_with_parents(dirs, base_workdir)

        if scan_layers:
            for layer in list(base_manifest.get("layers") or []):
                mt = layer.get("mediaType") or ""
                blob = reader._get_blob(base_ref, layer["digest"])
                if "gzip" in mt or blob[:2] == b"\x1f\x8b":
                    raw_tar = gzip.decompress(blob)
                elif mt.endswith(".tar") or "tar+" not in mt:
                    raw_tar = blob
                else:
                    raise HarborImageError(
                        f"Unsupported base layer compression for directory check: {mt}"
                    )
                _apply_tar_layer_dirs(raw_tar, dirs)

        return dirs, base_workdir

    def append_layer(
        self,
        *,
        base_image: str,
        target_repo: str,
        target_tag: str,
        layer_tar_gz: bytes | None,
        diff_id: str | None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        labels: dict[str, str] | None = None,
        exposed_ports: tuple[str, ...] | list[str] | None = None,
        base_client: "OCIRegistryClient | None" = None,
    ) -> ResolvedImage:
        """Append a single deterministic layer + config updates to a base image."""
        base_ref = parse_image_ref(base_image)
        target_ref = parse_image_ref(target_repo).with_tag(target_tag)
        reader = base_client or self

        try:
            _, base_manifest, base_config = reader.resolve_linux_amd64(base_ref)
        except HarborImageError:
            if reader is self:
                raise
            reader = self
            _, base_manifest, base_config = reader.resolve_linux_amd64(base_ref)
        manifest_mt = base_manifest.get("mediaType") or _OCI_MANIFEST
        is_docker = "docker" in manifest_mt
        config_mt = _DOCKER_CONFIG if is_docker else _OCI_CONFIG
        layer_mt = _DOCKER_LAYER_GZIP if is_docker else _OCI_LAYER_GZIP

        # Ensure every base layer exists in target_repo (skipping already-present blobs).
        layers = list(base_manifest.get("layers") or [])
        for layer in layers:
            digest = layer["digest"]
            if self._blob_exists(target_ref, digest):
                continue
            if self._mount_blob(target_ref, base_ref, digest):
                continue
            blob = reader._get_blob(base_ref, digest)
            self._upload_blob(target_ref, digest, blob)

        new_config = copy.deepcopy(base_config)
        new_config["created"] = "1970-01-01T00:00:00Z"
        cfg = dict(new_config.get("config") or {})
        new_config["config"] = cfg
        if workdir:
            cfg["WorkingDir"] = workdir
        if env:
            existing_env: dict[str, str] = {}
            for entry in cfg.get("Env") or []:
                k, _, v = entry.partition("=")
                existing_env[k] = v
            existing_env.update(env)
            cfg["Env"] = [f"{k}={v}" for k, v in sorted(existing_env.items())]
        if labels:
            existing_labels = dict(cfg.get("Labels") or {})
            existing_labels.update(labels)
            cfg["Labels"] = existing_labels
        if exposed_ports:
            existing_ports = dict(cfg.get("ExposedPorts") or {})
            for port_spec in exposed_ports:
                existing_ports[port_spec] = {}
            cfg["ExposedPorts"] = existing_ports

        history = list(new_config.get("history") or [])
        if layer_tar_gz is not None and diff_id is not None:
            layer_digest = f"sha256:{_sha256_bytes(layer_tar_gz)}"
            self._upload_blob(target_ref, layer_digest, layer_tar_gz)
            layers.append(
                {
                    "mediaType": layer_mt,
                    "size": len(layer_tar_gz),
                    "digest": layer_digest,
                }
            )
            rootfs = dict(
                new_config.get("rootfs") or {"type": "layers", "diff_ids": []}
            )
            rootfs.setdefault("type", "layers")
            rootfs["diff_ids"] = list(rootfs.get("diff_ids") or []) + [diff_id]
            new_config["rootfs"] = rootfs
            history.append(
                {
                    "created": "1970-01-01T00:00:00Z",
                    "created_by": "openenv harbor build-images (oci-append)",
                }
            )
        else:
            history.append(
                {
                    "created": "1970-01-01T00:00:00Z",
                    "created_by": "openenv harbor build-images (config-only)",
                    "empty_layer": True,
                }
            )
        new_config["history"] = history

        config_bytes = json.dumps(
            new_config, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        config_digest = f"sha256:{_sha256_bytes(config_bytes)}"
        self._upload_blob(target_ref, config_digest, config_bytes)

        new_manifest = {
            "schemaVersion": 2,
            "mediaType": _DOCKER_MANIFEST_V2 if is_docker else _OCI_MANIFEST,
            "config": {
                "mediaType": config_mt,
                "size": len(config_bytes),
                "digest": config_digest,
            },
            "layers": layers,
        }
        manifest_bytes = json.dumps(
            new_manifest, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        manifest_digest = self._put_manifest(
            target_ref,
            target_tag,
            manifest_bytes,
            new_manifest["mediaType"],
        )
        return ResolvedImage(
            image=target_ref.pinned(manifest_digest),
            registry_digest=manifest_digest,
            index_digest=None,
            config={
                "digest": config_digest,
                "sha256": _sha256_bytes(config_bytes),
                "os": "linux",
                "architecture": "amd64",
            },
            public_pull_verified=False,
            tag=target_tag,
        )


def _resolve_copy_sources(context_dir: Path, pattern: str) -> list[Path]:
    clean = pattern.lstrip("/")
    if clean in {".", ""}:
        return [context_dir]
    ctx_resolved = context_dir.resolve()
    if any(ch in clean for ch in ("*", "?", "[")):
        if "**" in PurePosixPath(clean).parts:
            raise HarborImageError(
                f"Recursive '**' COPY globs are not supported by OCI append: {pattern!r}"
            )
        matched = sorted(
            p
            for p in context_dir.glob(clean)
            if (p.resolve() == ctx_resolved or p.resolve().is_relative_to(ctx_resolved))
        )
        if not matched:
            raise HarborImageError(f"COPY pattern matched no files: {pattern!r}")
        return matched
    candidate = (context_dir / clean).resolve()
    if not (candidate == ctx_resolved or candidate.is_relative_to(ctx_resolved)):
        raise HarborImageError(f"COPY source escapes build context: {pattern!r}")
    if not candidate.exists():
        raise HarborImageError(f"COPY source not found in environment/: {pattern!r}")
    return [candidate]


def _add_dir_with_parents(dirs: set[str], rel_posix: str) -> None:
    clean = rel_posix.strip("/")
    if not clean or clean == ".":
        return
    cur = ""
    for part in PurePosixPath(clean).parts:
        if part in {"", "."}:
            continue
        cur = f"{cur}/{part}" if cur else part
        dirs.add(cur)


def _apply_tar_layer_dirs(raw_tar: bytes, dirs: set[str]) -> None:
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tar:
        for member in tar:
            norm = _normalize_container_path(member.name, "/").strip("/")
            if not norm:
                continue
            posix = PurePosixPath(norm)
            name = posix.name
            parent = posix.parent.as_posix()
            parent_prefix = "" if parent == "." else parent
            if name == ".wh..wh..opq":
                if parent_prefix:
                    prefix = f"{parent_prefix}/"
                    dirs.difference_update({d for d in dirs if d.startswith(prefix)})
                else:
                    dirs.clear()
                continue
            if name.startswith(".wh."):
                removed = name[len(".wh.") :]
                target = f"{parent_prefix}/{removed}" if parent_prefix else removed
                prefix = f"{target}/"
                dirs.difference_update(
                    {d for d in dirs if d == target or d.startswith(prefix)}
                )
                continue
            if parent_prefix:
                _add_dir_with_parents(dirs, parent_prefix)
            if member.isdir():
                _add_dir_with_parents(dirs, norm)
            else:
                prefix = f"{norm}/"
                dirs.difference_update(
                    {d for d in dirs if d == norm or d.startswith(prefix)}
                )


def _copy_destination_is_dir(
    op: CopyOp, dest_norm: str, effective_workdir: str | None = None
) -> bool:
    raw = op.destination.strip()
    if (
        raw in {".", "..", "/"}
        or raw.endswith(("/", "/.", "/.."))
        or dest_norm == "/"
        or dest_norm.endswith("/")
        or len(op.sources) > 1
    ):
        return True
    wd = effective_workdir if effective_workdir is not None else op.workdir
    # Destination equal to WORKDIR (e.g. WORKDIR /app + COPY f /app) is an existing directory.
    if wd and dest_norm.rstrip("/") == wd.rstrip("/"):
        return True
    return False


def _copy_needs_base_inspection(
    context_dir: Path, parsed: ParsedDockerfile
) -> tuple[bool, bool]:
    """Return ``(needs_base_config, needs_base_layers)`` for ``parsed.copy_ops``."""
    known_dirs: set[str] = set(_FHS_BASE_DIRS)
    for d in parsed.declared_dirs:
        _add_dir_with_parents(known_dirs, d)

    needs_config = False
    needs_layers = False
    for op in parsed.copy_ops:
        if not op.explicit_workdir and not op.destination.startswith("/"):
            needs_config = True
        eff_wd = op.workdir if op.explicit_workdir else "/"
        dest_norm = _normalize_container_path(op.destination, eff_wd)
        dest_rel = dest_norm.strip("/")

        resolved_sources: list[Path] = []
        for src in op.sources:
            resolved_sources.extend(_resolve_copy_sources(context_dir, src))

        definitely_dir = (
            _copy_destination_is_dir(
                op, dest_norm, eff_wd if op.explicit_workdir else ""
            )
            or len(resolved_sources) > 1
            or any(p.is_dir() for p in resolved_sources)
            or (
                dest_rel in known_dirs
                and (op.explicit_workdir or op.destination.startswith("/"))
            )
        )
        if definitely_dir:
            _add_dir_with_parents(known_dirs, dest_rel)
            for src_path in resolved_sources:
                if src_path.is_dir():
                    for child in sorted(src_path.rglob("*")):
                        if child.is_dir() and not child.is_symlink():
                            sub = child.relative_to(src_path).as_posix()
                            target = f"{dest_rel}/{sub}" if dest_rel else sub
                            _add_dir_with_parents(known_dirs, target)
        else:
            needs_config = True
            needs_layers = True
            parent = PurePosixPath(dest_rel).parent.as_posix()
            if parent != ".":
                _add_dir_with_parents(known_dirs, parent)
    return needs_config, needs_layers


def build_copy_layer_tar(
    context_dir: Path,
    copy_ops: tuple[CopyOp, ...],
    *,
    base_dirs: set[str] | None = None,
    base_workdir: str = "/",
) -> tuple[bytes | None, str | None]:
    """Create a deterministic gzipped OCI layer tar for declarative COPY operations.

    Returns ``(gz_bytes, diff_id)`` where ``diff_id`` is ``sha256:<uncompressed>``,
    or ``(None, None)`` when there are no COPY operations.
    """
    if not copy_ops:
        return None, None

    entries: dict[str, tuple[str, bytes | None, int, int, int]] = {}
    # path -> ("dir"|"file", bytes|None, mode, uid, gid)
    known_dirs: set[str] = set(_FHS_BASE_DIRS)
    if base_dirs:
        for d in base_dirs:
            _add_dir_with_parents(known_dirs, d)
    _add_dir_with_parents(known_dirs, base_workdir)

    def ensure_parents(rel_posix: str) -> None:
        parts = PurePosixPath(rel_posix).parts[:-1]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            known_dirs.add(cur)
            if cur in _FHS_BASE_DIRS or (base_dirs and cur in base_dirs):
                continue
            entries.setdefault(cur, ("dir", None, 0o755, 0, 0))

    for op in copy_ops:
        effective_wd = op.workdir if op.explicit_workdir else (base_workdir or "/")
        if op.explicit_workdir:
            _add_dir_with_parents(known_dirs, op.workdir)
        dest_norm = _normalize_container_path(op.destination, effective_wd)
        dest_rel = dest_norm.strip("/")
        dest_is_dir = (
            _copy_destination_is_dir(op, dest_norm, effective_wd)
            or dest_rel in known_dirs
            or entries.get(dest_rel, (None,))[0] == "dir"
        )

        resolved_sources: list[Path] = []
        for src in op.sources:
            resolved_sources.extend(_resolve_copy_sources(context_dir, src))

        if len(resolved_sources) > 1:
            dest_is_dir = True

        for src_path in resolved_sources:
            if src_path.is_symlink():
                raise HarborImageError(
                    f"Symlink not allowed in COPY source: {src_path}"
                )
            if src_path.is_dir():
                if dest_rel:
                    _add_dir_with_parents(known_dirs, dest_rel)
                    ensure_parents(dest_rel + "/_")
                for child in sorted(src_path.rglob("*")):
                    if child.is_symlink():
                        raise HarborImageError(
                            f"Symlink not allowed in COPY source: {child}"
                        )
                    sub = child.relative_to(src_path).as_posix()
                    target = f"{dest_rel}/{sub}" if dest_rel else sub
                    if child.is_dir():
                        _add_dir_with_parents(known_dirs, target)
                        ensure_parents(target + "/_")
                        entries[target] = ("dir", None, 0o755, op.uid, op.gid)
                    else:
                        ensure_parents(target)
                        known_dirs.discard(target)
                        mode = 0o755 if (child.stat().st_mode & 0o111) else 0o644
                        entries[target] = (
                            "file",
                            child.read_bytes(),
                            mode,
                            op.uid,
                            op.gid,
                        )
            else:
                target = (
                    f"{dest_rel}/{src_path.name}"
                    if (dest_is_dir and dest_rel)
                    else (src_path.name if dest_is_dir else dest_rel)
                )
                ensure_parents(target)
                known_dirs.discard(target)
                mode = 0o755 if (src_path.stat().st_mode & 0o111) else 0o644
                entries[target] = (
                    "file",
                    src_path.read_bytes(),
                    mode,
                    op.uid,
                    op.gid,
                )

    raw_buf = io.BytesIO()
    with tarfile.open(fileobj=raw_buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(entries):
            kind, data, mode, uid, gid = entries[path]
            info = tarfile.TarInfo(name=path)
            info.uid = uid
            info.gid = gid
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            info.mode = mode
            if kind == "dir":
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            else:
                assert data is not None
                info.type = tarfile.REGTYPE
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))

    raw_bytes = raw_buf.getvalue()
    diff_id = f"sha256:{_sha256_bytes(raw_bytes)}"
    gz_buf = io.BytesIO()
    with gzip.GzipFile(
        filename="", mode="wb", fileobj=gz_buf, compresslevel=6, mtime=0
    ) as gz:
        gz.write(raw_bytes)
    return gz_buf.getvalue(), diff_id


def pack_build_context_tar_gz(
    env_dir: Path, *, extra_dockerfile: str | None = None
) -> bytes:
    """Pack an audited ``environment/`` directory into a deterministic ``.tar.gz``."""
    buf = io.BytesIO()
    with gzip.GzipFile(
        filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0
    ) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for path in sorted(env_dir.rglob("*")):
                if path.is_symlink() or path.is_dir():
                    continue
                rel = path.relative_to(env_dir).as_posix()
                data = path.read_bytes()
                if rel == "Dockerfile" and extra_dockerfile:
                    data = (
                        data.decode("utf-8").rstrip()
                        + "\n"
                        + extra_dockerfile.strip()
                        + "\n"
                    ).encode("utf-8")
                info = tarfile.TarInfo(name=rel)
                info.size = len(data)
                info.mode = 0o755 if (path.stat().st_mode & 0o111) else 0o644
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mtime = 0
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def parse_kaniko_digest(logs: str) -> str:
    """Extract the pinned ``sha256:...`` digest emitted by our Kaniko job wrapper."""
    matches = re.findall(
        rf"{re.escape(KANIKO_DIGEST_MARKER)}(sha256:[0-9a-f]{{64}})", logs
    )
    if not matches:
        raise HarborImageError(
            "Kaniko job finished without reporting a valid image digest"
        )
    return matches[-1]


class KanikoHFJobsBuilder:
    """Build and push Dockerfiles via Kaniko running inside Hugging Face Jobs."""

    def __init__(
        self,
        *,
        namespace: str | None = None,
        flavor: str = "cpu-basic",
        timeout: str = "30m",
        kaniko_image: str = DEFAULT_KANIKO_IMAGE,
        bucket_name: str = "openenv-kaniko-builds",
        cache_repo: str | None = None,
        poll_interval_s: float = 5.0,
        no_push: bool = False,
        hf_token: str | None = None,
        api: Any | None = None,
    ) -> None:
        self.namespace = namespace
        self.flavor = flavor
        self.timeout = timeout
        self.kaniko_image = kaniko_image
        self.bucket_name = bucket_name
        self.cache_repo = cache_repo
        self.poll_interval_s = poll_interval_s
        self.no_push = no_push
        self.hf_token = hf_token
        self._api = api
        self._bucket_ready = False
        self._bucket_lock = threading.Lock()

    def _get_api(self) -> Any:
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi(token=self.hf_token)
        return self._api

    def _effective_namespace(self) -> str:
        with self._bucket_lock:
            if self.namespace:
                return self.namespace
            who = self._get_api().whoami()
            name = who.get("name") if isinstance(who, dict) else who.name
            if not name:
                raise HarborImageError(
                    "Could not determine Hugging Face namespace; pass --namespace"
                )
            self.namespace = name
            return name

    def _ensure_bucket(self) -> str:
        ns = self._effective_namespace()
        bucket_id = (
            self.bucket_name if "/" in self.bucket_name else f"{ns}/{self.bucket_name}"
        )
        with self._bucket_lock:
            if not self._bucket_ready:
                self._get_api().create_bucket(bucket_id, private=True, exist_ok=True)
                self._bucket_ready = True
        return bucket_id

    def build_command(
        self,
        *,
        context_filename: str,
        destination: str,
        has_auth_secret: bool,
    ) -> list[str]:
        """Build the ``/busybox/sh -c`` command executed inside the Kaniko HF Job."""
        kaniko_args = [
            "/kaniko/executor",
            f"--context=tar:///context/{context_filename}",
            "--dockerfile=Dockerfile",
            f"--destination={destination}",
            "--custom-platform=linux/amd64",
            "--reproducible",
            "--digest-file=/tmp/digest",
        ]
        if self.no_push:
            kaniko_args.append("--no-push")
        if self.cache_repo:
            kaniko_args.extend(
                [
                    "--cache=true",
                    f"--cache-repo={self.cache_repo}",
                    "--cache-copy-layers",
                ]
            )

        steps = ["set -eu"]
        if has_auth_secret:
            steps.extend(
                [
                    "umask 077",
                    "/busybox/mkdir -p /kaniko/.docker",
                    'printf "%s" "$KANIKO_DOCKER_CONFIG_B64" | /busybox/base64 -d > /kaniko/.docker/config.json',
                    "unset KANIKO_DOCKER_CONFIG_B64",
                ]
            )
        steps.append(" ".join(shlex.quote(arg) for arg in kaniko_args))
        steps.append(f'printf "\\n{KANIKO_DIGEST_MARKER}%s\\n" "$(cat /tmp/digest)"')
        return ["/busybox/sh", "-c", " && ".join(steps)]

    def build(
        self,
        *,
        env_dir: Path,
        env_hash: str,
        target_repo: str,
        target_tag: str,
        extra_dockerfile: str | None = None,
        registry_username: str | None = None,
        registry_password: str | None = None,
    ) -> tuple[str, str]:
        """Run one Kaniko build on HF Jobs and return ``(digest, job_id)``."""
        from huggingface_hub import Volume

        api = self._get_api()
        namespace = self._effective_namespace()
        bucket_id = self._ensure_bucket()
        target_ref = parse_image_ref(target_repo)
        destination = target_ref.tagged(target_tag)

        secrets: dict[str, str] = {}
        if not self.no_push:
            creds = resolve_registry_credentials(
                target_ref.registry,
                username=registry_username,
                password=registry_password
                or (self.hf_token if target_ref.registry == HF_REGISTRY else None),
            )
            if not creds:
                hint = (
                    "Run `hf auth login`, set HF_TOKEN, or pass --registry-password."
                    if target_ref.registry == HF_REGISTRY
                    else "Set GHCR_TOKEN / REGISTRY_PASSWORD or pass --registry-user / --registry-password."
                )
                raise HarborImageError(
                    f"No push credentials found for {target_ref.registry}. {hint}"
                )
            cfg_bytes = build_docker_config_json(
                target_ref.registry, creds[0], creds[1]
            )
            secrets["KANIKO_DOCKER_CONFIG_B64"] = base64.b64encode(cfg_bytes).decode(
                "ascii"
            )

        run_id = uuid.uuid4().hex[:12]
        context_filename = f"{env_hash[:16]}.tar.gz"
        bucket_folder = f"contexts/{run_id}"
        bucket_path = f"{bucket_folder}/{context_filename}"
        tar_bytes = pack_build_context_tar_gz(
            env_dir, extra_dockerfile=extra_dockerfile
        )
        api.batch_bucket_files(bucket_id, add=[(tar_bytes, bucket_path)])

        job_id = ""
        job_finished = False
        try:
            command = self.build_command(
                context_filename=context_filename,
                destination=destination,
                has_auth_secret=bool(secrets),
            )
            job = api.run_job(
                image=self.kaniko_image,
                command=command,
                secrets=secrets or None,
                flavor=self.flavor,
                timeout=self.timeout,
                namespace=namespace,
                name=f"openenv-kaniko-{env_hash[:10]}",
                labels={
                    "openenv-harbor-build": run_id,
                    "openenv-env-hash": env_hash[:16],
                },
                volumes=[
                    Volume(
                        type="bucket",
                        source=bucket_id,
                        mount_path="/context",
                        read_only=True,
                        path=bucket_folder,
                    )
                ],
            )
            job_id = job.id
            transient_errors = 0
            while True:
                try:
                    info = api.inspect_job(job_id=job_id, namespace=namespace)
                    transient_errors = 0
                except Exception:  # noqa: BLE001 - retry transient Hub polling glitches
                    transient_errors += 1
                    if transient_errors > 5:
                        raise
                    time.sleep(min(30.0, self.poll_interval_s * transient_errors))
                    continue
                stage = info.status.stage if info.status else None
                if stage == "COMPLETED":
                    job_finished = True
                    break
                if stage in {"ERROR", "CANCELED", "CANCELLED", "TIMEOUT", "FAILED"}:
                    job_finished = True
                    tail = "\n".join(
                        list(
                            api.fetch_job_logs(
                                job_id=job_id, namespace=namespace, follow=False
                            )
                        )[-40:]
                    )
                    raise HarborImageError(
                        f"Kaniko HF Job {job_id} ended with stage={stage}:\n{tail}"
                    )
                time.sleep(self.poll_interval_s)

            logs = "\n".join(
                api.fetch_job_logs(job_id=job_id, namespace=namespace, follow=False)
            )
            digest = parse_kaniko_digest(logs)
            return digest, job_id
        finally:
            if job_id and not job_finished:
                try:
                    api.cancel_job(job_id=job_id, namespace=namespace)
                except Exception:  # noqa: BLE001 - best-effort cancel of interrupted job
                    pass
            try:
                api.batch_bucket_files(bucket_id, delete=[bucket_path])
            except Exception:  # noqa: BLE001 - best-effort cleanup of temp context
                pass


class DockerBuildxBuilder:
    """Build and push Dockerfiles via local or VM ``docker buildx build``."""

    def __init__(
        self,
        *,
        cache_repo: str | None = None,
        no_push: bool = False,
        timeout_s: int = 2400,
    ) -> None:
        self.cache_repo = cache_repo
        self.no_push = no_push
        self.timeout_s = timeout_s

    def build(
        self,
        *,
        env_dir: Path,
        env_hash: str,  # noqa: ARG002 - parity with KanikoHFJobsBuilder
        target_repo: str,
        target_tag: str,
        extra_dockerfile: str | None = None,
        registry_username: str | None = None,
        registry_password: str | None = None,
    ) -> tuple[str, str | None]:
        target_ref = parse_image_ref(target_repo)
        destination = target_ref.tagged(target_tag)

        with tempfile.TemporaryDirectory(prefix="openenv-buildx-") as tmp_str:
            tmp = Path(tmp_str)
            stage_dir = tmp / "context"
            shutil.copytree(env_dir, stage_dir)
            if extra_dockerfile:
                df = stage_dir / "Dockerfile"
                df.write_text(
                    df.read_text(encoding="utf-8").rstrip()
                    + "\n"
                    + extra_dockerfile.strip()
                    + "\n",
                    encoding="utf-8",
                )
            meta_path = tmp / "metadata.json"
            cmd = [
                "docker",
                "buildx",
                "build",
                "--platform",
                "linux/amd64",
                "--provenance=false",
                "--metadata-file",
                str(meta_path),
                "-t",
                destination,
            ]
            if self.cache_repo:
                cmd.extend(
                    [
                        "--cache-from",
                        f"type=registry,ref={self.cache_repo}",
                        "--cache-to",
                        f"type=registry,ref={self.cache_repo},mode=max",
                    ]
                )
            if self.no_push:
                cmd.append("--load")
            else:
                cmd.append("--push")
            cmd.append(str(stage_dir))

            run_env: dict[str, str] | None = None
            if not self.no_push:
                creds = resolve_registry_credentials(
                    target_ref.registry,
                    username=registry_username,
                    password=registry_password,
                )
                if creds:
                    user_docker = (
                        Path(
                            os.environ.get("DOCKER_CONFIG") or (Path.home() / ".docker")
                        )
                        .expanduser()
                        .resolve()
                    )
                    try:
                        raw_cfg = json.loads(
                            (user_docker / "config.json").read_text(encoding="utf-8")
                        )
                        cfg: dict[str, Any] = (
                            dict(raw_cfg) if isinstance(raw_cfg, dict) else {}
                        )
                    except (OSError, ValueError):
                        cfg = {}
                    host = (
                        "https://index.docker.io/v1/"
                        if target_ref.registry == "registry-1.docker.io"
                        else target_ref.registry
                    )
                    encoded = base64.b64encode(
                        f"{creds[0]}:{creds[1]}".encode("utf-8")
                    ).decode("ascii")
                    auths = cfg.get("auths")
                    helpers = cfg.get("credHelpers")
                    cfg["auths"] = {
                        **(auths if isinstance(auths, dict) else {}),
                        host: {"auth": encoded},
                    }
                    # Empty helper forces Docker CLI to read `auths[host]` even when `credsStore` is set.
                    cfg["credHelpers"] = {
                        **(helpers if isinstance(helpers, dict) else {}),
                        host: "",
                    }
                    docker_cfg_dir = tmp / "docker-config"
                    docker_cfg_dir.mkdir(mode=0o700)
                    fd = os.open(
                        docker_cfg_dir / "config.json",
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                        0o600,
                    )
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        json.dump(cfg, fh)
                    if user_docker.is_dir():
                        for entry in user_docker.iterdir():
                            if entry.name != "config.json":
                                (docker_cfg_dir / entry.name).symlink_to(entry)
                    run_env = {**os.environ, "DOCKER_CONFIG": str(docker_cfg_dir)}

            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    check=False,
                    env=run_env,
                )
            except FileNotFoundError as exc:
                raise HarborImageError("docker CLI not found on PATH") from exc
            except subprocess.TimeoutExpired as exc:
                raise HarborImageError(
                    f"docker buildx build timed out after {self.timeout_s}s for {destination}"
                ) from exc
            if result.returncode != 0:
                tail = (result.stderr or result.stdout)[-1200:]
                raise HarborImageError(
                    f"docker buildx build failed for {destination}:\n{tail}"
                )
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            digest = meta.get("containerimage.digest") or meta.get(
                "containerimage.config.digest"
            )
            if not digest or not DIGEST_RE.fullmatch(digest):
                raise HarborImageError(
                    f"docker buildx metadata missing valid containerimage.digest: {meta}"
                )
            return digest, None


def update_task_toml(
    task_toml_path: Path,
    *,
    docker_image: str,
    workdir: str | None = None,
) -> str:
    """Set ``[environment].docker_image`` (and optional ``workdir``) in ``task.toml``.

    Preserves surrounding formatting and validates the resulting TOML document.
    """
    original = task_toml_path.read_text(encoding="utf-8")
    # Confirm input parses cleanly before editing.
    tomllib.loads(original)

    lines = original.splitlines(keepends=True)
    env_start: int | None = None
    env_end = len(lines)
    header_re = re.compile(r"^\s*(\[\[?[^\[\]]+\]?\])\s*(?:#.*)?$")
    key_re = re.compile(r"^(\s*)([A-Za-z0-9_-]+)\s*=")

    for idx, line in enumerate(lines):
        m = header_re.match(line)
        if m:
            raw_header = re.sub(r"\s+", "", m.group(1))
            if raw_header == "[environment]" and env_start is None:
                env_start = idx
            elif env_start is not None:
                env_end = idx
                break

    image_line = f"docker_image = {json.dumps(docker_image)}\n"
    workdir_line = f"workdir = {json.dumps(workdir)}\n" if workdir is not None else None

    if env_start is None:
        suffix = "" if (not original or original.endswith("\n")) else "\n"
        addition = f"{suffix}\n[environment]\n{image_line}"
        if workdir_line:
            addition += workdir_line
        updated = original + addition
    else:
        body = list(lines[env_start + 1 : env_end])
        replaced_image = False
        replaced_workdir = False
        for i, line in enumerate(body):
            km = key_re.match(line)
            if not km:
                continue
            key = km.group(2)
            if key == "docker_image":
                body[i] = f"{km.group(1)}{image_line}"
                replaced_image = True
            elif key == "workdir" and workdir_line is not None:
                body[i] = f"{km.group(1)}{workdir_line}"
                replaced_workdir = True
        if not replaced_image:
            body.insert(0, image_line)
        if workdir_line is not None and not replaced_workdir:
            body.insert(1, workdir_line)
        updated = "".join(lines[: env_start + 1] + body + lines[env_end:])

    parsed = tomllib.loads(updated)
    if parsed.get("environment", {}).get("docker_image") != docker_image:
        raise HarborImageError(f"Failed to update docker_image in {task_toml_path}")
    if workdir is not None and parsed.get("environment", {}).get("workdir") != workdir:
        raise HarborImageError(f"Failed to update workdir in {task_toml_path}")

    task_toml_path.write_text(updated, encoding="utf-8")
    return updated


def plan_harbor_images(
    root: Path,
    *,
    registry: str | None = None,
    tag_prefix: str = "",
    extra_dockerfile: str | None = None,
    skip_pinned: bool = True,
    allow_oci_append: bool = True,
    assume_static_context: bool = False,
    task_ids: list[str] | None = None,
) -> list[TaskImagePlan]:
    """Audit, classify, and plan image operations for every Harbor task under ``root``."""
    if registry:
        parse_image_ref(registry)  # validate target registry early
    tasks = discover_task_dirs(root)
    if task_ids is not None:
        wanted = set(task_ids)
        tasks = [(tid, tdir) for tid, tdir in tasks if tid in wanted]
        missing = sorted(wanted - {tid for tid, _ in tasks})
        if missing:
            raise HarborImageError(
                f"Requested task ID(s) not found under {root}: {missing}"
            )
    plans: list[TaskImagePlan] = []

    for task_id, task_dir in tasks:
        cfg = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
        env_cfg = cfg.get("environment") or {}
        existing = env_cfg.get("docker_image")
        dockerfile_path = task_dir / "environment" / "Dockerfile"
        has_dockerfile = dockerfile_path.is_file()

        context_files = audit_environment(task_dir, extra_dockerfile=extra_dockerfile)
        env_hash = compute_environment_hash(
            task_dir,
            extra_dockerfile=extra_dockerfile,
            existing_docker_image=existing,
            assume_static_context=assume_static_context,
        )

        if not has_dockerfile:
            if not existing:
                raise HarborImageError(
                    f"{task_id}: has neither environment/Dockerfile nor [environment].docker_image"
                )
            action = (
                "keep_pinned"
                if (skip_pinned and PINNED_IMAGE_RE.fullmatch(existing))
                else "verify_shared"
            )
            plans.append(
                TaskImagePlan(
                    task_id=task_id,
                    task_dir=task_dir,
                    action=action,
                    env_hash=env_hash,
                    reason=(
                        "already digest-pinned shared image (no Dockerfile)"
                        if action == "keep_pinned"
                        else "shared image without Dockerfile; resolve and pin linux/amd64 digest"
                    ),
                    base_image=existing,
                    existing_docker_image=existing,
                    context_files=context_files,
                )
            )
            continue

        if (
            skip_pinned
            and existing
            and PINNED_IMAGE_RE.fullmatch(existing)
            and not extra_dockerfile
        ):
            plans.append(
                TaskImagePlan(
                    task_id=task_id,
                    task_dir=task_dir,
                    action="keep_pinned",
                    env_hash=_sha256_bytes(existing.encode("utf-8")),
                    reason="task.toml already has a digest-pinned docker_image",
                    base_image=existing,
                    existing_docker_image=existing,
                    context_files=context_files,
                )
            )
            continue

        df_text = dockerfile_path.read_text(encoding="utf-8")
        if extra_dockerfile:
            df_text = df_text.rstrip() + "\n" + extra_dockerfile.strip() + "\n"
        parsed = classify_dockerfile(df_text)
        env_dir = task_dir / "environment"
        if parsed.is_copy_only and any(
            (env_dir / name).exists()
            for name in (".dockerignore", "Dockerfile.dockerignore")
        ):
            parsed = dataclasses.replace(
                parsed,
                is_copy_only=False,
                reason=".dockerignore is not applied by OCI append",
            )
        action = "oci_append" if (allow_oci_append and parsed.is_copy_only) else "build"
        target_tag = sanitize_tag(task_id, prefix=tag_prefix)

        plans.append(
            TaskImagePlan(
                task_id=task_id,
                task_dir=task_dir,
                action=action,
                env_hash=env_hash,
                reason=parsed.reason,
                base_image=parsed.base_image,
                existing_docker_image=existing,
                target_tag=target_tag,
                parsed_dockerfile=parsed,
                context_files=context_files,
            )
        )

    return plans


def verify_harbor_images(
    root: Path,
    *,
    anonymous: bool = True,
    require_digest_pin: bool = False,
    concurrency: int = 8,
    task_ids: list[str] | None = None,
    registry_client: OCIRegistryClient | None = None,
) -> dict[str, Any]:
    """Verify every Harbor task's ``docker_image`` is pullable as ``linux/amd64``."""
    tasks = discover_task_dirs(root)
    if task_ids is not None:
        wanted = set(task_ids)
        tasks = [(tid, tdir) for tid, tdir in tasks if tid in wanted]
        missing = sorted(wanted - {tid for tid, _ in tasks})
        if missing:
            raise HarborImageError(
                f"Requested task ID(s) not found under {root}: {missing}"
            )
    results: dict[str, dict[str, Any]] = {}

    def check_one(item: tuple[str, Path]) -> tuple[str, dict[str, Any]]:
        task_id, task_dir = item
        cfg = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
        image = (cfg.get("environment") or {}).get("docker_image")
        if not image:
            return task_id, {
                "ok": False,
                "image": None,
                "error": "missing [environment].docker_image in task.toml",
            }
        if require_digest_pin and not PINNED_IMAGE_RE.fullmatch(image):
            return task_id, {
                "ok": False,
                "image": image,
                "error": "docker_image is not pinned to a @sha256 digest",
            }
        client = registry_client or OCIRegistryClient(anonymous=anonymous)
        try:
            resolved, _, _ = client.resolve_linux_amd64(image)
            return task_id, {
                "ok": True,
                "image": image,
                "pinned_image": resolved.image,
                "registry_digest": resolved.registry_digest,
                "public_pull_verified": resolved.public_pull_verified,
            }
        except Exception as exc:  # noqa: BLE001
            return task_id, {"ok": False, "image": image, "error": str(exc)}
        finally:
            if registry_client is None:
                client.close()

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for task_id, rec in pool.map(check_one, tasks):
            results[task_id] = rec

    ok_count = sum(1 for r in results.values() if r["ok"])
    return {
        "total": len(results),
        "ok": ok_count,
        "failed": len(results) - ok_count,
        "tasks": results,
    }


def build_harbor_images(
    root: Path,
    *,
    registry: str | None = None,
    builder: str = "auto",
    output_dir: Path | None = None,
    in_place: bool = False,
    receipts_path: Path | None = None,
    per_task_receipts_dir: Path | None = None,
    task_ids: list[str] | None = None,
    tag_prefix: str = "",
    extra_dockerfile: str | None = None,
    skip_pinned: bool = True,
    allow_oci_append: bool = True,
    assume_static_context: bool = False,
    strip_dockerfile_for_shared: bool = False,
    private: bool | None = None,
    create_repo: bool = True,
    verify_public: bool = True,
    no_push: bool = False,
    concurrency: int = 4,
    namespace: str | None = None,
    flavor: str = "cpu-basic",
    timeout: str = "30m",
    kaniko_image: str = DEFAULT_KANIKO_IMAGE,
    bucket_name: str = "openenv-kaniko-builds",
    cache_repo: str | None = None,
    registry_username: str | None = None,
    registry_password: str | None = None,
    run_builder: Any | None = None,
    registry_client: OCIRegistryClient | None = None,
    public_client: OCIRegistryClient | None = None,
    hub_session: Any | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build/append/verify OCI images for Harbor tasks and stamp ``task.toml`` pins."""
    if builder not in {"auto", "kaniko", "docker", "oci-append"}:
        raise ValueError(f"Unsupported builder: {builder!r}")
    if output_dir is not None and in_place:
        raise ValueError("Pass either output_dir or in_place, not both")

    plans = plan_harbor_images(
        root,
        registry=registry,
        tag_prefix=tag_prefix,
        extra_dockerfile=extra_dockerfile,
        skip_pinned=skip_pinned,
        allow_oci_append=allow_oci_append,
        assume_static_context=assume_static_context,
        task_ids=task_ids,
    )

    if output_dir is not None:
        out_resolved = output_dir.resolve()
        src_resolved = root.resolve()
        if (
            out_resolved == src_resolved
            or out_resolved.is_relative_to(src_resolved)
            or src_resolved.is_relative_to(out_resolved)
            or any(
                out_resolved == p.task_dir.resolve()
                or out_resolved.is_relative_to(p.task_dir.resolve())
                or p.task_dir.resolve().is_relative_to(out_resolved)
                for p in plans
            )
        ):
            raise HarborImageError(
                "output_dir must not overlap the input task/dataset directory; "
                "use --in-place to update task.toml in place"
            )

    needs_registry = any(p.action in {"oci_append", "build"} for p in plans)
    if needs_registry and not registry and not no_push:
        raise HarborImageError(
            "A target --registry (e.g. cr.hf.co/your-org/your-repo or ghcr.io/your-org/your-repo) "
            "is required to push built images"
        )
    effective_registry = registry or "ghcr.io/local/no-push"
    target_ref = parse_image_ref(effective_registry)

    # Load resumable receipts if present (single manifest and/or per-task directory).
    prior_receipts: dict[str, dict[str, Any]] = {}
    if receipts_path and receipts_path.is_file():
        loaded = json.loads(receipts_path.read_text(encoding="utf-8"))
        prior_receipts.update(
            loaded.get("tasks", loaded) if isinstance(loaded, dict) else {}
        )
    if per_task_receipts_dir and per_task_receipts_dir.is_dir():
        for p in sorted(per_task_receipts_dir.glob("*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(rec, dict) and rec.get("task_id"):
                prior_receipts[rec["task_id"]] = rec

    # Choose RUN builder lazily only if needed.
    needs_run_builder = any(p.action == "build" for p in plans)
    active_run_builder = run_builder
    active_builder_name = builder
    if needs_run_builder and active_run_builder is None:
        if builder == "oci-append":
            run_tasks = [p.task_id for p in plans if p.action == "build"]
            raise HarborImageError(
                f"Tasks cannot use the OCI append path (RUN, multi-stage or unsupported COPY): {run_tasks[:5]}"
            )
        chosen = builder
        if chosen == "auto":
            chosen = (
                "kaniko" if (namespace or shutil.which("docker") is None) else "docker"
            )
        active_builder_name = chosen
        if chosen == "kaniko":
            active_run_builder = KanikoHFJobsBuilder(
                namespace=namespace,
                flavor=flavor,
                timeout=timeout,
                kaniko_image=kaniko_image,
                bucket_name=bucket_name,
                cache_repo=cache_repo,
                no_push=no_push,
            )
        else:
            active_run_builder = DockerBuildxBuilder(
                cache_repo=cache_repo,
                no_push=no_push,
            )

    # Deduplicate work by (action, env_hash).
    groups: dict[tuple[str, str], list[TaskImagePlan]] = {}
    for plan in plans:
        groups.setdefault((plan.action, plan.env_hash), []).append(plan)

    expected_repo_prefix = target_ref.canonical_repo + "@"

    def _cached_receipt_for_group(
        action: str, env_hash: str, members: list[TaskImagePlan]
    ) -> dict[str, Any] | None:
        for member in members:
            candidate = prior_receipts.get(member.task_id)
            if (
                isinstance(candidate, dict)
                and candidate.get("status") == "resolved"
                and candidate.get("action") == action
                and candidate.get("env_hash") == env_hash
                and candidate.get("image")
                and (
                    action in {"keep_pinned", "verify_shared"}
                    or candidate["image"].startswith(expected_repo_prefix)
                )
            ):
                return candidate
        return None

    if (
        not no_push
        and needs_registry
        and create_repo
        and target_ref.registry == HF_REGISTRY
        and any(
            action in {"oci_append", "build"}
            and _cached_receipt_for_group(action, env_hash, members) is None
            for (action, env_hash), members in groups.items()
        )
    ):
        if private is True and verify_public:
            raise HarborImageError(
                "--private repositories cannot be pulled anonymously; "
                "pass --no-verify-public to skip anonymous pull verification (HF Sandbox requires public images)."
            )
        hf_creds = resolve_registry_credentials(
            HF_REGISTRY,
            username=registry_username,
            password=registry_password,
        )
        ensure_hf_container_repo(
            target_ref.repository,
            private=private,
            token=hf_creds[1] if hf_creds else None,
            session=hub_session,
        )

    own_reg = registry_client is None
    own_pub = public_client is None
    reg_client = registry_client or OCIRegistryClient(
        username=registry_username,
        password=registry_password,
        credential_registry=target_ref.registry,
    )
    pub_client = public_client or OCIRegistryClient(anonymous=True)

    receipts_by_task: dict[str, TaskImageReceipt] = {}

    def verify_pinned(image_ref: str) -> ResolvedImage:
        verifier = pub_client if verify_public else reg_client
        try:
            resolved, _, _ = verifier.resolve_linux_amd64(image_ref)
        except HarborImageError as exc:
            if (
                verify_public
                and image_ref.strip().lower().startswith(f"{HF_REGISTRY}/")
                and ("HTTP 401" in str(exc) or "HTTP 403" in str(exc))
            ):
                raise HarborImageError(
                    f"{exc} (repository may be private; pass --public when creating the "
                    f"{HF_REGISTRY} repository, make it public on the Hub, or pass --no-verify-public)"
                ) from exc
            raise
        return resolved

    def tag_by_digest(resolved: ResolvedImage) -> None:
        # cr.hf.co deletes images that no tag points to, and task tags move on
        # every rebuild. A tag named after the digest keeps each pin pullable.
        if target_ref.registry == HF_REGISTRY:
            digest = resolved.registry_digest
            tag = sanitize_tag(digest.replace(":", "-"), prefix=tag_prefix)
            reg_client.tag_manifest(target_ref, digest, tag)

    def execute_group(
        key: tuple[str, str], members: list[TaskImagePlan]
    ) -> list[TaskImageReceipt]:
        action, env_hash = key
        rep = members[0]

        # Any member receipt represents the shared environment for this group.
        cached = _cached_receipt_for_group(action, env_hash, members)
        if not no_push and cached is not None:
            public_verified = bool(cached.get("public_pull_verified"))
            if verify_public and not public_verified:
                try:
                    verified = verify_pinned(cached["image"])
                    public_verified = verified.public_pull_verified
                except Exception as exc:  # noqa: BLE001
                    if progress:
                        progress(f"FAIL    {rep.task_id}: {exc}")
                    return [
                        TaskImageReceipt(
                            task_id=m.task_id,
                            status="failed",
                            action=m.action,
                            builder=cached.get("builder", "cached"),
                            env_hash=m.env_hash,
                            context_files=m.context_files,
                            error=str(exc),
                        )
                        for m in members
                    ]
            if progress:
                progress(
                    f"reuse   {rep.task_id} ({len(members)} task(s)) -> {cached['image']}"
                )
            return [
                TaskImageReceipt(
                    task_id=m.task_id,
                    status="resolved",
                    action=m.action,
                    builder=cached.get("builder", "cached"),
                    env_hash=m.env_hash,
                    image=cached["image"],
                    registry_digest=cached.get("registry_digest"),
                    tag=cached.get("tag"),
                    config=cached.get("config"),
                    public_pull_verified=public_verified,
                    context_files=m.context_files,
                    job_id=cached.get("job_id"),
                )
                for m in members
            ]

        try:
            if action in {"keep_pinned", "verify_shared"}:
                assert rep.base_image is not None
                resolved = verify_pinned(rep.base_image)
                if progress:
                    progress(
                        f"verify  {rep.task_id} ({len(members)} task(s)) -> {resolved.image}"
                    )
                return [
                    TaskImageReceipt(
                        task_id=m.task_id,
                        status="resolved",
                        action=m.action,
                        builder="verify",
                        env_hash=m.env_hash,
                        image=resolved.image,
                        registry_digest=resolved.registry_digest,
                        tag=resolved.tag,
                        config=resolved.config,
                        public_pull_verified=resolved.public_pull_verified,
                        context_files=m.context_files,
                    )
                    for m in members
                ]

            tag = rep.target_tag or sanitize_tag(rep.task_id, prefix=tag_prefix)
            if len(members) > 1:
                tag = sanitize_tag(f"env-{env_hash[:12]}", prefix=tag_prefix)

            if action == "oci_append":
                assert rep.parsed_dockerfile is not None
                env_dir = rep.task_dir / "environment"
                if no_push:
                    layer_gz, diff_id = build_copy_layer_tar(
                        env_dir, rep.parsed_dockerfile.copy_ops
                    )
                    if progress:
                        progress(
                            f"dry-oci {rep.task_id} ({len(members)} task(s)) diff={diff_id}"
                        )
                    return [
                        TaskImageReceipt(
                            task_id=m.task_id,
                            status="built_no_push",
                            action=m.action,
                            builder="oci-append",
                            env_hash=m.env_hash,
                            registry_digest=diff_id,
                            tag=tag,
                            context_files=m.context_files,
                        )
                        for m in members
                    ]
                needs_cfg, needs_layers = _copy_needs_base_inspection(
                    env_dir, rep.parsed_dockerfile
                )
                base_dirs: set[str] | None = None
                base_workdir = "/"
                if needs_cfg or needs_layers:
                    base_dirs, base_workdir = reg_client.inspect_base_filesystem(
                        rep.parsed_dockerfile.base_image,
                        scan_layers=needs_layers,
                        base_client=pub_client,
                    )
                layer_gz, diff_id = build_copy_layer_tar(
                    env_dir,
                    rep.parsed_dockerfile.copy_ops,
                    base_dirs=base_dirs,
                    base_workdir=base_workdir,
                )
                pushed = reg_client.append_layer(
                    base_image=rep.parsed_dockerfile.base_image,
                    target_repo=effective_registry,
                    target_tag=tag,
                    layer_tar_gz=layer_gz,
                    diff_id=diff_id,
                    workdir=rep.parsed_dockerfile.workdir,
                    env=rep.parsed_dockerfile.env or None,
                    labels=rep.parsed_dockerfile.labels or None,
                    exposed_ports=rep.parsed_dockerfile.exposed_ports or None,
                    base_client=pub_client,
                )
                resolved = verify_pinned(pushed.image)
                tag_by_digest(resolved)
                if progress:
                    progress(
                        f"append  {rep.task_id} ({len(members)} task(s)) -> {resolved.image}"
                    )
                return [
                    TaskImageReceipt(
                        task_id=m.task_id,
                        status="resolved",
                        action=m.action,
                        builder="oci-append",
                        env_hash=m.env_hash,
                        image=resolved.image,
                        registry_digest=resolved.registry_digest,
                        tag=tag,
                        config=resolved.config,
                        public_pull_verified=resolved.public_pull_verified,
                        context_files=m.context_files,
                    )
                    for m in members
                ]

            # Full RUN build (Kaniko on HF Jobs or Docker Buildx)
            assert active_run_builder is not None
            digest, job_id = active_run_builder.build(
                env_dir=rep.task_dir / "environment",
                env_hash=env_hash,
                target_repo=effective_registry,
                target_tag=tag,
                extra_dockerfile=extra_dockerfile,
                registry_username=registry_username,
                registry_password=registry_password,
            )
            if no_push:
                if progress:
                    progress(
                        f"built   {rep.task_id} ({len(members)} task(s)) digest={digest}"
                    )
                return [
                    TaskImageReceipt(
                        task_id=m.task_id,
                        status="built_no_push",
                        action=m.action,
                        builder=active_builder_name,
                        env_hash=m.env_hash,
                        registry_digest=digest,
                        tag=tag,
                        context_files=m.context_files,
                        job_id=job_id,
                    )
                    for m in members
                ]
            pinned = target_ref.pinned(digest)
            resolved = verify_pinned(pinned)
            tag_by_digest(resolved)
            if progress:
                progress(
                    f"built   {rep.task_id} ({len(members)} task(s)) -> {resolved.image}"
                )
            return [
                TaskImageReceipt(
                    task_id=m.task_id,
                    status="resolved",
                    action=m.action,
                    builder=active_builder_name,
                    env_hash=m.env_hash,
                    image=resolved.image,
                    registry_digest=resolved.registry_digest,
                    tag=tag,
                    config=resolved.config,
                    public_pull_verified=resolved.public_pull_verified,
                    context_files=m.context_files,
                    job_id=job_id,
                )
                for m in members
            ]
        except Exception as exc:  # noqa: BLE001
            if progress:
                progress(f"FAIL    {rep.task_id}: {exc}")
            return [
                TaskImageReceipt(
                    task_id=m.task_id,
                    status="failed",
                    action=m.action,
                    builder="oci-append"
                    if action == "oci_append"
                    else active_builder_name,
                    env_hash=m.env_hash,
                    context_files=m.context_files,
                    error=str(exc),
                )
                for m in members
            ]

    def _persist_per_task_receipt(receipt: TaskImageReceipt) -> None:
        if per_task_receipts_dir is None:
            return
        per_task_receipts_dir.mkdir(parents=True, exist_ok=True)
        dest = per_task_receipts_dir / f"{receipt.task_id}.json"
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp.replace(dest)

    try:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futures = [
                pool.submit(execute_group, key, members)
                for key, members in groups.items()
            ]
            for fut in as_completed(futures):
                for receipt in fut.result():
                    receipts_by_task[receipt.task_id] = receipt
                    _persist_per_task_receipt(receipt)
    finally:
        if own_reg:
            reg_client.close()
        if own_pub:
            pub_client.close()

    # Materialize updated task.toml files when output_dir or in_place is requested.
    if not no_push and (output_dir is not None or in_place):
        for plan in plans:
            rec = receipts_by_task[plan.task_id]
            if rec.status != "resolved" or not rec.image:
                continue
            if output_dir is not None:
                src_root = root.resolve()
                dest_dir = (
                    output_dir
                    if (src_root / "task.toml").is_file()
                    else output_dir / plan.task_dir.resolve().relative_to(src_root)
                )
                if dest_dir.exists():
                    shutil.rmtree(dest_dir)
                dest_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(plan.task_dir, dest_dir)
                target_task_dir = dest_dir
            else:
                target_task_dir = plan.task_dir

            if strip_dockerfile_for_shared and plan.action in {
                "keep_pinned",
                "verify_shared",
            }:
                df = target_task_dir / "environment" / "Dockerfile"
                if df.is_file():
                    df.unlink()

            update_task_toml(target_task_dir / "task.toml", docker_image=rec.image)

    summary = {
        "total_tasks": len(plans),
        "unique_environments": len(groups),
        "resolved": sum(r.status == "resolved" for r in receipts_by_task.values()),
        "built_no_push": sum(
            r.status == "built_no_push" for r in receipts_by_task.values()
        ),
        "failed": sum(r.status == "failed" for r in receipts_by_task.values()),
        "actions": {
            action: sum(p.action == action for p in plans)
            for action in ("keep_pinned", "verify_shared", "oci_append", "build")
        },
        "registry": effective_registry if needs_registry else None,
        "tasks": {
            tid: receipts_by_task[tid].to_dict() for tid in sorted(receipts_by_task)
        },
    }

    if receipts_path is not None:
        receipts_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_receipts = receipts_path.with_suffix(receipts_path.suffix + ".tmp")
        tmp_receipts.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tmp_receipts.replace(receipts_path)

    return summary
