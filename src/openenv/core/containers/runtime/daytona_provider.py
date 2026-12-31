# SPDX-License-Identifier: BSD-3-Clause

"""
Daytona container provider for running OpenEnv environments in Daytona cloud sandboxes.

Uses the Daytona v2 API through the ``daytona`` SDK: ``pip install 'openenv[daytona]'``
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import os
import pathlib
import re
import shlex
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from typing import Any, Callable, Dict, Iterator, Optional

from ._server_config import parse_dockerfile_cmd, parse_openenv_app_field
from .providers import ContainerProvider

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

try:
    import msvcrt
except ImportError:
    msvcrt = None

# Seconds to wait for the image's CMD to exit before treating it as the server.
_ENTRYPOINT_GRACE_S = 3.0

# An explicit cmd waits up to this many grace periods (30 s) for the image's CMD
# to exit or to take port 8000, then starts next to it.
_ENTRYPOINT_MAX_ROUNDS = 10

# Seconds to keep waiting after Daytona's own deadline for a create has passed,
# so that its error (e.g. QueueTimeoutError) reaches the caller.
_CREATE_DEADLINE_MARGIN_S = 15

# Dockerfile written into the build context while it is uploaded.
_BUILD_DOCKERFILE_NAME = ".openenv-daytona.Dockerfile"
_BUILD_CONTEXT_LOCKS: Dict[str, threading.Lock] = {}
_BUILD_CONTEXT_LOCKS_GUARD = threading.Lock()


def _lock_owner_id() -> str:
    """Return a filesystem-safe id for the current user."""
    try:
        return str(os.getuid())
    except AttributeError:
        import getpass

        return re.sub(r"[^A-Za-z0-9._-]", "_", getpass.getuser())


def _build_context_lock_path(context_dir: str) -> pathlib.Path:
    """Return the lock file that serializes builds of *context_dir*.

    The file lives in the temp directory so it is not part of the uploaded
    build context; Daytona reuses an image only when that context is identical.
    The name includes the current user so two accounts on one host do not
    share a lock file they cannot both open.
    """
    resolved = str(pathlib.Path(context_dir).resolve())
    digest = hashlib.sha256(resolved.encode()).hexdigest()[:16]
    return (
        pathlib.Path(tempfile.gettempdir())
        / f"openenv-daytona-{_lock_owner_id()}-{digest}.lock"
    )


def _thread_lock_for(lock_path: pathlib.Path) -> threading.Lock:
    """Return the in-process lock for one context lock file."""
    key = str(lock_path)
    with _BUILD_CONTEXT_LOCKS_GUARD:
        lock = _BUILD_CONTEXT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _BUILD_CONTEXT_LOCKS[key] = lock
        return lock


def _acquire_file_lock(fd: int) -> None:
    """Take an exclusive cross-process lock on *fd* when the OS supports it."""
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    if msvcrt is not None:
        # msvcrt.locking can lock a byte range past EOF, so the file does
        # not need a dummy byte written before the lock is held.
        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(0.05)


def _release_file_lock(fd: int) -> None:
    """Release the cross-process lock taken by ``_acquire_file_lock``."""
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    if msvcrt is not None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


@contextmanager
def _locked_build_context(context_dir: str) -> Iterator[None]:
    """Hold the in-process and cross-process locks for one build context.

    File locks are per-process, so a per-context thread lock still serializes
    concurrent starts inside one interpreter. Unrelated contexts use different
    thread locks and can build at the same time. When neither ``fcntl`` nor
    ``msvcrt`` is available, the thread lock is the only guard.
    """
    lock_path = _build_context_lock_path(context_dir)
    with _thread_lock_for(lock_path):
        if fcntl is None and msvcrt is None:
            yield
            return
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        acquired = False
        try:
            _acquire_file_lock(fd)
            acquired = True
            yield
        finally:
            try:
                if acquired:
                    _release_file_lock(fd)
            finally:
                os.close(fd)


def _resolve_from_args(dockerfile_content: str) -> str:
    """Substitute global ``ARG`` defaults into ``FROM`` lines.

    Daytona seeds the base image before the build runs, so ``FROM ${BASE_IMAGE}``
    must name a literal image. Only ``ARG``s declared before the first ``FROM``
    are in scope for ``FROM`` lines.
    """
    lines = dockerfile_content.split("\n")
    defaults: Dict[str, str] = {}
    for line in lines:
        if re.match(r"\s*FROM\s", line, re.IGNORECASE):
            break
        match = re.match(r"\s*ARG\s+(\w+)=(\S+)\s*$", line, re.IGNORECASE)
        if match:
            defaults[match[1]] = match[2]

    def substitute(match: re.Match) -> str:
        return defaults.get(match[1] or match[2], match[0])

    return "\n".join(
        re.sub(r"\$\{(\w+)\}|\$(\w+)", substitute, line)
        if re.match(r"\s*FROM\s", line, re.IGNORECASE)
        else line
        for line in lines
    )


def _outside_event_loop(method: Callable[..., Any]) -> Callable[..., Any]:
    """Run *method* in a thread when its caller is inside a running event loop.

    ``EnvClient`` starts and stops its provider from inside its event loop, and
    notebooks run every cell in one. The synchronous Daytona client refuses all
    calls there.
    """

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return method(*args, **kwargs)
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(method, *args, **kwargs).result()

    return wrapper


class DaytonaProvider(ContainerProvider):
    """
    Container provider that runs environments in Daytona cloud sandboxes.

    Examples:

    ```python
    provider = DaytonaProvider(api_key="your-key")
    image = DaytonaProvider.image_from_dockerfile("envs/echo_env/server/Dockerfile")
    base_url = provider.start_container(image)
    provider.wait_for_ready(base_url)
    provider.stop_container()
    ```
    """

    _dockerfile_registry: Dict[str, Dict[str, Any]] = {}

    def __init__(
        self,
        *,
        image: Optional[str] = None,
        env_vars: Optional[Dict[str, str]] = None,
        api_key: Optional[str] = None,
        public: bool = False,
        resources: Optional[Any] = None,
        auto_stop_interval: int = 15,
        max_lifetime_seconds: int = 86400,
        target: Optional[str] = None,
        on_snapshot_create_logs: Optional[Callable[[str], None]] = None,
        cmd: Optional[str] = None,
        create_timeout: float = 300,
    ):
        """
        Args:
            image (`str`, *optional*):
                Registry image reference (e.g. `"python:3.12-slim"`), `"snapshot:<name>"`
                for an image registered on Daytona v2 (pulled or built there), or the
                `"dockerfile:<path>"` reference returned by [`~DaytonaProvider.image_from_dockerfile`].
                Used when `start_container()` is called without an image. Daytona copies
                v0 snapshots to v2, but as of December 2026 they could not be started
                there yet: pull or build the image on v2 instead.
            env_vars (`dict[str, str]`, *optional*):
                Environment variables to use when `start_container()` is called
                without explicit `env_vars`.
            api_key (`str`, *optional*):
                Daytona API key. Falls back to the `DAYTONA_API_KEY` environment variable.
            public (`bool`, *optional*, defaults to `False`):
                Expose port 8000 publicly, so the preview URL works without a token.
            resources (`daytona.v2.Resources`, *optional*):
                Sandbox size, e.g. `Resources(cpu=2, memory_mib=4096, disk_mib=10240)`.
                CPU is in cores (1 core = 2 vCPUs).
            auto_stop_interval (`int`, *optional*, defaults to `15`):
                Minutes without activity before the sandbox is deleted. `0` disables
                the idle timeout.
            max_lifetime_seconds (`int`, *optional*, defaults to `86400`):
                Seconds after creation when the sandbox is deleted regardless of
                activity. Daytona always applies a lifetime to a sandbox (300 seconds
                when none is set), so long-running sessions need a large value.
            target (`str`, *optional*):
                Daytona region for the sandbox and its image (e.g. `"us"` or `"eu"`).
                Defaults to the project's default region.
            on_snapshot_create_logs (`Callable[[str], None]`, *optional*):
                Called with chunks of build output while a `"dockerfile:"` image builds.
            cmd (`str`, *optional*):
                Shell command that starts the server inside the sandbox, for
                images whose ENTRYPOINT/CMD does not serve port 8000. Daytona
                always runs the image ENTRYPOINT/CMD, as a protected `entrypoint`
                process that cannot be stopped; when it serves port 8000,
                `start_container()` raises `RuntimeError`.
            create_timeout (`float`, *optional*, defaults to `300`):
                Seconds to wait for the image to be ready and for the sandbox to start.
                Heavy images (e.g. with Playwright/Chromium) may need more. This also
                limits how long Daytona queues them when it has no free capacity: a
                sandbox that has not started by then is deleted and
                `start_container()` raises.
        """
        from daytona import Daytona, DaytonaConfig

        resolved_key = api_key or os.environ.get("DAYTONA_API_KEY")
        self._daytona = Daytona(DaytonaConfig(api_key=resolved_key)).v2
        self._image = image
        self._env_vars = env_vars
        self._public = public
        self._resources = resources
        self._auto_stop_interval = auto_stop_interval
        self._max_lifetime_seconds = max_lifetime_seconds
        self._target = target
        self._on_snapshot_create_logs = on_snapshot_create_logs
        self._cmd = cmd
        self._create_timeout = create_timeout
        self._sandbox: Any = None
        self._server_process: Optional[str] = None
        self._preview_url: Optional[str] = None

    def _discover_server_cmd(self, sandbox: Any, port: int = 8000) -> str:
        """Discover the server command from ``openenv.yaml`` inside *sandbox*.

        Finds the file, reads the ``app`` field, and constructs a command
        of the form ``cd <env_root> && python -m uvicorn <app> --host 0.0.0.0 --port <port>``.

        Raises:
            ValueError: If ``openenv.yaml`` is not found or lacks an ``app`` field.
        """
        yaml_path = self._find_openenv_yaml(sandbox)
        if yaml_path is None:
            raise ValueError(
                "Could not find openenv.yaml inside the sandbox. "
                "Pass an explicit cmd= to DaytonaProvider or start_container()."
            )

        content = sandbox.exec(
            f"cat {shlex.quote(yaml_path)}", execution_timeout=10
        ).stdout
        app = self._parse_app_field(content)
        if app is None:
            raise ValueError(
                f"openenv.yaml at {yaml_path} does not contain an 'app' field. "
                "Pass an explicit cmd= to DaytonaProvider or start_container()."
            )

        # The directory containing openenv.yaml is the env root
        env_root = yaml_path.rsplit("/", 1)[0]
        return (
            f"cd {shlex.quote(env_root)} && "
            f"python -m uvicorn {shlex.quote(app)} --host 0.0.0.0 --port {port}"
        )

    def _find_openenv_yaml(self, sandbox: Any) -> Optional[str]:
        """Locate ``openenv.yaml`` inside the sandbox.

        Tries the modern layout path ``/app/env/openenv.yaml`` first,
        then falls back to a ``find`` command for the old layout.
        """
        # Fast path: modern Dockerfile layout
        out = sandbox.exec(
            "test -f /app/env/openenv.yaml && echo found", execution_timeout=10
        ).stdout
        if "found" in out:
            return "/app/env/openenv.yaml"

        # Fallback: search for it (redirect stderr so error messages
        # like "No such file or directory" don't get mistaken for paths).
        path = sandbox.exec(
            "find /app -maxdepth 4 -name openenv.yaml -print -quit 2>/dev/null",
            execution_timeout=10,
        ).stdout.strip()
        if path.startswith("/"):
            return path

        return None

    @staticmethod
    def _parse_app_field(yaml_content: str) -> Optional[str]:
        """Extract the ``app`` value from raw openenv.yaml content.

        Uses PyYAML to handle comments, quotes, and nested keys correctly.
        """
        return parse_openenv_app_field(yaml_content)

    @staticmethod
    def _parse_dockerfile_cmd(dockerfile_content: str) -> Optional[str]:
        """Extract the server command from the last ``CMD`` in a Dockerfile.

        Handles exec form (``CMD ["prog", "arg"]``) and shell form
        (``CMD prog arg``).  When a Dockerfile has multiple ``CMD``
        instructions (e.g. multi-stage builds), the last one wins - same
        semantics as Docker itself.  Lines where ``CMD`` appears inside a
        comment are ignored.

        Returns:
            The command as a single string, or ``None`` if no ``CMD`` found.
        """
        return parse_dockerfile_cmd(dockerfile_content)

    @staticmethod
    def strip_buildkit_syntax(dockerfile_content: str) -> str:
        """Remove BuildKit ``--mount=...`` flags from ``RUN`` instructions.

        Handles single-line flags, multi-line continuations, and multiple
        ``--mount`` flags spread across continuation lines. Only leading
        ``--mount`` flags are removed (before the actual command starts).

        Daytona v2 builds Dockerfiles with BuildKit, so
        :meth:`image_from_dockerfile` does not apply this; it is kept for
        callers that target builders without ``--mount`` support.
        """

        def strip_leading_mounts(text: str) -> str:
            remaining = text
            while True:
                match = re.match(r"\s*--mount=\S+\s*", remaining)
                if not match:
                    return remaining
                remaining = remaining[match.end() :]

        lines = dockerfile_content.split("\n")
        result: list[str] = []
        in_run = False
        in_mount_prefix = False

        for line in lines:
            line_out = line
            run_start = False
            if re.match(r"\s*RUN(\s+|$)", line, flags=re.IGNORECASE):
                in_run = True
                in_mount_prefix = True
                run_start = True

            if in_run and in_mount_prefix:
                original_ends_with_slash = line_out.rstrip().endswith("\\")
                if run_start:
                    match = re.match(r"(\s*RUN\s+)(.*)$", line_out, flags=re.IGNORECASE)
                    if match:
                        run_prefix, remainder = match.group(1), match.group(2)
                    else:
                        run_prefix, remainder = line_out, ""
                    new_remainder = strip_leading_mounts(remainder)
                    line_out = run_prefix + new_remainder
                    content_for_check = new_remainder
                else:
                    new_remainder = strip_leading_mounts(line_out)
                    line_out = new_remainder
                    content_for_check = new_remainder

                if original_ends_with_slash and not line_out.rstrip().endswith("\\"):
                    line_out = line_out.rstrip() + " \\"

                if content_for_check.strip() not in ("", "\\"):
                    in_mount_prefix = False

            if in_run and not line_out.rstrip().endswith("\\"):
                in_run = False
                in_mount_prefix = False

            result.append(line_out)

        return "\n".join(result)

    @classmethod
    def image_from_dockerfile(
        cls,
        dockerfile_path: str,
        context_dir: str | None = None,
    ) -> str:
        """Validate a Dockerfile and return a ``dockerfile:`` URI for
        :meth:`start_container`.

        Eagerly validates the Dockerfile (existence, COPY sources) and stores
        it in an internal registry, with ``ARG`` defaults substituted into
        ``FROM`` lines because Daytona needs a literal base image. The image
        is built later inside ``start_container``, by uploading the build
        context to Daytona. Daytona reuses the earlier image when the
        Dockerfile and build context are unchanged.

        Args:
            dockerfile_path (`str`):
                Path to the Dockerfile on disk.
            context_dir (`str`, *optional*):
                Build context directory. Defaults to the Dockerfile's grandparent
                directory, matching the `openenv init` convention where Dockerfiles
                live in `<env>/server/Dockerfile` and the build context is `<env>/`.
                Pass explicitly for non-standard layouts (e.g. `context_dir="."` for
                repo-root contexts).

        Returns:
            `str`: A `"dockerfile:<abs_path>"` string to pass to `start_container`.

        Raises:
            FileNotFoundError: If *dockerfile_path* does not exist.
            ValueError: If *context_dir* is given but does not exist, or if COPY
                sources in the Dockerfile cannot be found under the resolved context
                directory.
        """
        src = pathlib.Path(dockerfile_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Dockerfile not found: {dockerfile_path}")

        if context_dir is not None:
            ctx = pathlib.Path(context_dir)
            if not ctx.is_dir():
                raise ValueError(f"context_dir does not exist: {context_dir}")
        else:
            # Default: grandparent of the Dockerfile, matching the
            # openenv init layout (<env>/server/Dockerfile -> <env>/).
            ctx = src.parent.parent

        content = src.read_text()

        # Validate that COPY sources exist under the context directory.
        # This catches mismatches early (e.g. a Dockerfile expecting repo
        # root as context when we defaulted to the env directory).
        for line in content.splitlines():
            m = re.match(r"^\s*COPY\s+(?!--from=)(\S+)\s+", line, re.IGNORECASE)
            if not m:
                continue
            copy_src = m.group(1)
            if copy_src.startswith("/"):
                continue
            resolved = ctx / copy_src
            if not resolved.exists() and not any(ctx.glob(copy_src)):
                raise ValueError(
                    f"Dockerfile COPY source '{copy_src}' not found "
                    f"under context_dir '{ctx}'. This Dockerfile may "
                    f"expect a different build context (e.g. the repo "
                    f"root). Pass context_dir explicitly."
                )

        # Parse CMD from the original Dockerfile so start_container can
        # use it as a fallback when openenv.yaml is unavailable.
        parsed_cmd = cls._parse_dockerfile_cmd(content)

        cls._dockerfile_registry[str(src)] = {
            "context_dir": str(ctx),
            "dockerfile_content": _resolve_from_args(content),
            "server_cmd": parsed_cmd,
        }

        return f"dockerfile:{src}"

    @_outside_event_loop
    def start_container(
        self,
        image: Optional[str] = None,
        port: Optional[int] = None,
        env_vars: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> str:
        """
        Create a Daytona sandbox and start the environment server in it.

        Registry images are first imported into the Daytona project (Daytona
        returns the existing image when the reference was already imported),
        and `"dockerfile:"` images are built from their build context.

        Daytona runs the image's ENTRYPOINT/CMD when the sandbox starts, as a
        protected `entrypoint` process that cannot be stopped or killed. When
        no `cmd` is given and that process is still running after a few
        seconds, it is used as the server (OpenEnv images start the server
        from their CMD). Otherwise the server command is resolved in order and
        started in the background:

        1. `cmd` key in `**kwargs` (popped before forwarding).
        2. Explicit `cmd` passed to the constructor.
        3. Auto-discovered from `openenv.yaml` inside the sandbox.
        4. `CMD` parsed from the Dockerfile (when *image* came from
           `image_from_dockerfile`).

        An explicit `cmd` needs port 8000. It starts as soon as the image's
        ENTRYPOINT/CMD has exited, or after 30 seconds next to one that keeps
        running without using the port.

        Args:
            image (`str`, *optional*):
                Registry image reference (e.g. `"python:3.12-slim"`), `"snapshot:<name>"`
                for an image registered on Daytona v2, or the
                `"dockerfile:<path>"` reference returned by [`~DaytonaProvider.image_from_dockerfile`].
                May be omitted when supplied to the constructor.
            port (`int`, *optional*):
                Must be `None` or `8000`. The provider serves port 8000 through the
                Daytona preview proxy; other ports raise `ValueError`.
            env_vars (`dict[str, str]`, *optional*):
                Environment variables set in the sandbox.
            **kwargs:
                `cmd` (`str`) to override the server command; remaining kwargs are
                passed through to the Daytona v2 `create()` (e.g. `labels`).

        Returns:
            `str`: Signed HTTPS preview URL for port 8000 (the base_url), valid for 24 hours.

        Raises:
            RuntimeError: If the sandbox does not start in time, or if `cmd` is
                given and the image's ENTRYPOINT/CMD serves port 8000.
            daytona.v2.QueueTimeoutError: If Daytona found no free capacity for
                the sandbox within `create_timeout`.
        """
        from daytona.v2 import ImageNotFoundError, SandboxTerminalStateError

        if port is not None and port != 8000:
            raise ValueError(
                f"DaytonaProvider only supports port 8000 (got {port}). "
                "The Daytona preview proxy routes to port 8000 inside the sandbox."
            )

        effective_image = image if image is not None else self._image
        if effective_image is None:
            raise ValueError(
                "DaytonaProvider requires an image. Pass it to the constructor "
                "or start_container()."
            )
        effective_env_vars = self._env_vars if env_vars is None else env_vars

        # Resolve the server command (may be None; discovery happens after
        # sandbox creation when we can inspect the filesystem).
        cmd = kwargs.pop("cmd", None) or self._cmd

        # CMD parsed from Dockerfile (populated for "dockerfile:" images).
        parsed_cmd: Optional[str] = None

        # Daytona queues work that finds no free capacity, for up to a day by
        # default. This limit keeps an image build or a sandbox from starting
        # after this call has given up.
        create_timeout_seconds = int(self._create_timeout)

        if effective_image.startswith("snapshot:"):
            source = effective_image[len("snapshot:") :]
        elif effective_image.startswith("dockerfile:"):
            dockerfile_path = effective_image[len("dockerfile:") :]
            meta = self._dockerfile_registry.get(dockerfile_path)
            if meta is None:
                raise ValueError(
                    f"No registered Dockerfile metadata for {dockerfile_path}. "
                    "Call DaytonaProvider.image_from_dockerfile() first."
                )
            parsed_cmd = meta["server_cmd"]

            # A fixed name keeps the uploaded context identical across starts,
            # so Daytona reuses it. The lock serializes concurrent starts in
            # this process and in other processes that share the context.
            context_dir = pathlib.Path(meta["context_dir"])
            tmp_path = context_dir / _BUILD_DOCKERFILE_NAME
            # BuildKit prefers <dockerfile>.dockerignore over the context-root
            # .dockerignore, so copy a companion ignore file next to the
            # renamed Dockerfile when the original has one.
            src_ignore = pathlib.Path(f"{dockerfile_path}.dockerignore")
            dst_ignore = context_dir / f"{_BUILD_DOCKERFILE_NAME}.dockerignore"
            copied_ignore = False
            with _locked_build_context(meta["context_dir"]):
                try:
                    tmp_path.write_text(meta["dockerfile_content"])
                    if (
                        src_ignore.is_file()
                        and src_ignore.resolve() != dst_ignore.resolve()
                    ):
                        dst_ignore.write_bytes(src_ignore.read_bytes())
                        copied_ignore = True
                    built = self._daytona.images.build_from_context(
                        meta["context_dir"],
                        dockerfile=_BUILD_DOCKERFILE_NAME,
                        region=self._target,
                        create_timeout_seconds=create_timeout_seconds,
                    )
                finally:
                    tmp_path.unlink(missing_ok=True)
                    if copied_ignore:
                        dst_ignore.unlink(missing_ok=True)
            if self._on_snapshot_create_logs is not None:
                self._daytona.images.follow_build_logs(
                    built.id,
                    on_logs=self._on_snapshot_create_logs,
                    timeout=self._create_timeout,
                )
            built = self._daytona.images.get(
                built.id, wait="ready", timeout=self._create_timeout
            )
            if built.status != "ready":
                raise RuntimeError(
                    f"Daytona image {built.id} is {built.status}: {built.error}"
                )
            source = built.id
        else:
            source = self._daytona.images.pull(
                effective_image,
                region=self._target,
                timeout=self._create_timeout,
                create_timeout_seconds=create_timeout_seconds,
            ).id

        lifecycle_policy: Dict[str, Any] = {
            "timeout_seconds": self._max_lifetime_seconds,
            "on_timeout": "delete",
        }
        if self._auto_stop_interval:
            lifecycle_policy["idle_expiry_seconds"] = self._auto_stop_interval * 60
            lifecycle_policy["on_idle_timeout"] = "delete"
        else:
            # -1 (daytona.v2.DISABLED) also drops an idle timeout inherited
            # from the project's lifecycle defaults.
            lifecycle_policy["idle_expiry_seconds"] = -1

        try:
            self._sandbox = self._daytona.create(
                source,
                env=effective_env_vars,
                resources=self._resources,
                lifecycle_policy=lifecycle_policy,
                region=self._target,
                wait_seconds=create_timeout_seconds + _CREATE_DEADLINE_MARGIN_S,
                create_timeout_seconds=create_timeout_seconds,
                **kwargs,
            )
        except ImageNotFoundError as error:
            if not effective_image.startswith("snapshot:"):
                raise
            # v2 lists a snapshot copied from v0 as ready, but does not find it here.
            raise ValueError(
                f"Daytona v2 found no image {source!r} to start. `snapshot:<name>` "
                "needs an image that was pulled or built on v2. A snapshot copied "
                "from Daytona v0 is listed there, but could not be started yet."
            ) from error
        except SandboxTerminalStateError as error:
            # Daytona keeps the failed sandbox for a day and returns it again to
            # a retry with the same name, so delete it.
            with suppress(Exception):
                self._daytona.delete(error.sandbox_id)
            raise

        try:
            if self._sandbox.state != "started":
                raise RuntimeError(
                    f"Daytona sandbox {self._sandbox.id} did not start within "
                    f"{create_timeout_seconds} s (state: {self._sandbox.state})."
                )

            if self._public:
                self._sandbox.ports.expose(8000, public=True)

            entrypoint = self._sandbox.process.connect("entrypoint")
            if cmd is not None:
                # The entrypoint is a protected process (kill() raises
                # ProtectedProcessError), so cmd cannot replace a server that it
                # runs. Give a slow one time to take the port.
                for _ in range(_ENTRYPOINT_MAX_ROUNDS):
                    waited = entrypoint.wait(timeout=_ENTRYPOINT_GRACE_S)
                    if self._sandbox.ports.is_in_use(8000):
                        raise RuntimeError(
                            "Port 8000 is already in use by the image "
                            "ENTRYPOINT/CMD, which Daytona runs as a protected "
                            "process that cannot be stopped. Omit cmd to use it "
                            "as the server, or use an image whose CMD leaves "
                            "port 8000 free."
                        )
                    if waited.reason != "timed_out":
                        break
            elif entrypoint.wait(timeout=_ENTRYPOINT_GRACE_S).reason != "timed_out":
                # The image CMD exited, so it is not the server.
                try:
                    cmd = self._discover_server_cmd(self._sandbox)
                except ValueError:
                    # Fall back to CMD parsed from Dockerfile (if available).
                    if parsed_cmd:
                        cmd = parsed_cmd
                    else:
                        raise

            if cmd is None:
                self._server_process = "entrypoint"
            else:
                self._server_process = self._sandbox.process.start(cmd).id

            # The token is embedded in the signed URL itself, so no extra
            # headers are needed.
            signed = self._sandbox.ports.signed_preview_link(
                8000, expires_in_seconds=86400
            )
            self._preview_url = signed.url
        except Exception:
            # A failed cleanup must not hide why the start failed.
            with suppress(Exception):
                self.stop_container()
            raise

        return self._preview_url

    @_outside_event_loop
    def refresh_preview_url(self) -> str:
        """Get a fresh signed preview URL (valid for 24h).

        Call this to get a new URL for sessions that outlive the previous
        one.  The returned URL points to the same sandbox — clients will
        need to reconnect using it.
        """
        if self._sandbox is None:
            raise RuntimeError("No active sandbox to refresh URL for.")
        signed = self._sandbox.ports.signed_preview_link(8000, expires_in_seconds=86400)
        self._preview_url = signed.url
        return self._preview_url

    @_outside_event_loop
    def stop_container(self) -> None:
        """Delete the Daytona sandbox."""
        if self._sandbox is None:
            return

        try:
            self._sandbox.delete()
        finally:
            self._sandbox = None
            self._server_process = None
            self._preview_url = None

    @_outside_event_loop
    def wait_for_ready(self, base_url: str, timeout_s: float = 120.0) -> None:
        """
        Poll the /health endpoint until the sandbox is ready.

        Uses a longer default timeout (120s) than Docker providers because
        Daytona sandboxes may have cold-start latency.

        Args:
            base_url (`str`):
                Preview URL returned by `start_container()`.
            timeout_s (`float`, *optional*, defaults to `120.0`):
                Maximum seconds to wait.

        Raises:
            TimeoutError: If the sandbox doesn't become ready in time.
            RuntimeError: If the server process exited.
        """
        import requests

        health_url = f"{base_url}/health"

        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                response = requests.get(health_url, timeout=5.0)
                if response.status_code == 200:
                    return
            except requests.RequestException:
                pass

            # Early exit: if the server process died, raise immediately
            # instead of waiting for the full health-check timeout.
            if self._sandbox is not None and self._server_process is not None:
                info = self._sandbox.process.get(self._server_process)
                if info.state == "terminal":
                    page = self._sandbox.process.connect(self._server_process).logs()
                    log = "".join(frame.data for frame in page.items)
                    raise RuntimeError(
                        f"Server process died (exit code {info.exit_code}).\n"
                        f"Log:\n{log}"
                    )

            time.sleep(1.0)

        raise TimeoutError(
            f"Daytona sandbox at {base_url} did not become ready within {timeout_s}s"
        )
