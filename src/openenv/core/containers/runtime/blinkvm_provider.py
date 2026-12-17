# SPDX-License-Identifier: BSD-3-Clause

"""
BlinkVM container provider for running OpenEnv environments in BlinkVM sandboxes.

Requires the ``blinkvm`` SDK: ``pip install openenv[blinkvm]``

Each BlinkVM sandbox is a Linux microVM started from a *template*, which BlinkVM
builds once from a Dockerfile. The provider builds (or reuses) a template for the
requested image, starts a sandbox from it, launches the OpenEnv server on port
8000, and returns a loopback URL that ``EnvClient`` connects to unchanged.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import pathlib
import re
import shlex
import tarfile
import time
from fnmatch import fnmatch
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlsplit

from ._server_config import parse_dockerfile_cmd, parse_openenv_app_field
from .providers import ContainerProvider

_DEFAULT_BLINKVM_PORT = 8000
_DEFAULT_API_URL = "https://api.blinkvm.dev"

# BlinkVM's SDK runs commands as the template's non-root ``user`` by default.
# OpenEnv images install into a root-owned /app and declare no USER, so
# ``docker run`` runs them as root; the provider does the same unless told
# otherwise.
_DEFAULT_USER = "root"

# Maximum sandbox lifetime in seconds. BlinkVM deletes the sandbox when it ends,
# so an orphaned sandbox (e.g. a crashed orchestrator) cannot run up cost.
_DEFAULT_SANDBOX_TIMEOUT_S = 3600

# Name of the Dockerfile inside the uploaded build-context archive.
_CONTEXT_DOCKERFILE = ".openenv.Dockerfile"

# Generated files left out of every build context, so running tests or the env
# locally does not change the context's hash and force a template rebuild.
_ALWAYS_IGNORED = (".git", "__pycache__", "*.pyc")


def _require_secure_url(url: str) -> str:
    """Enforce https upstream transport (RFC 002 security invariant S1).

    The offending URL is deliberately omitted from the error because a BlinkVM
    preview URL carries a signed token that must not leak into logs.
    """
    if not isinstance(url, str) or not url.lower().startswith("https://"):
        raise RuntimeError(
            "BlinkVM returned a non-HTTPS preview URL. OpenEnv requires "
            "encrypted transport to the sandbox. Refusing to connect over "
            "plaintext."
        )
    return url


def _split_preview_url(url: str) -> tuple[str, str]:
    """Split a signed preview URL into its origin and its ``odr_preview`` token.

    BlinkVM signs a preview as ``https://<port>-<id>.<domain>/?odr_preview=<token>``.
    The token also works as an ``odr_preview`` cookie on any path of that
    origin, which is how the loopback proxy forwards it.
    """
    parts = urlsplit(_require_secure_url(url))
    tokens = parse_qs(parts.query).get("odr_preview")
    if not tokens or not tokens[0]:
        raise RuntimeError(
            "BlinkVM returned a preview URL without an access token; cannot "
            "authenticate to the sandbox port."
        )
    return f"{parts.scheme}://{parts.netloc}", tokens[0]


def _read_dockerignore(ctx: pathlib.Path) -> List[str]:
    path = ctx / ".dockerignore"
    if not path.is_file():
        return []
    patterns = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and not line.startswith("!"):
            patterns.append(line.strip("/"))
    return patterns


def _is_ignored(rel_path: str, patterns: List[str]) -> bool:
    """True when *rel_path*, one of its parent directories, or (for the
    ``_ALWAYS_IGNORED`` patterns) any one path component matches a pattern."""
    parts = rel_path.split("/")
    candidates = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    if any(fnmatch(c, p) for c in candidates for p in patterns):
        return True
    return any(fnmatch(part, p) for part in parts for p in _ALWAYS_IGNORED)


def _build_context_archive(ctx: pathlib.Path, dockerfile_content: str) -> bytes:
    """Pack the build context as a deterministic ``.tar.gz``.

    Entries are sorted and their metadata zeroed, so identical content gives
    identical bytes (and so the same template name). ``.dockerignore`` patterns
    are honored (negations are not supported); ``.git``, ``__pycache__`` and
    ``*.pyc`` are always left out, and symlinks are skipped. The Dockerfile
    itself is stored at ``_CONTEXT_DOCKERFILE``.
    """
    patterns = [*_ALWAYS_IGNORED, *_read_dockerignore(ctx)]
    files = []
    for path in sorted(ctx.rglob("*")):
        rel = path.relative_to(ctx).as_posix()
        if path.is_file() and not path.is_symlink() and not _is_ignored(rel, patterns):
            files.append((rel, path))

    def _add(tar: tarfile.TarFile, name: str, data: bytes, mode: int) -> None:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mode = mode
        tar.addfile(info, io.BytesIO(data))

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for rel, path in files:
            mode = 0o755 if os.access(path, os.X_OK) else 0o644
            _add(tar, rel, path.read_bytes(), mode)
        _add(tar, _CONTEXT_DOCKERFILE, dockerfile_content.encode(), 0o644)

    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz:
        gz.write(raw.getvalue())
    return out.getvalue()


def _template_name(label: str, *parts: Any) -> str:
    """A stable BlinkVM template name: a readable label plus a content hash."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else repr(part).encode())
        digest.update(b"\0")
    slug = re.sub(r"[^a-z0-9-]+", "-", label.lower().replace("_", "-")).strip("-")
    return f"openenv-{slug[:40] or 'env'}-{digest.hexdigest()[:10]}"


class _DefaultBlinkVMAdapter:
    """Thin adapter over the ``blinkvm`` SDK and BlinkVM's template REST API.

    The provider talks to this private adapter instead of spreading SDK details
    through its own logic; tests inject a duck-typed fake in its place.
    Templates are built over REST because a Dockerfile's own ``COPY`` lines need
    a build-context upload, which the SDK's template builder does not send.
    """

    def __init__(self, *, api_key: Optional[str], api_url: Optional[str]):
        import blinkvm

        self._blinkvm = blinkvm
        self._api_key = api_key or os.environ.get("BLINK_SANDBOX_API_KEY")
        if not self._api_key:
            raise ValueError(
                "BlinkVMProvider needs an API key. Pass api_key= or set "
                "BLINK_SANDBOX_API_KEY (create one at https://blinkvm.dev)."
            )
        self._api_url = (
            api_url or os.environ.get("BLINK_SANDBOX_URL") or _DEFAULT_API_URL
        ).rstrip("/")

    def _http(self) -> Any:
        import httpx

        return httpx.Client(
            base_url=f"{self._api_url}/v1",
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=60.0,
        )

    def template_status(self, name: str) -> Optional[str]:
        """``"ready"``, ``"building"``, ``"failed"``, or ``None`` when absent."""
        with self._http() as http:
            res = http.get(f"/templates/{name}")
            if res.status_code == 404:
                return None
            res.raise_for_status()
            return res.json().get("status")

    def build_template(
        self,
        *,
        name: str,
        dockerfile: Optional[str],
        context: Optional[bytes],
        cpu_count: Optional[int],
        memory_mb: Optional[int],
        timeout: float,
        on_build_logs: Optional[Callable[[str], None]],
    ) -> None:
        """Build template *name* and wait until it is ready."""
        import httpx

        body: Dict[str, Any] = {"name": name}
        if cpu_count:
            body["cpuCount"] = cpu_count
        if memory_mb:
            body["memoryMB"] = memory_mb
        with self._http() as http:
            if context is not None:
                upload = http.post("/templates/uploads", json={})
                upload.raise_for_status()
                upload_info = upload.json()
                put = httpx.put(upload_info["url"], content=context, timeout=300.0)
                if put.status_code >= 400:
                    # The presigned upload URL is a credential: keep it out
                    # of the error.
                    raise RuntimeError(
                        "Uploading the build context to BlinkVM failed with "
                        f"HTTP {put.status_code}."
                    )
                body["contextUploadId"] = upload_info["uploadId"]
                body["dockerfilePath"] = _CONTEXT_DOCKERFILE
            else:
                body["dockerfile"] = dockerfile
            res = http.post("/templates", json=body)
            res.raise_for_status()
            self._wait(http, name, res.json().get("status"), timeout, on_build_logs)

    def wait_for_template(
        self,
        *,
        name: str,
        timeout: float,
        on_build_logs: Optional[Callable[[str], None]],
    ) -> None:
        """Wait for a template build already in progress (e.g. another process's)."""
        with self._http() as http:
            self._wait(http, name, "building", timeout, on_build_logs)

    @staticmethod
    def _wait(
        http: Any,
        name: str,
        status: Optional[str],
        timeout: float,
        on_build_logs: Optional[Callable[[str], None]],
    ) -> None:
        seen = 0
        deadline = time.time() + timeout
        while True:
            if on_build_logs is not None:
                logs = http.get(f"/templates/{name}/logs")
                if logs.is_success:
                    lines = logs.json().get("logs", [])
                    for line in lines[seen:]:
                        on_build_logs(line)
                    seen = len(lines)
            if status == "ready":
                return
            if status != "building":
                raise RuntimeError(
                    f"BlinkVM template {name} failed to build. Read its log "
                    f"with GET /v1/templates/{name}/logs."
                )
            if time.time() > deadline:
                raise TimeoutError(
                    f"BlinkVM template {name} is still building after {timeout}s."
                )
            time.sleep(3.0)
            res = http.get(f"/templates/{name}")
            res.raise_for_status()
            status = res.json().get("status")

    def create_sandbox(
        self,
        *,
        template: str,
        timeout: int,
        envs: Optional[Dict[str, str]],
        extra: Dict[str, Any],
    ) -> Any:
        kwargs: Dict[str, Any] = {
            "template": template,
            "timeout": timeout,
            "api_key": self._api_key,
            "api_url": self._api_url,
            **extra,
        }
        if envs:
            kwargs["envs"] = dict(envs)
        return self._blinkvm.Sandbox.create(**kwargs)

    def exec(self, sandbox: Any, command: str, *, user: str, timeout: int = 10) -> str:
        """Run *command* through a shell inside *sandbox* and return its stdout."""
        try:
            return (
                sandbox.commands.run(command, user=user, timeout=timeout).stdout or ""
            )
        except self._blinkvm.CommandExitException as exc:
            return exc.stdout or ""

    def preview_url(self, sandbox: Any, port: int, ttl_seconds: int) -> str:
        return sandbox.ports.preview_url(port, ttl_seconds=ttl_seconds)

    def kill(self, sandbox: Any) -> None:
        sandbox.kill()


class BlinkVMProvider(ContainerProvider):
    """
    Container provider that runs environments in BlinkVM sandboxes.

    ``start_container``'s ``image`` is a registry image (``"echo-env:latest"``),
    a ``"dockerfile:<path>"`` reference returned by :meth:`image_from_dockerfile`,
    or ``"template:<name>"`` for a BlinkVM template your team already built.
    Registry images and Dockerfiles are built into a BlinkVM template on first
    use and reused afterwards: the template name carries a hash of the image
    reference (or of the Dockerfile and its build context), so a change gets a
    new template.

    BlinkVM ports are private: a signed preview token authorizes each request.
    ``EnvClient`` appends paths to its ``base_url``, so the provider serves the
    sandbox's port 8000 through a loopback proxy (the one
    ``HFSandboxProvider`` uses) that adds the token as a cookie and forwards
    over https/wss. The returned ``base_url`` is that ``http://127.0.0.1``
    address; traffic leaves the machine only over TLS. The token lives as long
    as the sandbox (``timeout``) and never appears in errors.

    The provider is secure by default: it never surfaces raw sandbox output
    unless ``surface_server_logs=True``. Only one sandbox is active per provider:
    calling ``start_container`` again before ``stop_container()``/``close()``
    raises ``RuntimeError``.

    Example:
        ```python
        image = BlinkVMProvider.image_from_dockerfile("envs/echo_env/server/Dockerfile")
        with BlinkVMProvider(image=image) as provider:
            base_url = provider.start_container()
            provider.wait_for_ready(base_url)
        # sandbox deleted on exit
        ```
    """

    _dockerfile_registry: Dict[str, Dict[str, Any]] = {}

    def __init__(
        self,
        *,
        image: Optional[str] = None,
        env_vars: Optional[Dict[str, str]] = None,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        timeout: int = _DEFAULT_SANDBOX_TIMEOUT_S,
        cmd: Optional[str] = None,
        cpu_count: Optional[int] = None,
        memory_mb: Optional[int] = None,
        user: str = _DEFAULT_USER,
        build_timeout: float = 1800,
        on_build_logs: Optional[Callable[[str], None]] = None,
        surface_server_logs: bool = False,
        _adapter: Any = None,
    ):
        """
        Args:
            image (`str`, *optional*):
                Registry image, ``"dockerfile:<path>"`` or ``"template:<name>"``
                source to use when ``start_container()`` is called without an
                image.
            env_vars (`dict`, *optional*):
                Environment variables to use when ``start_container()`` is
                called without explicit ``env_vars``.
            api_key (`str`, *optional*):
                BlinkVM API key. Falls back to the ``BLINK_SANDBOX_API_KEY``
                environment variable.
            api_url (`str`, *optional*):
                BlinkVM API URL. Falls back to ``BLINK_SANDBOX_URL``, then to
                ``https://api.blinkvm.dev``.
            timeout (`int`, *optional*, defaults to `3600`):
                Maximum sandbox lifetime in seconds. BlinkVM deletes the sandbox
                when it ends.
            cmd (`str`, *optional*):
                Shell command to start the server inside the sandbox. When
                omitted, the command is auto-discovered from ``openenv.yaml``
                (falling back to the Dockerfile ``CMD``).
            cpu_count (`int`, *optional*):
                vCPUs of the sandboxes, set on the template the provider builds.
                When `None`, BlinkVM's default applies.
            memory_mb (`int`, *optional*):
                Memory in MiB of the sandboxes, set on the template the provider
                builds. When `None`, BlinkVM's default applies.
            user (`str`, *optional*, defaults to `"root"`):
                User the provider's commands and the server run as. ``root``
                matches what ``docker run`` gives an image that declares no
                ``USER``; set it for an image whose server expects another user.
            build_timeout (`float`, *optional*, defaults to `1800`):
                Seconds to wait for a template build.
            on_build_logs (`Callable[[str], None]`, *optional*):
                Called with each template build log line. Build logs are not
                forwarded unless this is set.
            surface_server_logs (`bool`, *optional*, defaults to `False`):
                When `False` (default), captured sandbox output is withheld from
                raised errors so secrets the workload printed cannot leak into
                orchestrator/CI logs. When `True`, a best-effort redacted,
                length-bounded excerpt is included in startup-crash errors.
        """
        self._image = image
        self._env_vars = env_vars
        self._timeout = timeout
        self._cmd = cmd
        self._cpu_count = cpu_count
        self._memory_mb = memory_mb
        self._user = user
        self._build_timeout = build_timeout
        self._on_build_logs = on_build_logs
        self._surface_server_logs = surface_server_logs
        self._sandbox: Any = None
        self._proxy: Any = None
        self._base_url: Optional[str] = None
        # Injected env-var values, used to scrub captured server output before
        # it is ever surfaced in an error.
        self._redact_values: set[str] = set()

        if _adapter is None:
            # Import eagerly (inside the adapter) so SDK/configuration errors
            # surface at construction.
            self._adapter: Any = _DefaultBlinkVMAdapter(
                api_key=api_key, api_url=api_url
            )
        else:
            self._adapter = _adapter

    def _discover_server_cmd(self, port: int = _DEFAULT_BLINKVM_PORT) -> str:
        """Discover the server command from ``openenv.yaml`` inside the sandbox.

        Finds the file, reads the ``app`` field, and constructs a command
        of the form ``cd <env_root> && python -m uvicorn <app> --host 0.0.0.0 --port <port>``.

        Raises:
            ValueError: If ``openenv.yaml`` is not found or lacks an ``app`` field.
        """
        yaml_path = self._find_openenv_yaml()
        if yaml_path is None:
            raise ValueError(
                "Could not find openenv.yaml inside the sandbox. "
                "Pass an explicit cmd= to BlinkVMProvider or start_container()."
            )

        content = self._adapter.exec(
            self._sandbox, f"cat {shlex.quote(yaml_path)}", user=self._user
        )
        app = self._parse_app_field(content)
        if app is None:
            raise ValueError(
                f"openenv.yaml at {yaml_path} does not contain an 'app' field. "
                "Pass an explicit cmd= to BlinkVMProvider or start_container()."
            )

        # The directory containing openenv.yaml is the env root
        env_root = yaml_path.rsplit("/", 1)[0]
        return (
            f"cd {shlex.quote(env_root)} && "
            f"python -m uvicorn {shlex.quote(app)} --host 0.0.0.0 --port {port}"
        )

    def _find_openenv_yaml(self) -> Optional[str]:
        """Locate ``openenv.yaml`` inside the sandbox.

        Tries the modern layout path ``/app/env/openenv.yaml`` first,
        then falls back to a ``find`` command for the old layout.
        """
        # Fast path: modern Dockerfile layout
        out = self._adapter.exec(
            self._sandbox,
            "test -f /app/env/openenv.yaml && echo found",
            user=self._user,
        )
        if "found" in (out or ""):
            return "/app/env/openenv.yaml"

        # Fallback: search for it (redirect stderr so error messages
        # like "No such file or directory" don't get mistaken for paths).
        path = self._adapter.exec(
            self._sandbox,
            "find /app -maxdepth 4 -name openenv.yaml -print -quit 2>/dev/null",
            user=self._user,
        ).strip()
        if path and path.startswith("/"):
            return path

        return None

    @staticmethod
    def _parse_app_field(yaml_content: str) -> Optional[str]:
        """Extract the ``app`` value from raw openenv.yaml content."""
        return parse_openenv_app_field(yaml_content)

    @staticmethod
    def _parse_dockerfile_cmd(dockerfile_content: str) -> Optional[str]:
        """Extract the server command from the last ``CMD`` in a Dockerfile."""
        return parse_dockerfile_cmd(dockerfile_content)

    @classmethod
    def image_from_dockerfile(
        cls,
        dockerfile_path: str,
        context_dir: Optional[str] = None,
    ) -> str:
        """Validate a Dockerfile and return a ``dockerfile:`` URI for
        :meth:`start_container`.

        Eagerly validates the Dockerfile (existence, COPY sources) and stores
        its metadata in an internal registry. The BlinkVM template is built
        later, inside ``start_container``, from the Dockerfile as written
        (multi-stage builds and BuildKit cache mounts work) and its build
        context, uploaded as an archive that honors ``.dockerignore``.

        Args:
            dockerfile_path (`str`):
                Path to the Dockerfile on disk.
            context_dir (`str`, *optional*):
                Build context directory.  Defaults to the Dockerfile's
                grandparent directory, matching the ``openenv init``
                convention where Dockerfiles live in
                ``<env>/server/Dockerfile`` and the build context is
                ``<env>/``.  Pass explicitly for non-standard layouts
                (e.g. ``context_dir="."`` for repo-root contexts).

        Returns:
            `str`: A ``"dockerfile:<abs_path>"`` string to pass to
            ``start_container``.

        Raises:
            FileNotFoundError: If *dockerfile_path* does not exist.
            ValueError: If *context_dir* is given but does not exist,
                or if COPY sources in the Dockerfile cannot be found
                under the resolved context directory.
        """
        src = pathlib.Path(dockerfile_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Dockerfile not found: {dockerfile_path}")

        if context_dir is not None:
            ctx = pathlib.Path(context_dir).resolve()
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

        cls._dockerfile_registry[str(src)] = {
            "dockerfile_path": str(src),
            "context_dir": str(ctx),
            "server_cmd": cls._parse_dockerfile_cmd(content),
        }

        return f"dockerfile:{src}"

    def _resolve_template(self, image: str) -> str:
        """Return the BlinkVM template for *image*, building it if needed."""
        if image.startswith("template:"):
            return image[len("template:") :]

        context: Optional[bytes] = None
        dockerfile: Optional[str] = None
        if image.startswith("dockerfile:"):
            path = image[len("dockerfile:") :]
            meta = self._dockerfile_registry.get(path)
            if meta is None:
                raise ValueError(
                    f"No registered Dockerfile metadata for {path}. "
                    "Call BlinkVMProvider.image_from_dockerfile() first."
                )
            src = pathlib.Path(meta["dockerfile_path"])
            context = _build_context_archive(
                pathlib.Path(meta["context_dir"]), src.read_text()
            )
            label = src.parent.parent.name or src.parent.name
            name = _template_name(label, context, self._cpu_count, self._memory_mb)
        else:
            # Plain registry image (e.g. "echo-env:latest").
            dockerfile = f"FROM {image}\n"
            label = image.rsplit("/", 1)[-1].split(":", 1)[0].split("@", 1)[0]
            name = _template_name(label, image, self._cpu_count, self._memory_mb)

        status = self._adapter.template_status(name)
        if status == "building":
            self._adapter.wait_for_template(
                name=name,
                timeout=self._build_timeout,
                on_build_logs=self._on_build_logs,
            )
        elif status != "ready":
            self._adapter.build_template(
                name=name,
                dockerfile=dockerfile,
                context=context,
                cpu_count=self._cpu_count,
                memory_mb=self._memory_mb,
                timeout=self._build_timeout,
                on_build_logs=self._on_build_logs,
            )
        return name

    def start_container(
        self,
        image: Optional[str] = None,
        port: Optional[int] = None,
        env_vars: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> str:
        """
        Create a BlinkVM sandbox from a Docker image, Dockerfile or template.

        The server command is launched in the background after the sandbox
        starts. It is resolved in order:

        1. Explicit ``cmd`` passed to the constructor.
        2. ``cmd`` key in ``**kwargs`` (popped before forwarding).
        3. Auto-discovered from ``openenv.yaml`` inside the sandbox.
        4. ``CMD`` parsed from the Dockerfile (when *image* came from
           ``image_from_dockerfile``).

        Args:
            image (`str`, *optional*):
                Registry image (e.g. ``"echo-env:latest"``),
                ``"dockerfile:<path>"`` returned by
                :meth:`image_from_dockerfile`, or ``"template:<name>"``. May
                be omitted when supplied to the constructor.
            port (`int`, *optional*):
                Must be ``None`` or ``8000``; other ports raise ``ValueError``.
            env_vars (`dict`, *optional*):
                Environment variables forwarded to the sandbox.
            **kwargs:
                ``cmd`` (`str`) to override the server command; any remaining
                keyword arguments are forwarded to ``blinkvm.Sandbox.create``.

        Returns:
            `str`: Loopback URL of the proxy to the sandbox (base_url).
        """
        if self._sandbox is not None or self._proxy is not None:
            raise RuntimeError(
                "BlinkVMProvider already has an active sandbox. Call "
                "stop_container() (or close()) before starting another — a "
                "second start would orphan the running sandbox."
            )

        if port is not None and port != _DEFAULT_BLINKVM_PORT:
            raise ValueError(
                f"BlinkVMProvider only supports port {_DEFAULT_BLINKVM_PORT} "
                f"(got {port})."
            )

        effective_image = image if image is not None else self._image
        if effective_image is None:
            raise ValueError(
                "BlinkVMProvider requires an image. Pass it to the constructor "
                "or start_container()."
            )
        effective_env_vars = self._env_vars if env_vars is None else env_vars

        # Resolve the server command (may be None; discovery happens after
        # sandbox creation when we can inspect the filesystem).
        cmd = kwargs.pop("cmd", None) or self._cmd

        # CMD parsed from Dockerfile (populated for "dockerfile:" images).
        parsed_cmd: Optional[str] = None
        if effective_image.startswith("dockerfile:"):
            meta = self._dockerfile_registry.get(effective_image[len("dockerfile:") :])
            if meta is not None:
                parsed_cmd = meta.get("server_cmd")

        template = self._resolve_template(effective_image)

        # Record injected secret values so captured server output can be
        # scrubbed before it is ever surfaced in an error.
        self._redact_values = {
            value for value in (effective_env_vars or {}).values() if value
        }

        try:
            self._sandbox = self._adapter.create_sandbox(
                template=template,
                timeout=self._timeout,
                envs=effective_env_vars,
                extra=dict(kwargs),
            )
        except Exception:
            self._redact_values = set()
            raise

        try:
            # Discover server command from openenv.yaml if not explicitly set.
            if cmd is None:
                try:
                    cmd = self._discover_server_cmd()
                except ValueError:
                    # Fall back to CMD parsed from Dockerfile (if available).
                    if parsed_cmd:
                        cmd = parsed_cmd
                    else:
                        raise

            # Launch the server in the background. Write the PID so we can
            # check whether the process crashed in wait_for_ready().
            escaped_cmd = shlex.quote(cmd)
            self._adapter.exec(
                self._sandbox,
                f"nohup bash -c {escaped_cmd} > /tmp/openenv-server.log 2>&1 &"
                " echo $! > /tmp/openenv-server.pid",
                user=self._user,
            )

            # A signed preview token for port 8000 that lives as long as the
            # sandbox, served through a loopback proxy that sends it as a
            # cookie (EnvClient appends /ws and /health to base_url, which a
            # query-string token does not survive).
            origin, token = _split_preview_url(
                self._adapter.preview_url(
                    self._sandbox, _DEFAULT_BLINKVM_PORT, self._timeout
                )
            )
            from .hf_sandbox_provider import _LocalAuthProxy

            self._proxy = _LocalAuthProxy(
                target_url=origin, headers={"Cookie": f"odr_preview={token}"}
            )
            self._base_url = self._proxy.start()
        except Exception:
            # A cleanup failure here must not mask the original error: swallow
            # any exception from stop_container() so the root cause propagates.
            try:
                self.stop_container()
            except Exception:
                pass
            raise

        return self._base_url

    def stop_container(self) -> None:
        """Stop the loopback proxy and delete the BlinkVM sandbox."""
        proxy, sandbox = self._proxy, self._sandbox
        self._proxy = None
        self._sandbox = None
        self._base_url = None
        self._redact_values = set()
        try:
            if proxy is not None:
                proxy.stop()
        finally:
            if sandbox is not None:
                self._adapter.kill(sandbox)

    def close(self) -> None:
        """Stop the active sandbox.

        Overrides the base no-op so a caller holding a bare ``ContainerProvider``
        reference can release the sandbox polymorphically (also invoked on
        context-manager exit).
        """
        self.stop_container()

    @property
    def base_url(self) -> str:
        """URL returned by the last ``start_container``."""
        if self._base_url is None:
            raise RuntimeError(
                "BlinkVMProvider has no active base_url. Start the provider "
                "before reading base_url."
            )
        return self._base_url

    def _redact(self, text: str, *, max_chars: int = 2000) -> str:
        """Scrub injected secret values and bound length before surfacing output.

        Replaces any injected env-var value with `***` and keeps only the tail.
        This is best-effort (exact-match only), which is why server output is
        withheld entirely unless ``surface_server_logs=True``.
        """
        redacted = text or ""
        for value in self._redact_values:
            redacted = redacted.replace(value, "***")
        if len(redacted) > max_chars:
            redacted = "...(truncated)...\n" + redacted[-max_chars:]
        return redacted

    def _server_died_message(self) -> str:
        """Build the startup-crash error, secure by default."""
        base = (
            "BlinkVM sandbox server process died during startup. Server output "
            "is not surfaced to avoid leaking secrets injected into the "
            "sandbox; retrieve /tmp/openenv-server.log from the sandbox out of "
            "band, or construct the provider with surface_server_logs=True to "
            "include a redacted excerpt."
        )
        if not self._surface_server_logs or self._sandbox is None:
            return base

        log = self._redact(
            self._adapter.exec(
                self._sandbox,
                "cat /tmp/openenv-server.log 2>/dev/null",
                user=self._user,
            )
        )
        return (
            "BlinkVM sandbox server process died during startup. The excerpt "
            "below is the sandbox server output with injected secret values "
            "redacted (best-effort); it may still contain secrets the workload "
            f"printed by other means.\nLog (redacted):\n{log}"
        )

    def wait_for_ready(self, base_url: str, timeout_s: float = 120.0) -> None:
        """
        Poll the /health endpoint until the sandbox is ready.

        Args:
            base_url (`str`):
                URL returned by ``start_container()``.
            timeout_s (`float`, *optional*, defaults to `120.0`):
                Maximum seconds to wait.

        Raises:
            TimeoutError: If the sandbox doesn't become ready in time.
            RuntimeError: If the server process died (detected via PID check).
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
            if self._sandbox is not None:
                out = self._adapter.exec(
                    self._sandbox,
                    "kill -0 $(cat /tmp/openenv-server.pid) 2>/dev/null"
                    " && echo RUNNING || echo DEAD",
                    user=self._user,
                )
                if "DEAD" in (out or ""):
                    raise RuntimeError(self._server_died_message())

            time.sleep(1.0)

        raise TimeoutError(f"BlinkVM sandbox did not become ready within {timeout_s}s.")


__all__ = ["BlinkVMProvider"]
