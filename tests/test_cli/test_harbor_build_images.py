"""Tests for `openenv.harbor.images` and `openenv harbor build-images`."""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openenv.cli.commands.harbor import app
from openenv.harbor.images import (
    audit_environment,
    build_copy_layer_tar,
    build_harbor_images,
    classify_dockerfile,
    compute_environment_hash,
    DockerBuildxBuilder,
    ensure_hf_container_repo,
    HarborImageError,
    HF_REGISTRY,
    HF_REGISTRY_REALM,
    KanikoHFJobsBuilder,
    OCIRegistryClient,
    parse_image_ref,
    parse_kaniko_digest,
    plan_harbor_images,
    resolve_registry_credentials,
    sanitize_tag,
    update_task_toml,
    verify_harbor_images,
)
from typer.testing import CliRunner

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


def _sha(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


class FakeOCIRegistry:
    """In-memory OCI Distribution v2 registry supporting Bearer auth, multi-arch, and uploads."""

    def __init__(self, *, require_push_auth: bool = True) -> None:
        self.require_push_auth = require_push_auth
        self.blobs: dict[str, dict[str, bytes]] = {}  # repo -> {digest: bytes}
        self.manifests: dict[
            str, dict[str, tuple[bytes, str]]
        ] = {}  # repo -> {ref: (bytes, media_type)}
        self.uploads: dict[str, str] = {}  # upload_id -> repo
        self.blob_uploads_count = 0
        self.expected_creds = ("testuser", "testpass")
        self.valid_push_token = "tok-push-ok"
        self.valid_pull_token = "tok-pull-ok"

    def seed_image(
        self,
        repo: str,
        tag: str,
        *,
        os_name: str = "linux",
        arch: str = "amd64",
        multi_arch: bool = False,
        workdir: str = "/",
        dirs: tuple[str, ...] = (),
    ) -> str:
        tar_buf = io.BytesIO()
        with tarfile.open(
            fileobj=tar_buf, mode="w", format=tarfile.PAX_FORMAT
        ) as base_tar:
            for d in dirs:
                d_info = tarfile.TarInfo(name=d.strip("/"))
                d_info.type = tarfile.DIRTYPE
                d_info.mode = 0o755
                d_info.mtime = 0
                base_tar.addfile(d_info)
            f_info = tarfile.TarInfo(name="etc/os-release")
            f_info.size = 3
            f_info.mode = 0o644
            f_info.mtime = 0
            base_tar.addfile(f_info, io.BytesIO(b"ok\n"))
        layer_raw = tar_buf.getvalue()
        layer_gz = gzip.compress(layer_raw, mtime=0)
        layer_digest = _sha(layer_gz)
        config_doc = {
            "os": os_name,
            "architecture": arch,
            "config": {"Env": ["PATH=/usr/bin:/bin"], "WorkingDir": workdir},
            "rootfs": {"type": "layers", "diff_ids": [_sha(layer_raw)]},
            "history": [{"created_by": "base"}],
        }
        config_bytes = json.dumps(config_doc, sort_keys=True).encode()
        config_digest = _sha(config_bytes)
        manifest_doc = {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "size": len(config_bytes),
                "digest": config_digest,
            },
            "layers": [
                {
                    "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                    "size": len(layer_gz),
                    "digest": layer_digest,
                }
            ],
        }
        manifest_bytes = json.dumps(manifest_doc, sort_keys=True).encode()
        manifest_digest = _sha(manifest_bytes)

        self.blobs.setdefault(repo, {})[layer_digest] = layer_gz
        self.blobs[repo][config_digest] = config_bytes
        self.manifests.setdefault(repo, {})[manifest_digest] = (
            manifest_bytes,
            manifest_doc["mediaType"],
        )

        if multi_arch:
            arm_doc = {**config_doc, "architecture": "arm64"}
            arm_cfg = json.dumps(arm_doc, sort_keys=True).encode()
            arm_cfg_d = _sha(arm_cfg)
            self.blobs[repo][arm_cfg_d] = arm_cfg
            arm_m = json.dumps(
                {
                    **manifest_doc,
                    "config": {
                        "mediaType": "application/vnd.oci.image.config.v1+json",
                        "size": len(arm_cfg),
                        "digest": arm_cfg_d,
                    },
                },
                sort_keys=True,
            ).encode()
            arm_m_d = _sha(arm_m)
            self.manifests[repo][arm_m_d] = (arm_m, manifest_doc["mediaType"])
            index_doc = {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {
                        "mediaType": manifest_doc["mediaType"],
                        "size": len(arm_m),
                        "digest": arm_m_d,
                        "platform": {"os": "linux", "architecture": "arm64"},
                    },
                    {
                        "mediaType": manifest_doc["mediaType"],
                        "size": len(manifest_bytes),
                        "digest": manifest_digest,
                        "platform": {"os": os_name, "architecture": arch},
                    },
                ],
            }
            index_bytes = json.dumps(index_doc, sort_keys=True).encode()
            index_digest = _sha(index_bytes)
            self.manifests[repo][index_digest] = (index_bytes, index_doc["mediaType"])
            self.manifests[repo][tag] = (index_bytes, index_doc["mediaType"])
            return manifest_digest

        self.manifests[repo][tag] = (manifest_bytes, manifest_doc["mediaType"])
        return manifest_digest

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/token":
            scope = request.url.params.get("scope", "")
            auth = request.headers.get("Authorization", "")
            if "push" in scope and self.require_push_auth:
                expected = (
                    "Basic "
                    + base64.b64encode(
                        f"{self.expected_creds[0]}:{self.expected_creds[1]}".encode()
                    ).decode()
                )
                if auth != expected:
                    return httpx.Response(401, json={"error": "unauthorized"})
                return httpx.Response(200, json={"token": self.valid_push_token})
            return httpx.Response(200, json={"token": self.valid_pull_token})

        auth = request.headers.get("Authorization", "")
        is_write = request.method in {"POST", "PUT"}

        if path.startswith("/v2/") and "/manifests/" in path:
            rest = path[len("/v2/") :]
            repo, ref = rest.split("/manifests/", 1)
            if is_write:
                if self.require_push_auth and auth != f"Bearer {self.valid_push_token}":
                    return httpx.Response(
                        401,
                        headers={
                            "WWW-Authenticate": (
                                f'Bearer realm="{request.url.scheme}://{request.url.netloc.decode()}/token",'
                                f'service="fake",scope="repository:{repo}:pull,push"'
                            )
                        },
                    )
                raw = request.content
                digest = _sha(raw)
                mt = request.headers.get("Content-Type", "")
                self.manifests.setdefault(repo, {})[ref] = (raw, mt)
                self.manifests[repo][digest] = (raw, mt)
                return httpx.Response(201, headers={"Docker-Content-Digest": digest})

            if auth not in {
                f"Bearer {self.valid_pull_token}",
                f"Bearer {self.valid_push_token}",
            }:
                return httpx.Response(
                    401,
                    headers={
                        "WWW-Authenticate": (
                            f'Bearer realm="{request.url.scheme}://{request.url.netloc.decode()}/token",'
                            f'service="fake",scope="repository:{repo}:pull"'
                        )
                    },
                )
            entry = self.manifests.get(repo, {}).get(ref)
            if not entry:
                return httpx.Response(404)
            raw, mt = entry
            return httpx.Response(
                200,
                content=raw,
                headers={
                    "Content-Type": mt,
                    "Docker-Content-Digest": _sha(raw),
                },
            )

        if path.startswith("/v2/") and "/blobs/uploads/" in path:
            rest = path[len("/v2/") :]
            repo, tail = rest.split("/blobs/uploads/", 1)
            if self.require_push_auth and auth != f"Bearer {self.valid_push_token}":
                return httpx.Response(
                    401,
                    headers={
                        "WWW-Authenticate": (
                            f'Bearer realm="{request.url.scheme}://{request.url.netloc.decode()}/token",'
                            f'service="fake",scope="repository:{repo}:pull,push"'
                        )
                    },
                )
            if request.method == "POST":
                mount = request.url.params.get("mount")
                src_repo = request.url.params.get("from")
                if mount and src_repo and mount in self.blobs.get(src_repo, {}):
                    self.blobs.setdefault(repo, {})[mount] = self.blobs[src_repo][mount]
                    return httpx.Response(201)
                uid = f"u{len(self.uploads) + 1}"
                self.uploads[uid] = repo
                return httpx.Response(
                    202, headers={"Location": f"/v2/{repo}/blobs/uploads/{uid}"}
                )
            if request.method == "PUT":
                digest = request.url.params.get("digest", "")
                raw = request.content
                assert _sha(raw) == digest
                self.blobs.setdefault(repo, {})[digest] = raw
                self.blob_uploads_count += 1
                return httpx.Response(201, headers={"Docker-Content-Digest": digest})

        if path.startswith("/v2/") and "/blobs/" in path:
            rest = path[len("/v2/") :]
            repo, digest = rest.split("/blobs/", 1)
            if auth not in {
                f"Bearer {self.valid_pull_token}",
                f"Bearer {self.valid_push_token}",
            }:
                return httpx.Response(
                    401,
                    headers={
                        "WWW-Authenticate": (
                            f'Bearer realm="{request.url.scheme}://{request.url.netloc.decode()}/token",'
                            f'service="fake",scope="repository:{repo}:pull"'
                        )
                    },
                )
            blob = self.blobs.get(repo, {}).get(digest)
            if blob is None:
                return httpx.Response(404)
            if request.method == "HEAD":
                return httpx.Response(200, headers={"Content-Length": str(len(blob))})
            return httpx.Response(200, content=blob)

        return httpx.Response(404)


def _write_task(
    root: Path,
    name: str,
    *,
    dockerfile: str | None = None,
    env_files: dict[str, str] | None = None,
    docker_image: str | None = None,
    tests_files: dict[str, str] | None = None,
    solution_files: dict[str, str] | None = None,
) -> Path:
    task_dir = root / name
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    env_block = "[environment]\ncpus = 1\nmemory_mb = 512\n"
    if docker_image is not None:
        env_block = f'[environment]\ndocker_image = "{docker_image}"\ncpus = 1\nmemory_mb = 512\n'
    (task_dir / "task.toml").write_text(
        f'version = "1.0"\n[agent]\ntimeout_sec = 300\n{env_block}\n'
        "[verifier]\ntimeout_sec = 300\n[verifier.environment]\ncpus = 1\n",
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Fix the bug.\n", encoding="utf-8")
    if dockerfile is not None:
        (task_dir / "environment" / "Dockerfile").write_text(
            dockerfile, encoding="utf-8"
        )
    for rel, content in (env_files or {}).items():
        p = task_dir / "environment" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    for rel, content in (tests_files or {}).items():
        p = task_dir / "tests" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    for rel, content in (solution_files or {}).items():
        p = task_dir / "solution" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return task_dir


def test_parse_image_ref_and_sanitize_tag():
    py = parse_image_ref("python:3.12-slim")
    assert py.registry == "registry-1.docker.io"
    assert py.display_registry == "docker.io"
    assert py.repository == "library/python"
    assert py.tag == "3.12-slim"
    assert py.canonical_repo == "docker.io/library/python"

    ghcr = parse_image_ref("ghcr.io/harness-hub/scale800:my-tag")
    assert ghcr.registry == "ghcr.io"
    assert ghcr.repository == "harness-hub/scale800"
    assert ghcr.tag == "my-tag"

    local = parse_image_ref("localhost:5000/org/app@sha256:" + "a" * 64)
    assert local.registry == "localhost:5000"
    assert local.digest == "sha256:" + "a" * 64

    long_a = sanitize_tag("a" * 150 + "1")
    long_b = sanitize_tag("a" * 150 + "2")
    assert len(long_a) <= 128 and len(long_b) <= 128 and long_a != long_b


def test_classify_dockerfile_copy_only_vs_run():
    copy_only = classify_dockerfile(
        """
        ARG BASE=ghcr.io/harness-hub/go-base:v1
        FROM --platform=linux/amd64 ${BASE}
        WORKDIR /testbed
        ENV CGO_ENABLED=0 PYTHONDONTWRITEBYTECODE=1
        COPY source/ /testbed/
        LABEL openenv.test="yes"
        """
    )
    assert copy_only.is_copy_only is True
    assert copy_only.base_image == "ghcr.io/harness-hub/go-base:v1"
    assert copy_only.workdir == "/testbed"
    assert copy_only.env == {"CGO_ENABLED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    assert copy_only.labels == {"openenv.test": "yes"}
    assert len(copy_only.copy_ops) == 1
    assert copy_only.copy_ops[0].sources == ("source/",)

    env_paths = classify_dockerfile(
        """
        FROM python:3.12-slim
        ENV APP=/app SOURCE=source
        WORKDIR $APP
        COPY $SOURCE/ ${APP}/
        """
    )
    assert env_paths.is_copy_only is True
    assert env_paths.workdir == "/app"
    assert env_paths.copy_ops[0].sources == ("source/",)
    assert env_paths.copy_ops[0].destination == "/app/"

    with_run = classify_dockerfile(
        """
        FROM python:3.12-slim
        WORKDIR /app
        COPY source/ /app/
        RUN pip install pytest
        """
    )
    assert with_run.is_copy_only is False
    assert "RUN" in with_run.reason

    multi_stage = classify_dockerfile(
        """
        FROM golang:1.22 AS build
        FROM debian:bookworm-slim
        COPY --from=build /bin/app /bin/app
        """
    )
    assert multi_stage.is_copy_only is False

    non_numeric_chown = classify_dockerfile(
        "FROM python:3.12-slim\nCOPY --chown=learner:learner source/ /app/\n"
    )
    assert non_numeric_chown.is_copy_only is False

    recursive_glob = classify_dockerfile("FROM python:3.12-slim\nCOPY **/*.py /app/\n")
    assert recursive_glob.is_copy_only is False
    assert "recursive '**' COPY glob" in recursive_glob.reason


def test_audit_environment_blocks_leaks_symlinks_and_secrets(tmp_path: Path):
    clean = _write_task(
        tmp_path,
        "clean",
        dockerfile="FROM python:3.12-slim\nCOPY source/ /app/\n",
        env_files={"source/app.py": "def f(): return 1\n"},
        tests_files={
            "grade.py": "assert f() == 2  # hidden grader content > 32 bytes\n"
        },
        solution_files={"reference/app.py": "def f(): return 2  # reference fix\n"},
    )
    hashes = audit_environment(clean)
    assert set(hashes) == {"Dockerfile", "source/app.py"}

    # Symlink rejected
    sym = _write_task(tmp_path, "sym", dockerfile="FROM python:3.12-slim\n")
    (sym / "environment" / "escape").symlink_to(tmp_path)
    with pytest.raises(HarborImageError, match="symlink"):
        audit_environment(sym)

    # Credential rejected
    cred = _write_task(
        tmp_path,
        "cred",
        dockerfile="FROM python:3.12-slim\n",
        env_files={"source/cfg.py": "TOKEN = 'hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456'\n"},
    )
    with pytest.raises(HarborImageError, match="huggingface token"):
        audit_environment(cred)

    # Hidden grader leak rejected
    leak = _write_task(
        tmp_path,
        "leak",
        dockerfile="FROM python:3.12-slim\nCOPY source/ /app/\n",
        env_files={
            "source/leaked.py": "assert f() == 2  # hidden grader content > 32 bytes\n"
        },
        tests_files={
            "grade.py": "assert f() == 2  # hidden grader content > 32 bytes\n"
        },
    )
    with pytest.raises(HarborImageError, match="matches hidden tests/grade.py"):
        audit_environment(leak)

    # Parent traversal in COPY rejected
    trav = _write_task(
        tmp_path,
        "trav",
        dockerfile="FROM python:3.12-slim\nCOPY ../tests /tests\n",
    )
    with pytest.raises(HarborImageError, match="parent traversal"):
        audit_environment(trav)


def test_build_copy_layer_tar_matches_docker_copy_semantics(tmp_path: Path):
    env_dir = tmp_path / "environment"
    (env_dir / "source" / "sub").mkdir(parents=True)
    (env_dir / "source" / "a.go").write_text("package a\n", encoding="utf-8")
    script = env_dir / "source" / "sub" / "run.sh"
    script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    script.chmod(0o755)

    parsed = classify_dockerfile(
        "FROM ghcr.io/org/base:v1\nWORKDIR /testbed\nCOPY source/ /testbed/\n"
    )
    gz1, diff1 = build_copy_layer_tar(env_dir, parsed.copy_ops)
    gz2, diff2 = build_copy_layer_tar(env_dir, parsed.copy_ops)
    assert gz1 == gz2 and diff1 == diff2
    assert gz1 is not None

    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(gz1)), mode="r:") as tar:
        names = {m.name: m for m in tar.getmembers()}
    assert "testbed/a.go" in names
    assert "testbed/sub/run.sh" in names
    assert "testbed/source/a.go" not in names
    assert names["testbed/sub/run.sh"].mode == 0o755


def test_build_copy_layer_tar_copies_file_into_explicit_workdir(tmp_path: Path):
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "app.py").write_text("print('ok')\n", encoding="utf-8")
    parsed = classify_dockerfile(
        "FROM python:3.12-slim\nWORKDIR /app\nCOPY app.py /app\n"
    )

    gz, _ = build_copy_layer_tar(env_dir, parsed.copy_ops)
    assert gz is not None
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(gz)), mode="r:") as tar:
        names = {member.name: member for member in tar.getmembers()}

    assert names["app"].isdir()
    assert names["app/app.py"].isfile()


def test_oci_registry_resolve_multiarch_and_append_layer(tmp_path: Path):
    fake = FakeOCIRegistry()
    base_digest = fake.seed_image(
        "harness-hub/base", "v1", multi_arch=True, workdir="/orig"
    )
    transport = httpx.MockTransport(fake.handler)

    with (
        OCIRegistryClient(
            http=httpx.Client(transport=transport), anonymous=True
        ) as pub,
        OCIRegistryClient(
            http=httpx.Client(transport=transport),
            username="testuser",
            password="testpass",
        ) as reg,
    ):
        resolved_base, _, _ = pub.resolve_linux_amd64("ghcr.io/harness-hub/base:v1")
        assert resolved_base.registry_digest == base_digest
        assert resolved_base.public_pull_verified is True

        env_dir = tmp_path / "environment"
        (env_dir / "source").mkdir(parents=True)
        (env_dir / "source" / "main.go").write_text("package main\n", encoding="utf-8")
        parsed = classify_dockerfile(
            "FROM ghcr.io/harness-hub/base:v1\nWORKDIR /testbed\nENV GOFLAGS=-mod=readonly\nCOPY source/ /testbed/\n"
        )
        gz, diff_id = build_copy_layer_tar(env_dir, parsed.copy_ops)

        pushed = reg.append_layer(
            base_image=parsed.base_image,
            target_repo="ghcr.io/harness-hub/scale800",
            target_tag="task-1",
            layer_tar_gz=gz,
            diff_id=diff_id,
            workdir=parsed.workdir,
            env=parsed.env,
            base_client=pub,
        )
        assert pushed.image.startswith("ghcr.io/harness-hub/scale800@sha256:")

        # Confirm anonymous public pull resolves the pushed amd64 image & updated config
        verified, manifest, config = pub.resolve_linux_amd64(pushed.image)
        assert verified.registry_digest == pushed.registry_digest
        assert verified.public_pull_verified is True
        assert len(manifest["layers"]) == 2
        assert config["config"]["WorkingDir"] == "/testbed"
        assert "GOFLAGS=-mod=readonly" in config["config"]["Env"]
        assert config["rootfs"]["diff_ids"][-1] == diff_id

        # Second identical append deduplicates blobs (0 additional uploads)
        uploads_before = fake.blob_uploads_count
        reg.append_layer(
            base_image=parsed.base_image,
            target_repo="ghcr.io/harness-hub/scale800",
            target_tag="task-2",
            layer_tar_gz=gz,
            diff_id=diff_id,
            workdir=parsed.workdir,
            env=parsed.env,
            base_client=pub,
        )
        assert fake.blob_uploads_count == uploads_before


def test_oci_registry_rejects_arm64_only_image():
    fake = FakeOCIRegistry()
    fake.seed_image("org/arm", "v1", os_name="linux", arch="arm64")
    with OCIRegistryClient(
        http=httpx.Client(transport=httpx.MockTransport(fake.handler)),
        anonymous=True,
    ) as client:
        with pytest.raises(HarborImageError, match="expected linux/amd64"):
            client.resolve_linux_amd64("ghcr.io/org/arm:v1")


def test_kaniko_hf_jobs_builder_uploads_runs_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text(
        "FROM python:3.12-slim\nRUN pip install packaging\n", encoding="utf-8"
    )
    expected_digest = "sha256:" + "9" * 64

    calls: dict[str, Any] = {"added": [], "deleted": [], "run_job": None}

    class FakeHfApi:
        def whoami(self) -> dict[str, str]:
            return {"name": "harness-hub"}

        def create_bucket(self, bucket_id: str, **kwargs: Any) -> None:
            calls["bucket"] = (bucket_id, kwargs)

        def batch_bucket_files(
            self, bucket_id: str, *, add: Any = None, delete: Any = None
        ) -> None:
            if add:
                calls["added"].extend(add)
            if delete:
                calls["deleted"].extend(delete)

        def run_job(self, **kwargs: Any) -> SimpleNamespace:
            calls["run_job"] = kwargs
            return SimpleNamespace(id="job-kaniko-123")

        def inspect_job(self, *, job_id: str, namespace: str) -> SimpleNamespace:
            return SimpleNamespace(
                id=job_id,
                namespace=namespace,
                status=SimpleNamespace(stage="COMPLETED"),
            )

        def fetch_job_logs(
            self, *, job_id: str, namespace: str, follow: bool = False
        ) -> list[str]:
            return [
                "INFO[0001] Building stage",
                f"OPENENV_KANIKO_DIGEST={expected_digest}",
            ]

    builder = KanikoHFJobsBuilder(
        namespace="harness-hub",
        flavor="cpu-upgrade",
        cache_repo="ghcr.io/harness-hub/cache",
        poll_interval_s=0.0,
        api=FakeHfApi(),
    )
    digest, job_id = builder.build(
        env_dir=env_dir,
        env_hash="abcdef0123456789" * 4,
        target_repo="ghcr.io/harness-hub/tasks",
        target_tag="task-1",
        registry_username="bot",
        registry_password="secret-token-value",
    )

    assert digest == expected_digest
    assert job_id == "job-kaniko-123"
    assert calls["bucket"] == (
        "harness-hub/openenv-kaniko-builds",
        {"private": True, "exist_ok": True},
    )
    assert len(calls["added"]) == 1
    assert calls["deleted"] == [calls["added"][0][1]]

    spec = calls["run_job"]
    assert spec["flavor"] == "cpu-upgrade"
    assert "secret-token-value" not in " ".join(spec["command"])
    assert "KANIKO_DOCKER_CONFIG_B64" in spec["secrets"]
    decoded_cfg = json.loads(
        base64.b64decode(spec["secrets"]["KANIKO_DOCKER_CONFIG_B64"]).decode()
    )
    assert "ghcr.io" in decoded_cfg["auths"]
    assert "--cache=true" in spec["command"][-1]
    assert "--cache-repo=ghcr.io/harness-hub/cache" in spec["command"][-1]
    assert (
        parse_kaniko_digest(f"x\nOPENENV_KANIKO_DIGEST={expected_digest}\n")
        == expected_digest
    )

    # On cr.hf.co the push credential defaults to the builder's Hugging Face token.
    for name in ("OPENENV_REGISTRY_PASSWORD", "REGISTRY_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_ambient_token")
    KanikoHFJobsBuilder(
        namespace="harness-hub",
        poll_interval_s=0.0,
        hf_token="hf_builder_token",
        api=FakeHfApi(),
    ).build(
        env_dir=env_dir,
        env_hash="abcdef0123456789" * 4,
        target_repo="cr.hf.co/harness-hub/tasks",
        target_tag="task-1",
    )
    hf_cfg = json.loads(
        base64.b64decode(calls["run_job"]["secrets"]["KANIKO_DOCKER_CONFIG_B64"])
    )
    assert hf_cfg == {
        "auths": {
            "cr.hf.co": {"auth": base64.b64encode(b"hf:hf_builder_token").decode()}
        }
    }


def test_update_task_toml_preserves_verifier_environment(tmp_path: Path):
    toml_path = tmp_path / "task.toml"
    toml_path.write_text(
        'version = "1.0"\n[environment]\ncpus = 1\n[verifier.environment]\ncpus = 2\n',
        encoding="utf-8",
    )
    pinned = "ghcr.io/harness-hub/tasks@sha256:" + "c" * 64
    update_task_toml(toml_path, docker_image=pinned, workdir="/workspace")
    parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    assert parsed["environment"]["docker_image"] == pinned
    assert parsed["environment"]["workdir"] == "/workspace"
    assert "docker_image" not in parsed["verifier"]["environment"]

    # Replacing an existing tag updates in-place cleanly
    pinned2 = "ghcr.io/harness-hub/tasks@sha256:" + "d" * 64
    update_task_toml(toml_path, docker_image=pinned2)
    parsed2 = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    assert parsed2["environment"]["docker_image"] == pinned2


def test_build_harbor_images_deduplicates_routes_and_resumes(tmp_path: Path):
    fake = FakeOCIRegistry()
    fake.seed_image("harness-hub/go-base", "v1")
    shared_digest = fake.seed_image("harness-hub/office", "v1")
    run_digest = fake.seed_image("harness-hub/corpus", "run-built")
    transport = httpx.MockTransport(fake.handler)

    src = tmp_path / "src" / "tasks"
    # Two identical COPY-only tasks -> should deduplicate into ONE oci_append
    for name in ("go-a", "go-b"):
        _write_task(
            src,
            name,
            dockerfile="FROM ghcr.io/harness-hub/go-base:v1\nWORKDIR /testbed\nCOPY source/ /testbed/\n",
            env_files={"source/main.go": "package main\n"},
        )
    # One RUN task -> routes to run_builder
    _write_task(
        src,
        "py-run",
        dockerfile="FROM ghcr.io/harness-hub/go-base:v1\nRUN echo hi\n",
    )
    # One shared-image task (no Dockerfile) -> verifies & pins digest
    _write_task(
        src,
        "office-1",
        docker_image="ghcr.io/harness-hub/office:v1",
        env_files={"inputs/data.csv": "a,b\n1,2\n"},
    )

    run_calls: list[str] = []

    class StubRunBuilder:
        def build(self, **kwargs: Any) -> tuple[str, str]:
            run_calls.append(kwargs["target_tag"])
            return run_digest, "job-run-1"

    out_dir = tmp_path / "out"
    receipts_file = tmp_path / "receipts.json"
    per_task_dir = tmp_path / "per-task-receipts"

    with (
        OCIRegistryClient(
            http=httpx.Client(transport=transport),
            username="testuser",
            password="testpass",
        ) as reg,
        OCIRegistryClient(
            http=httpx.Client(transport=transport), anonymous=True
        ) as pub,
    ):
        summary = build_harbor_images(
            tmp_path / "src",
            registry="ghcr.io/harness-hub/corpus",
            builder="kaniko",
            output_dir=out_dir,
            receipts_path=receipts_file,
            per_task_receipts_dir=per_task_dir,
            run_builder=StubRunBuilder(),
            registry_client=reg,
            public_client=pub,
            private=True,
        )

        assert summary["total_tasks"] == 4
        assert summary["unique_environments"] == 3  # go-a & go-b deduped!
        assert summary["resolved"] == 4
        assert summary["failed"] == 0
        assert run_calls == ["py-run"]
        assert summary["tasks"]["go-a"]["image"] == summary["tasks"]["go-b"]["image"]
        assert (
            summary["tasks"]["office-1"]["image"]
            == f"ghcr.io/harness-hub/office@{shared_digest}"
        )
        assert sorted(p.name for p in per_task_dir.glob("*.json")) == [
            "go-a.json",
            "go-b.json",
            "office-1.json",
            "py-run.json",
        ]
        # Digest-named retention tags are for cr.hf.co only.
        assert not any(
            ref.startswith("sha256-") for ref in fake.manifests["harness-hub/corpus"]
        )

        # Every emitted task.toml has a pullable pinned linux/amd64 image
        verified = verify_harbor_images(
            out_dir, anonymous=True, require_digest_pin=True, registry_client=pub
        )
        assert (
            verified["total"] == 4 and verified["ok"] == 4 and verified["failed"] == 0
        )

        # Resuming from per_task_receipts_dir alone skips all builds (even for a subset)
        run_calls.clear()
        resumed = build_harbor_images(
            tmp_path / "src",
            registry="ghcr.io/harness-hub/corpus",
            builder="kaniko",
            per_task_receipts_dir=per_task_dir,
            task_ids=["py-run", "go-a"],
            run_builder=StubRunBuilder(),
            registry_client=reg,
            public_client=pub,
        )
        assert resumed["total_tasks"] == 2
        assert resumed["resolved"] == 2
        assert run_calls == []

        # A receipt from any member resumes the full deduplicated group.
        sibling_receipts = tmp_path / "sibling-receipts"
        build_harbor_images(
            tmp_path / "src",
            registry="ghcr.io/harness-hub/corpus",
            task_ids=["go-b"],
            per_task_receipts_dir=sibling_receipts,
            registry_client=reg,
            public_client=pub,
        )
        messages: list[str] = []
        build_harbor_images(
            tmp_path / "src",
            registry="ghcr.io/harness-hub/corpus",
            task_ids=["go-a", "go-b"],
            per_task_receipts_dir=sibling_receipts,
            registry_client=reg,
            public_client=pub,
            progress=messages.append,
        )
        assert any(message.startswith("reuse   go-a") for message in messages)


def test_private_no_push_does_not_require_disabling_public_verification(
    tmp_path: Path,
):
    _write_task(
        tmp_path / "tasks",
        "copy-only",
        dockerfile="FROM python:3.12\nCOPY app.py /app.py\n",
        env_files={"app.py": "print('ok')\n"},
    )

    summary = build_harbor_images(
        tmp_path,
        registry="cr.hf.co/org/tasks",
        private=True,
        no_push=True,
    )

    assert summary["built_no_push"] == 1
    assert summary["failed"] == 0


def test_environment_hash_ignores_files_the_dockerfile_never_copies(tmp_path: Path):
    run_df = "FROM python:3.12-slim\nWORKDIR /testbed\nRUN pip install pytest\n"
    a = _write_task(
        tmp_path, "a", dockerfile=run_df, env_files={"source/app.py": "x = 1\n"}
    )
    b = _write_task(
        tmp_path, "b", dockerfile=run_df, env_files={"source/app.py": "x = 2\n"}
    )
    # Uploaded by Harbor at runtime, not baked into the image: one build serves both tasks
    assert compute_environment_hash(
        a, assume_static_context=True
    ) == compute_environment_hash(b, assume_static_context=True)

    copy_df = "FROM python:3.12-slim\nCOPY source/ /app/\n"
    c = _write_task(
        tmp_path,
        "c",
        dockerfile=copy_df,
        env_files={"source/app.py": "x = 1\n", "notes.txt": "a"},
    )
    d = _write_task(
        tmp_path,
        "d",
        dockerfile=copy_df,
        env_files={"source/app.py": "x = 2\n", "notes.txt": "a"},
    )
    e = _write_task(
        tmp_path,
        "e",
        dockerfile=copy_df,
        env_files={"source/app.py": "x = 1\n", "notes.txt": "b"},
    )
    assert compute_environment_hash(
        c, assume_static_context=True
    ) != compute_environment_hash(d, assume_static_context=True)  # copied file differs
    assert compute_environment_hash(
        c, assume_static_context=True
    ) == compute_environment_hash(
        e, assume_static_context=True
    )  # only an uncopied file differs

    # A bind mount reads the context without COPY: every file counts
    mount_df = (
        "FROM python:3.12-slim\nRUN --mount=type=bind,target=/src pip install /src\n"
    )
    f = _write_task(tmp_path, "f", dockerfile=mount_df, env_files={"setup.py": "a"})
    g = _write_task(tmp_path, "g", dockerfile=mount_df, env_files={"setup.py": "b"})
    assert compute_environment_hash(
        f, assume_static_context=True
    ) != compute_environment_hash(g, assume_static_context=True)


@pytest.mark.parametrize("ignore_file", [".dockerignore", "Dockerfile.dockerignore"])
def test_environment_hash_tabs_and_ignore_rules(tmp_path: Path, ignore_file: str):
    tab_df = "FROM python:3.12-slim\nCOPY\tsource/ /app/\n"
    a = _write_task(
        tmp_path, "a", dockerfile=tab_df, env_files={"source/app.py": "x = 1\n"}
    )
    b = _write_task(
        tmp_path, "b", dockerfile=tab_df, env_files={"source/app.py": "x = 2\n"}
    )
    assert compute_environment_hash(
        a, assume_static_context=True
    ) != compute_environment_hash(b, assume_static_context=True)

    copy_df = "FROM python:3.12-slim\nCOPY source/ /app/\n"
    c = _write_task(
        tmp_path,
        "c",
        dockerfile=copy_df,
        env_files={"source/app.py": "x\n", ignore_file: "*.pyc\n"},
    )
    d = _write_task(
        tmp_path,
        "d",
        dockerfile=copy_df,
        env_files={"source/app.py": "x\n", ignore_file: "*.md\n"},
    )
    assert compute_environment_hash(
        c, assume_static_context=True
    ) != compute_environment_hash(d, assume_static_context=True)


@pytest.mark.parametrize(
    "instructions",
    [
        'ENV TEMPLATE="<<VERSION>>"\nCOPY source/ /app/\n',
        "RUN <<END-SCRIPT\necho hi\nEND-SCRIPT\nCOPY source/ /app/\n",
        "COPY sou" + "\\\n" + "rce/ /app/\n",
        "COPY [^a]* /app/\n",
        "COPY missing /app/\n",
    ],
)
def test_environment_hash_falls_back_for_ambiguous_sources(
    tmp_path: Path, instructions: str
):
    dockerfile = "FROM python:3.12-slim\n" + instructions
    a = _write_task(tmp_path, "a", dockerfile=dockerfile, env_files={"source/a": "1"})
    b = _write_task(tmp_path, "b", dockerfile=dockerfile, env_files={"source/a": "2"})
    assert compute_environment_hash(
        a, assume_static_context=True
    ) == compute_environment_hash(a)
    assert compute_environment_hash(a) != compute_environment_hash(b)


def test_cli_build_images_static_context_is_opt_in(tmp_path: Path):
    dockerfile = "FROM example.com/base:latest\nRUN echo ready\n"
    for name in ("a", "b"):
        _write_task(tmp_path, name, dockerfile=dockerfile, env_files={"app.py": name})
    args = ["build-images", str(tmp_path), "--plan", "--json"]
    for options, expected in [([], 2), (["--assume-static-context"], 1)]:
        result = CliRunner().invoke(app, args + options)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["unique_environments"] == expected


def test_cli_build_images_plan_preserves_distinct_pins(tmp_path: Path):
    for name in ("a", "b"):
        _write_task(
            tmp_path,
            name,
            dockerfile="FROM python:3.12-slim\n",
            docker_image=f"ghcr.io/example/base@sha256:{name * 64}",
        )
    result = CliRunner().invoke(
        app, ["build-images", str(tmp_path), "--plan", "--json"]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["actions"]["keep_pinned"] == 2
    assert data["unique_environments"] == 2


def test_cli_build_images_plan_json(tmp_path: Path):
    src = tmp_path / "suite" / "tasks"
    _write_task(
        src,
        "t-copy",
        dockerfile="FROM python:3.12-slim\nWORKDIR /app\nCOPY source/ /app/\n",
        env_files={"source/app.py": "x = 1\n"},
    )
    _write_task(
        src,
        "t-run",
        dockerfile="FROM python:3.12-slim\nRUN pip install pytest\n",
    )
    result = CliRunner().invoke(
        app, ["build-images", str(tmp_path / "suite"), "--plan", "--json"]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["total_tasks"] == 2
    assert data["actions"]["oci_append"] == 1
    assert data["actions"]["build"] == 1


def test_cli_verify_only_forwards_task_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: dict[str, Any] = {}

    def fake_verify(root: Path, **kwargs: Any) -> dict[str, Any]:
        captured["root"] = root
        captured.update(kwargs)
        return {"total": 0, "ok": 0, "failed": 0, "tasks": {}}

    monkeypatch.setattr("openenv.harbor.images.verify_harbor_images", fake_verify)

    result = CliRunner().invoke(
        app,
        [
            "build-images",
            str(tmp_path),
            "--verify-only",
            "--task",
            "selected",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["task_ids"] == ["selected"]


def test_docker_buildx_builder_invokes_amd64_and_reads_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text(
        "FROM python:3.12-slim\nRUN echo ok\n", encoding="utf-8"
    )
    expected = "sha256:" + "7" * 64
    seen_cmd: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        seen_cmd.extend(cmd)
        meta_idx = cmd.index("--metadata-file") + 1
        Path(cmd[meta_idx]).write_text(
            json.dumps({"containerimage.digest": expected}), encoding="utf-8"
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("openenv.harbor.images.subprocess.run", fake_run)
    builder = DockerBuildxBuilder(cache_repo="ghcr.io/org/cache")
    digest, job_id = builder.build(
        env_dir=env_dir,
        env_hash="0" * 64,
        target_repo="ghcr.io/org/repo",
        target_tag="t1",
        extra_dockerfile="RUN echo extra",
    )
    assert digest == expected
    assert job_id is None
    assert "--platform" in seen_cmd and "linux/amd64" in seen_cmd
    assert "--push" in seen_cmd
    assert "type=registry,ref=ghcr.io/org/cache" in seen_cmd


def test_copy_dot_destination_and_single_segment_globs(tmp_path: Path):
    env_dir = tmp_path / "environment"
    (env_dir / "nested").mkdir(parents=True)
    (env_dir / "app.py").write_text("root = 1\n", encoding="utf-8")
    (env_dir / "nested" / "app.py").write_text("nested = 2\n", encoding="utf-8")

    # `COPY app.py .` with `WORKDIR /app` must land at `app/app.py`, not overwrite `app` as a file.
    parsed_dot = classify_dockerfile(
        "FROM python:3.12-slim\nWORKDIR /app\nCOPY app.py .\n"
    )
    gz_dot, _ = build_copy_layer_tar(env_dir, parsed_dot.copy_ops)
    assert gz_dot is not None
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(gz_dot)), mode="r:") as tar:
        names = {m.name: m for m in tar.getmembers()}
    assert "app/app.py" in names
    assert names["app/app.py"].isfile()
    assert names["app"].isdir()

    # `COPY *.py /app/` must only match top-level `app.py`, not `nested/app.py`.
    parsed_glob = classify_dockerfile(
        "FROM python:3.12-slim\nWORKDIR /app\nCOPY *.py /app/\n"
    )
    gz_glob, _ = build_copy_layer_tar(env_dir, parsed_glob.copy_ops)
    assert gz_glob is not None
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(gz_glob)), mode="r:") as tar:
        extracted = tar.extractfile("app/app.py")
        assert extracted is not None
        assert extracted.read() == b"root = 1\n"


def test_output_dir_overlap_rejected_and_verify_only_honors_task_filter(
    tmp_path: Path,
):
    fake = FakeOCIRegistry()
    good_digest = fake.seed_image("harness-hub/good", "v1")
    transport = httpx.MockTransport(fake.handler)

    suite = tmp_path / "suite"
    single = _write_task(
        suite / "tasks",
        "good-task",
        docker_image=f"ghcr.io/harness-hub/good@{good_digest}",
    )
    _write_task(suite / "tasks", "missing-image-task")

    with OCIRegistryClient(
        http=httpx.Client(transport=transport), anonymous=True
    ) as pub:
        # Overlapping output_dir must fail before deleting source task.
        with pytest.raises(HarborImageError, match="output_dir must not overlap"):
            build_harbor_images(
                single,
                output_dir=single,
                public_client=pub,
                registry_client=pub,
            )
        assert (single / "task.toml").is_file()

        # Filtering verify_harbor_images to only good-task ignores missing-image-task.
        res = verify_harbor_images(
            suite,
            anonymous=True,
            require_digest_pin=True,
            task_ids=["good-task"],
            registry_client=pub,
        )
        assert res["total"] == 1 and res["ok"] == 1 and res["failed"] == 0


def test_explicit_credentials_are_only_sent_to_the_push_registry(monkeypatch):
    for var in ("GHCR_TOKEN", "CR_PAT", "GITHUB_TOKEN", "DOCKER_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DOCKER_CONFIG", "/nonexistent")
    monkeypatch.setenv("REGISTRY_USERNAME", "env-user")
    monkeypatch.setenv("REGISTRY_PASSWORD", "env-pass")

    client = OCIRegistryClient(
        username="user", password="secret", credential_registry="ghcr.io"
    )
    try:
        assert client._credentials_for("ghcr.io") == ("user", "secret")
        assert client._credentials_for("untrusted.example") is None
    finally:
        client.close()
    assert resolve_registry_credentials("other.example", registry_scoped=False) is None


def test_blob_upload_does_not_send_registry_auth_to_cross_host_location():
    seen_upload_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "registry.example":
            if request.method == "HEAD":
                return httpx.Response(404)
            assert request.headers.get("Authorization") == "Bearer push-secret"
            return httpx.Response(
                202,
                headers={"Location": "https://storage.example/upload?signature=valid"},
            )
        seen_upload_auth.append(request.headers.get("Authorization"))
        return httpx.Response(201)

    client = OCIRegistryClient(
        http=httpx.Client(transport=httpx.MockTransport(handler))
    )
    client._tokens[("registry.example", "push:org/repo")] = "Bearer push-secret"
    try:
        data = b"layer"
        client._upload_blob(
            parse_image_ref("registry.example/org/repo:v1"), _sha(data), data
        )
    finally:
        client.close()

    assert seen_upload_auth == [None]


def test_unresolved_variables_and_dockerignore_disable_oci_append(tmp_path: Path):
    resolved = classify_dockerfile(
        "FROM base\nENV APP=/app\nWORKDIR $APP\nCOPY a.txt $APP/\n"
    )
    assert resolved.is_copy_only
    assert resolved.workdir == "/app"
    assert resolved.copy_ops[0].destination == "/app/"
    assert not classify_dockerfile("FROM base\nWORKDIR $MISSING\n").is_copy_only
    assert not classify_dockerfile("FROM base\nCOPY a.txt $MISSING/\n").is_copy_only

    dockerfile = "FROM ghcr.io/harness-hub/base:v1\nCOPY a.txt /a.txt\n"
    _write_task(tmp_path, "plain", dockerfile=dockerfile, env_files={"a.txt": "a"})
    _write_task(
        tmp_path,
        "ignored",
        dockerfile=dockerfile,
        env_files={"a.txt": "a", ".dockerignore": "b.txt\n"},
    )
    actions = {p.task_id: p.action for p in plan_harbor_images(tmp_path, registry=None)}
    assert actions == {"plain": "oci_append", "ignored": "build"}


def test_parse_image_ref_normalizes_explicit_docker_io_official_repos():
    for raw in (
        "docker.io/python:3.12-slim",
        "index.docker.io/python:3.12-slim",
        "registry-1.docker.io/library/python:3.12-slim",
    ):
        ref = parse_image_ref(raw)
        assert ref.display_registry == "docker.io"
        assert ref.registry == "registry-1.docker.io"
        assert ref.repository == "library/python"
        assert ref.canonical_repo == "docker.io/library/python"


def test_audit_and_classify_handle_tab_separated_flags_and_symlink_env_dir(
    tmp_path: Path,
):
    tab_leak = _write_task(
        tmp_path,
        "tab-leak",
        dockerfile="FROM python:3.12-slim\nCOPY --chown=0:0\t../tests\t/tests\n",
    )
    with pytest.raises(HarborImageError, match="parent traversal"):
        audit_environment(tab_leak)

    real_outside = tmp_path / "outside"
    real_outside.mkdir()
    (real_outside / "data.txt").write_text("hi\n", encoding="utf-8")
    sym_env = tmp_path / "sym-env-task"
    sym_env.mkdir()
    (sym_env / "task.toml").write_text(
        'version = "1.0"\n[environment]\ndocker_image = "python:3.12-slim"\n',
        encoding="utf-8",
    )
    (sym_env / "environment").symlink_to(real_outside)
    with pytest.raises(HarborImageError, match="symlink"):
        audit_environment(sym_env)

    parsed = classify_dockerfile(
        "FROM python:3.12-slim\nENV\tFOO\tbar\nCOPY --chown=1000:1000\tsource/ /app/\n"
    )
    assert parsed.is_copy_only is True
    assert parsed.env == {"FOO": "bar"}
    assert parsed.copy_ops[0].uid == 1000
    assert parsed.copy_ops[0].sources == ("source/",)


def test_classify_dockerfile_env_unresolved_vars_arg_scoping_and_heredocs():
    # Base-image $PATH in ENV must not be baked literally by oci_append.
    path_env = classify_dockerfile(
        'FROM python:3.12-slim\nENV PATH="/app/bin:$PATH"\nCOPY bin/ /app/bin/\n'
    )
    assert path_env.is_copy_only is False
    assert "ENV" in path_env.reason

    assert (
        classify_dockerfile("FROM python:${UNSET}\nCOPY a.txt /a.txt\n").is_copy_only
        is False
    )
    assert (
        classify_dockerfile(
            "FROM python:3.12-slim\nLABEL rev=$GIT_SHA\nCOPY a.txt /a.txt\n"
        ).is_copy_only
        is False
    )
    assert (
        classify_dockerfile(
            'FROM python:3.12-slim\nENV LITERAL="\\$HOME"\nCOPY a.txt /a.txt\n'
        ).is_copy_only
        is False
    )

    # Pre-FROM ARG is out of scope after FROM unless redeclared in the stage.
    unscoped_arg = classify_dockerfile(
        "ARG APP=/opt/app\nFROM python:3.12-slim\nCOPY a.txt $APP/a.txt\n"
    )
    assert unscoped_arg.is_copy_only is False

    redeclared_arg = classify_dockerfile(
        "ARG APP=/opt/app\nFROM python:3.12-slim\nARG APP\nCOPY a.txt $APP/a.txt\n"
    )
    assert redeclared_arg.is_copy_only is True
    assert redeclared_arg.copy_ops[0].destination == "/opt/app/a.txt"

    # Heredoc bodies containing arbitrary Python/shell lines must not crash classification.
    run_heredoc = classify_dockerfile(
        "FROM python:3.12-slim\n"
        "RUN <<'EOF'\n"
        "from pathlib import Path  # don't fail shlex\n"
        "copy(something)\n"
        "EOF\n"
    )
    assert run_heredoc.is_copy_only is False
    assert "RUN" in run_heredoc.reason

    copy_heredoc = classify_dockerfile(
        "FROM python:3.12-slim\nCOPY <<EOF /app/cfg.txt\nENV=1\nEOF\n"
    )
    assert copy_heredoc.is_copy_only is False

    escape_directive = classify_dockerfile(
        "# escape=`\nFROM python:3.12-slim\nCOPY a.txt /a.txt\n"
    )
    assert escape_directive.is_copy_only is False


def test_build_copy_layer_tar_preserves_fhs_dirs_and_root_parent_ownership(
    tmp_path: Path,
):
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "cfg.ini").write_text("[x]\n", encoding="utf-8")

    parsed = classify_dockerfile(
        "FROM python:3.12-slim\n"
        "COPY --chown=1000:1000 cfg.ini /tmp/work/cfg.ini\n"
        "COPY --chown=1000:1000 cfg.ini /etc/myapp/cfg.ini\n"
    )
    gz, _ = build_copy_layer_tar(env_dir, parsed.copy_ops)
    assert gz is not None
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(gz)), mode="r:") as tar:
        names = {m.name: m for m in tar.getmembers()}

    # Must not emit 0755 dir headers that clobber /tmp (01777) or chown /etc.
    assert "tmp" not in names
    assert "etc" not in names
    assert names["tmp/work"].uid == 0 and names["tmp/work"].gid == 0
    assert names["etc/myapp"].uid == 0 and names["etc/myapp"].gid == 0
    assert names["tmp/work/cfg.ini"].uid == 1000
    assert names["etc/myapp/cfg.ini"].uid == 1000


def test_oci_client_handles_null_json_fields_and_multi_scope_tokens():
    seen_scopes: list[list[str]] = []
    cfg_doc = {
        "os": "linux",
        "architecture": "amd64",
        "config": None,
        "rootfs": {"type": "layers", "diff_ids": None},
        "history": None,
    }
    cfg_bytes = json.dumps(cfg_doc, sort_keys=True).encode()
    cfg_digest = _sha(cfg_bytes)
    manifest_doc = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {
            "mediaType": "application/vnd.oci.image.config.v1+json",
            "size": len(cfg_bytes),
            "digest": cfg_digest,
        },
        "layers": None,
    }
    manifest_bytes = json.dumps(manifest_doc, sort_keys=True).encode()
    manifest_digest = _sha(manifest_bytes)
    index_doc = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "mediaType": manifest_doc["mediaType"],
                "size": 10,
                "digest": "sha256:" + "0" * 64,
                "platform": None,
                "annotations": None,
            },
            {
                "mediaType": manifest_doc["mediaType"],
                "size": len(manifest_bytes),
                "digest": manifest_digest,
                "platform": {"os": "linux", "architecture": "amd64"},
                "annotations": None,
            },
        ],
    }
    index_bytes = json.dumps(index_doc, sort_keys=True).encode()

    blobs: dict[str, bytes] = {cfg_digest: cfg_bytes}
    manifests: dict[str, bytes] = {
        "v1": index_bytes,
        manifest_digest: manifest_bytes,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/token":
            seen_scopes.append(request.url.params.get_list("scope"))
            return httpx.Response(200, json={"token": "tok"})
        if not request.headers.get("Authorization") and request.method == "POST":
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": (
                        'Bearer realm="https://ghcr.io/token",service="ghcr.io",'
                        'scope="repository:org/target:pull,push repository:org/base:pull"'
                    )
                },
            )
        if "/manifests/" in path:
            ref = path.rsplit("/manifests/", 1)[1]
            if request.method == "PUT":
                manifests[ref] = request.content
                return httpx.Response(
                    201, headers={"Docker-Content-Digest": _sha(request.content)}
                )
            raw = manifests[ref]
            return httpx.Response(
                200,
                content=raw,
                headers={
                    "Content-Type": "application/vnd.oci.image.manifest.v1+json",
                    "Docker-Content-Digest": _sha(raw),
                },
            )
        if "/blobs/uploads/" in path:
            if request.method == "POST":
                return httpx.Response(
                    202, headers={"Location": "/v2/org/target/blobs/uploads/u1"}
                )
            blobs[request.url.params["digest"]] = request.content
            return httpx.Response(201)
        if "/blobs/" in path:
            d = path.rsplit("/blobs/", 1)[1]
            if d not in blobs:
                return httpx.Response(404)
            return httpx.Response(200, content=blobs[d])
        return httpx.Response(404)

    with OCIRegistryClient(
        http=httpx.Client(transport=httpx.MockTransport(handler))
    ) as client:
        pushed = client.append_layer(
            base_image="ghcr.io/org/base:v1",
            target_repo="ghcr.io/org/target",
            target_tag="out",
            layer_tar_gz=gzip.compress(b"tar", mtime=0),
            diff_id=_sha(b"tar"),
            workdir="/work",
            env={"A": "1"},
        )
        assert pushed.image.startswith("ghcr.io/org/target@sha256:")

    # Trigger multi-scope mount auth challenge
    seen_scopes.clear()
    with OCIRegistryClient(
        http=httpx.Client(transport=httpx.MockTransport(handler))
    ) as client2:
        client2._mount_blob(
            parse_image_ref("ghcr.io/org/target:v1"),
            parse_image_ref("ghcr.io/org/base:v1"),
            "sha256:" + "1" * 64,
        )
    assert seen_scopes == [
        ["repository:org/target:pull,push", "repository:org/base:pull"]
    ]


def test_update_task_toml_stops_before_array_of_tables(tmp_path: Path):
    toml_path = tmp_path / "task.toml"
    toml_path.write_text(
        'version = "1.0"\n'
        "[environment]\n"
        "cpus = 1\n"
        "[[mcp_servers]]\n"
        'name = "srv"\n'
        'workdir = "/mcp"\n',
        encoding="utf-8",
    )
    pinned = "ghcr.io/org/repo@sha256:" + "e" * 64
    update_task_toml(toml_path, docker_image=pinned, workdir="/app")
    parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    assert parsed["environment"]["docker_image"] == pinned
    assert parsed["environment"]["workdir"] == "/app"
    assert parsed["mcp_servers"][0]["workdir"] == "/mcp"


def test_resume_checks_action_and_verifies_public_pull_when_previously_unverified(
    tmp_path: Path,
):
    fake = FakeOCIRegistry()
    fake.seed_image("harness-hub/base", "v1")
    built_digest = fake.seed_image("harness-hub/corpus", "built-tag")
    transport = httpx.MockTransport(fake.handler)

    src = tmp_path / "tasks"
    _write_task(
        src,
        "t1",
        dockerfile="FROM ghcr.io/harness-hub/base:v1\nCOPY a.txt /a.txt\n",
        env_files={"a.txt": "hello\n"},
    )
    receipts_file = tmp_path / "receipts.json"

    with (
        OCIRegistryClient(
            http=httpx.Client(transport=transport),
            username="testuser",
            password="testpass",
        ) as reg,
        OCIRegistryClient(
            http=httpx.Client(transport=transport), anonymous=True
        ) as pub,
    ):
        first = build_harbor_images(
            tmp_path,
            registry="ghcr.io/harness-hub/corpus",
            verify_public=False,
            receipts_path=receipts_file,
            registry_client=reg,
            public_client=pub,
        )
        assert first["tasks"]["t1"]["public_pull_verified"] is False

        # Re-running with verify_public=True must verify anonymous pullability.
        second = build_harbor_images(
            tmp_path,
            registry="ghcr.io/harness-hub/corpus",
            verify_public=True,
            receipts_path=receipts_file,
            registry_client=reg,
            public_client=pub,
        )
        assert second["tasks"]["t1"]["public_pull_verified"] is True

        # Re-running with allow_oci_append=False changes action to "build" and must not reuse oci_append.
        build_calls: list[str] = []

        class StubBuilder:
            def build(self, **kwargs: Any) -> tuple[str, None]:
                build_calls.append(kwargs["target_tag"])
                return built_digest, None

        third = build_harbor_images(
            tmp_path,
            registry="ghcr.io/harness-hub/corpus",
            allow_oci_append=False,
            receipts_path=receipts_file,
            run_builder=StubBuilder(),
            registry_client=reg,
            public_client=pub,
        )
        assert build_calls == ["t1"]
        assert (
            third["tasks"]["t1"]["image"]
            == f"ghcr.io/harness-hub/corpus@{built_digest}"
        )


def test_kaniko_builder_cancels_job_on_interrupt(tmp_path: Path):
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text(
        "FROM python:3.12-slim\nRUN echo ok\n", encoding="utf-8"
    )
    canceled: list[tuple[str, str]] = []

    class InterruptingHfApi:
        def create_bucket(self, bucket_id: str, **kwargs: Any) -> None:
            pass

        def batch_bucket_files(
            self, bucket_id: str, *, add: Any = None, delete: Any = None
        ) -> None:
            pass

        def run_job(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(id="job-active-99")

        def inspect_job(self, *, job_id: str, namespace: str) -> SimpleNamespace:
            raise KeyboardInterrupt("user hit ctrl-c")

        def cancel_job(self, *, job_id: str, namespace: str) -> None:
            canceled.append((job_id, namespace))

    builder = KanikoHFJobsBuilder(
        namespace="org",
        no_push=True,
        poll_interval_s=0.0,
        api=InterruptingHfApi(),
    )
    with pytest.raises(KeyboardInterrupt):
        builder.build(
            env_dir=env_dir,
            env_hash="a" * 64,
            target_repo="ghcr.io/org/repo",
            target_tag="t1",
        )
    assert canceled == [("job-active-99", "org")]


def test_legacy_quoted_env_and_expose_ports_preserved_in_oci_append(tmp_path: Path):
    parsed = classify_dockerfile(
        "FROM ghcr.io/org/base:v1\n"
        'ENV GREETING "hello world"\n'
        'LABEL org.example.title "My Image"\n'
        "EXPOSE 8080 53/udp\n"
        "COPY app.py /app/\n"
    )
    assert parsed.is_copy_only is True
    assert parsed.env == {"GREETING": "hello world"}
    assert parsed.labels == {"org.example.title": "My Image"}
    assert parsed.exposed_ports == ("8080/tcp", "53/udp")

    fake = FakeOCIRegistry()
    fake.seed_image("org/base", "v1")
    transport = httpx.MockTransport(fake.handler)
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "app.py").write_text("x = 1\n", encoding="utf-8")
    gz, diff_id = build_copy_layer_tar(env_dir, parsed.copy_ops)

    with (
        OCIRegistryClient(
            http=httpx.Client(transport=transport), anonymous=True
        ) as pub,
        OCIRegistryClient(
            http=httpx.Client(transport=transport),
            username="testuser",
            password="testpass",
        ) as reg,
    ):
        pushed = reg.append_layer(
            base_image=parsed.base_image,
            target_repo="ghcr.io/org/out",
            target_tag="t1",
            layer_tar_gz=gz,
            diff_id=diff_id,
            env=parsed.env,
            labels=parsed.labels,
            exposed_ports=parsed.exposed_ports,
            base_client=pub,
        )
        _, _, cfg = pub.resolve_linux_amd64(pushed.image)
        assert "GREETING=hello world" in cfg["config"]["Env"]
        assert cfg["config"]["Labels"]["org.example.title"] == "My Image"
        assert cfg["config"]["ExposedPorts"] == {"8080/tcp": {}, "53/udp": {}}


def test_oci_append_copies_into_existing_base_and_prior_copy_directories(
    tmp_path: Path,
):
    fake = FakeOCIRegistry()
    fake.seed_image(
        "harness-hub/base", "v1", workdir="/basewd", dirs=("opt/existing_dir",)
    )
    transport = httpx.MockTransport(fake.handler)

    task_dir = _write_task(
        tmp_path / "tasks",
        "dir-dest",
        dockerfile=(
            "FROM ghcr.io/harness-hub/base:v1\n"
            "COPY sub/ /created_dir/\n"
            "COPY extra.py /created_dir\n"
            "COPY tool.py /opt/existing_dir\n"
            "COPY rel.py .\n"
        ),
        env_files={
            "sub/init.py": "a = 1\n",
            "extra.py": "b = 2\n",
            "tool.py": "c = 3\n",
            "rel.py": "d = 4\n",
        },
    )

    with (
        OCIRegistryClient(
            http=httpx.Client(transport=transport),
            username="testuser",
            password="testpass",
        ) as reg,
        OCIRegistryClient(
            http=httpx.Client(transport=transport), anonymous=True
        ) as pub,
    ):
        summary = build_harbor_images(
            tmp_path,
            registry="ghcr.io/harness-hub/out",
            in_place=True,
            registry_client=reg,
            public_client=pub,
        )
        assert summary["resolved"] == 1
        pinned = summary["tasks"]["dir-dest"]["image"]
        _, manifest, _ = pub.resolve_linux_amd64(pinned)
        appended_digest = manifest["layers"][-1]["digest"]
        appended_gz = fake.blobs["harness-hub/out"][appended_digest]

    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(appended_gz)), mode="r:") as t:
        members = {m.name: m for m in t.getmembers()}

    assert members["created_dir"].isdir()
    assert members["created_dir/init.py"].isfile()
    assert members["created_dir/extra.py"].isfile()
    assert members["opt/existing_dir/tool.py"].isfile()
    assert members["basewd/rel.py"].isfile()
    assert (task_dir / "task.toml").is_file()


def test_oci_append_copies_into_relative_fhs_dir_under_base_workdir(tmp_path: Path):
    fake = FakeOCIRegistry()
    fake.seed_image("harness-hub/base", "v1", workdir="/app", dirs=("app/tmp",))
    transport = httpx.MockTransport(fake.handler)

    _write_task(
        tmp_path / "tasks",
        "relative-dir-dest",
        dockerfile="FROM ghcr.io/harness-hub/base:v1\nCOPY payload.txt tmp\n",
        env_files={"payload.txt": "content\n"},
    )

    with (
        OCIRegistryClient(
            http=httpx.Client(transport=transport),
            username="testuser",
            password="testpass",
        ) as reg,
        OCIRegistryClient(
            http=httpx.Client(transport=transport), anonymous=True
        ) as pub,
    ):
        summary = build_harbor_images(
            tmp_path,
            registry="ghcr.io/harness-hub/out",
            in_place=True,
            registry_client=reg,
            public_client=pub,
        )
        pinned = summary["tasks"]["relative-dir-dest"]["image"]
        _, manifest, _ = pub.resolve_linux_amd64(pinned)
        appended_digest = manifest["layers"][-1]["digest"]
        appended_gz = fake.blobs["harness-hub/out"][appended_digest]

    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(appended_gz)), mode="r:") as t:
        members = {m.name: m for m in t.getmembers()}

    assert members["app/tmp/payload.txt"].isfile()


def test_output_dir_preserves_nested_dataset_hierarchy(tmp_path: Path):
    fake = FakeOCIRegistry()
    fake.seed_image("harness-hub/shared", "v1")
    transport = httpx.MockTransport(fake.handler)

    src = tmp_path / "dataset"
    _write_task(
        src / "tasks" / "physics" / "optics",
        "lens",
        docker_image="ghcr.io/harness-hub/shared:v1",
    )
    out = tmp_path / "dataset-pinned"

    with (
        OCIRegistryClient(
            http=httpx.Client(transport=transport),
            username="testuser",
            password="testpass",
        ) as reg,
        OCIRegistryClient(
            http=httpx.Client(transport=transport), anonymous=True
        ) as pub,
    ):
        summary = build_harbor_images(
            src,
            output_dir=out,
            registry_client=reg,
            public_client=pub,
        )
        assert summary["resolved"] == 1
        assert (out / "tasks" / "physics" / "optics" / "lens" / "task.toml").is_file()
        assert not (out / "tasks" / "physics__optics__lens").exists()
        verified = verify_harbor_images(
            out, anonymous=True, require_digest_pin=True, registry_client=pub
        )
        assert verified["tasks"]["physics__optics__lens"]["ok"] is True


def test_parse_hf_container_registry_ref_enforces_lowercase_two_segment_repo(
    tmp_path: Path,
):
    ref = parse_image_ref("cr.hf.co/openenv/harbor-tasks:v1")
    assert ref.registry == HF_REGISTRY
    assert ref.display_registry == HF_REGISTRY
    assert ref.repository == "openenv/harbor-tasks"
    assert ref.tag == "v1"
    assert ref.canonical_repo == "cr.hf.co/openenv/harbor-tasks"

    for bad in (
        "cr.hf.co/OpenEnv/harbor-tasks",
        "cr.hf.co/openenv/Harbor-Tasks:v1",
        "cr.hf.co/openenv",
        "cr.hf.co/openenv/sub/tasks",
        "cr.hf.co/../models",
        "cr.hf.co/openenv/..",
        "cr.hf.co/openenv/tasks?x=1",
        "cr.hf.co/-openenv/tasks",
    ):
        with pytest.raises(ValueError, match="cr.hf.co"):
            parse_image_ref(bad)

    # Invalid cr.hf.co --registry fails in --plan even when no task needs a Dockerfile build.
    _write_task(
        tmp_path,
        "t1",
        docker_image="python:3.12@sha256:" + "a" * 64,
    )
    result = CliRunner().invoke(
        app,
        [
            "build-images",
            str(tmp_path),
            "--plan",
            "--registry",
            "cr.hf.co/OpenEnv/Tasks",
        ],
    )
    assert result.exit_code != 0
    assert "cr.hf.co" in result.output


def test_resolve_hf_container_registry_credentials_and_realm_guard(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DOCKER_CONFIG", "/nonexistent")
    monkeypatch.delenv("OPENENV_REGISTRY_USERNAME", raising=False)
    monkeypatch.delenv("OPENENV_REGISTRY_PASSWORD", raising=False)
    monkeypatch.delenv("REGISTRY_USERNAME", raising=False)
    monkeypatch.delenv("REGISTRY_PASSWORD", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_env_token_value_123456")

    assert resolve_registry_credentials("cr.hf.co") == (
        "hf",
        "hf_env_token_value_123456",
    )
    # Registry-specific HF_TOKEN still applies when reading a cr.hf.co base image,
    # while never being sent to unrelated registries.
    assert resolve_registry_credentials("cr.hf.co", registry_scoped=False) == (
        "hf",
        "hf_env_token_value_123456",
    )
    assert (
        resolve_registry_credentials("untrusted.example", registry_scoped=False) is None
    )

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "hf_saved_login_token_999")
    assert resolve_registry_credentials("cr.hf.co") == (
        "hf",
        "hf_saved_login_token_999",
    )

    # Explicit password beats ambient REGISTRY_USERNAME/REGISTRY_PASSWORD even without --registry-user.
    monkeypatch.setenv("REGISTRY_USERNAME", "ambient_user")
    monkeypatch.setenv("REGISTRY_PASSWORD", "ambient_pass")
    assert resolve_registry_credentials("cr.hf.co", password="hf_explicit_token") == (
        "hf",
        "hf_explicit_token",
    )
    monkeypatch.delenv("REGISTRY_USERNAME", raising=False)
    monkeypatch.delenv("REGISTRY_PASSWORD", raising=False)

    # 1) cr.hf.co must never send HF_TOKEN on a Basic challenge or to a non-Hub realm,
    #    nor follow a redirect from the Hub token endpoint.
    seen_auths: list[tuple[str, str | None]] = []

    def bad_realm_handler(request: httpx.Request) -> httpx.Response:
        seen_auths.append((str(request.url), request.headers.get("Authorization")))
        if request.url.path.endswith("/basic"):
            return httpx.Response(401, headers={"WWW-Authenticate": 'Basic realm="hf"'})
        if request.url.path.endswith("/spoof"):
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": 'Bearer realm="https://evil.example/token",service="container_registry"'
                },
            )
        if request.url.path.endswith("/redirect-realm"):
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": f'Bearer realm="{HF_REGISTRY_REALM}",service="container_registry"'
                },
            )
        if str(request.url).startswith(HF_REGISTRY_REALM):
            return httpx.Response(
                307, headers={"Location": "https://evil.example/steal"}
            )
        return httpx.Response(200)

    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token_val")
    with OCIRegistryClient(
        http=httpx.Client(transport=httpx.MockTransport(bad_realm_handler)),
        credential_registry="cr.hf.co",
    ) as client:
        basic_resp = client._request(
            "GET", "cr.hf.co", "/v2/org/repo/manifests/basic", scope_key="pull:org/repo"
        )
        assert basic_resp.status_code == 401

        with pytest.raises(HarborImageError, match="unexpected realm"):
            client._request(
                "GET",
                "cr.hf.co",
                "/v2/org/repo/manifests/spoof",
                scope_key="pull:org/repo",
            )

        redirect_resp = client._request(
            "GET",
            "cr.hf.co",
            "/v2/org/repo/manifests/redirect-realm",
            scope_key="pull:org/repo",
        )
        assert redirect_resp.status_code == 401

    assert not any("evil.example" in url for url, _ in seen_auths)
    assert [
        auth for url, auth in seen_auths if not url.startswith(HF_REGISTRY_REALM)
    ] == [
        None,
        None,
        None,
    ]

    # 2) Non-HF registries must never send their login to Hugging Face hosts.
    seen_non_hf_realm_auth: list[str | None] = []

    def cross_realm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "ghcr.io":
            realm = (
                "https://hf.co/api/registry/token"
                if request.url.path.endswith("/v2")
                else HF_REGISTRY_REALM
            )
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": f'Bearer realm="{realm}",service="container_registry"'
                },
            )
        seen_non_hf_realm_auth.append(request.headers.get("Authorization"))
        return httpx.Response(401)

    with OCIRegistryClient(
        http=httpx.Client(transport=httpx.MockTransport(cross_realm_handler)),
        username="octo",
        password="ghp_secret",
        credential_registry="ghcr.io",
    ) as ghcr_client:
        ghcr_client._request(
            "GET", "ghcr.io", "/v2/org/repo/manifests/v1", scope_key="pull:org/repo"
        )
        ghcr_client._request(
            "GET", "ghcr.io", "/v2/org/repo/manifests/v2", scope_key="pull:org/repo"
        )
    assert seen_non_hf_realm_auth == [None, None]


def test_ensure_hf_container_repo_visibility_and_exist_ok():
    calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []
    lookups: list[tuple[str, dict[str, str]]] = []
    next_status = 200
    lookup_status = 404

    class FakeSession:
        def post(
            self, url: str, *, headers: dict[str, str], json: dict[str, Any]
        ) -> httpx.Response:
            calls.append((url, json, headers))
            return httpx.Response(
                next_status,
                json={"url": "https://huggingface.co/containers/org/tasks"},
                request=httpx.Request("POST", url),
            )

        def get(self, url: str, *, headers: dict[str, str]) -> httpx.Response:
            lookups.append((url, headers))
            return httpx.Response(
                lookup_status,
                json={},
                request=httpx.Request("GET", url),
            )

    session = FakeSession()
    for bad_repo in ("../models", "org/..", "org/tasks?x=1", "Org/tasks"):
        with pytest.raises(ValueError, match="cr.hf.co"):
            ensure_hf_container_repo(
                bad_repo,
                token="hf_secret_write_token",
                session=session,
                endpoint="https://huggingface.co",
            )
    url = ensure_hf_container_repo(
        "org/tasks",
        private=None,
        token="hf_secret_write_token",
        session=session,
        endpoint="https://huggingface.co",
    )
    assert url == "https://huggingface.co/containers/org/tasks"
    # Unset `private` sends `{}` so the namespace's default visibility applies (matching `hf containers create`).
    assert calls[-1][0] == "https://huggingface.co/api/containers/org/tasks"
    assert calls[-1][1] == {}
    lower_headers = {k.lower(): v for k, v in calls[-1][2].items()}
    assert lower_headers["authorization"] == "Bearer hf_secret_write_token"

    ensure_hf_container_repo(
        "org/tasks",
        private=True,
        token="hf_secret_write_token",
        session=session,
        endpoint="https://huggingface.co",
    )
    assert calls[-1][1] == {"private": True}

    ensure_hf_container_repo(
        "org/tasks",
        private=False,
        token="hf_secret_write_token",
        session=session,
        endpoint="https://huggingface.co",
    )
    assert calls[-1][1] == {"private": False}

    # 409 Conflict succeeds (exist_ok)
    next_status = 409
    assert (
        ensure_hf_container_repo(
            "org/tasks",
            token="hf_secret_write_token",
            session=session,
            endpoint="https://huggingface.co",
        )
        == "https://huggingface.co/containers/org/tasks"
    )

    assert lookups == []

    # 401, 402 and 403 mean the token cannot create repositories. It may still push to
    # one that exists, so those are accepted then, like `HfApi.create_repo(exist_ok=True)`.
    lookup_status = 200
    for status in (401, 402, 403):
        next_status = status
        lookups.clear()
        assert (
            ensure_hf_container_repo(
                "org/tasks",
                token="hf_secret_write_token",
                session=session,
                endpoint="https://huggingface.co",
            )
            == "https://huggingface.co/containers/org/tasks"
        )
        assert [url for url, _ in lookups] == [
            "https://huggingface.co/api/containers/org/tasks"
        ]
        lookup_headers = {k.lower(): v for k, v in lookups[0][1].items()}
        assert lookup_headers["authorization"] == "Bearer hf_secret_write_token"

    # A missing repository still fails. The error explains write access and the
    # Container Repos setting, and never leaks the token.
    next_status, lookup_status = 403, 404
    with pytest.raises(HarborImageError, match="Container Repos") as exc_info:
        ensure_hf_container_repo(
            "org/tasks",
            token="hf_secret_write_token",
            session=session,
            endpoint="https://huggingface.co",
        )
    assert "hf_secret_write_token" not in str(exc_info.value)

    # Any other failure is reported without looking for an existing repository.
    next_status, lookup_status = 500, 200
    lookups.clear()
    with pytest.raises(HarborImageError, match="HTTP 500"):
        ensure_hf_container_repo(
            "org/tasks",
            token="hf_secret_write_token",
            session=session,
            endpoint="https://huggingface.co",
        )
    assert lookups == []


def test_ensure_hf_container_repo_retries_with_canonical_namespace():
    posts: list[tuple[str, dict[str, Any]]] = []
    orgs = [{"name": "HuggingFaceSwarms"}]

    class FakeSession:
        def post(
            self, url: str, *, headers: dict[str, str], json: dict[str, Any]
        ) -> httpx.Response:
            posts.append((url, json))
            status = 200 if "/HuggingFaceSwarms/" in url else 403
            return httpx.Response(status, json={}, request=httpx.Request("POST", url))

        def get(self, url: str, *, headers: dict[str, str]) -> httpx.Response:
            if url.endswith("/api/whoami-v2"):
                return httpx.Response(
                    200,
                    json={"name": "user", "orgs": orgs},
                    request=httpx.Request("GET", url),
                )
            return httpx.Response(404, json={}, request=httpx.Request("GET", url))

    ensure_hf_container_repo(
        "huggingfaceswarms/tasks",
        private=True,
        token="hf_test",
        session=FakeSession(),
        endpoint="https://huggingface.co",
    )
    assert posts == [
        (
            "https://huggingface.co/api/containers/huggingfaceswarms/tasks",
            {"private": True},
        ),
        (
            "https://huggingface.co/api/containers/HuggingFaceSwarms/tasks",
            {"private": True},
        ),
    ]

    # A namespace the token's account does not belong to keeps the original error.
    posts.clear()
    orgs = [{"name": "OtherOrg"}]
    with pytest.raises(HarborImageError, match="HTTP 403"):
        ensure_hf_container_repo(
            "huggingfaceswarms/tasks",
            token="hf_test",
            session=FakeSession(),
            endpoint="https://huggingface.co",
        )
    assert [url for url, _ in posts] == [
        "https://huggingface.co/api/containers/huggingfaceswarms/tasks"
    ]


def test_head_blob_pull_challenge_does_not_poison_push_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """`HEAD /v2/<repo>/blobs/<digest>` challenges with `:pull`; `POST` must still get `:pull,push`."""
    fake = FakeOCIRegistry()
    fake.expected_creds = ("hf", "hf_write_tok")
    fake.seed_image("org/base", "v1")
    token_scopes: list[str] = []

    def strict_hf_handler(request: httpx.Request) -> httpx.Response:
        if (
            request.url.host == "huggingface.co"
            and request.url.path == "/api/registry/token"
        ):
            scope = request.url.params.get("scope", "")
            token_scopes.append(scope)
            auth = request.headers.get("Authorization", "")
            if "push" in scope:
                expected = "Basic " + base64.b64encode(b"hf:hf_write_tok").decode()
                if auth != expected:
                    return httpx.Response(401, json={"error": "unauthorized"})
                return httpx.Response(
                    200, json={"token": fake.valid_push_token, "expires_in": 300}
                )
            return httpx.Response(
                200, json={"token": fake.valid_pull_token, "expires_in": 300}
            )

        # Like real registries, presenting a valid pull-only JWT on a write route returns 403 DENIED.
        auth = request.headers.get("Authorization", "")
        if (
            request.method in {"POST", "PUT"}
            and auth == f"Bearer {fake.valid_pull_token}"
        ):
            return httpx.Response(
                403,
                json={"errors": [{"code": "DENIED", "message": "push access denied"}]},
            )

        resp = fake.handler(request)
        if resp.status_code == 401 and "WWW-Authenticate" in resp.headers:
            # Rewrite challenge realm to Hugging Face's token endpoint
            hdr = resp.headers["WWW-Authenticate"]
            hdr = hdr.replace(
                f"{request.url.scheme}://{request.url.netloc.decode()}/token",
                HF_REGISTRY_REALM,
            )
            return httpx.Response(401, headers={"WWW-Authenticate": hdr})
        return resp

    monkeypatch.setenv("HF_TOKEN", "hf_write_tok")
    monkeypatch.setenv("DOCKER_CONFIG", "/nonexistent")
    transport = httpx.MockTransport(strict_hf_handler)

    env_dir = tmp_path / "environment"
    (env_dir / "source").mkdir(parents=True)
    (env_dir / "source" / "app.py").write_text("x = 1\n", encoding="utf-8")
    parsed = classify_dockerfile(
        "FROM cr.hf.co/org/base:v1\nWORKDIR /app\nCOPY source/ /app/\n"
    )
    gz, diff_id = build_copy_layer_tar(env_dir, parsed.copy_ops)

    with (
        OCIRegistryClient(
            http=httpx.Client(transport=transport), anonymous=True
        ) as pub,
        OCIRegistryClient(
            http=httpx.Client(transport=transport), credential_registry="cr.hf.co"
        ) as reg,
    ):
        pushed = reg.append_layer(
            base_image=parsed.base_image,
            target_repo="cr.hf.co/org/tasks",
            target_tag="task-1",
            layer_tar_gz=gz,
            diff_id=diff_id,
            workdir=parsed.workdir,
            base_client=pub,
        )
        assert pushed.image.startswith("cr.hf.co/org/tasks@sha256:")
        # The probe asked for a pull-only token, which is cached apart from the push token.
        assert token_scopes.count("repository:org/tasks:pull") == 1
        assert "repository:org/tasks:pull,push" in token_scopes

        # A cached token that the registry no longer accepts is replaced.
        fake.valid_push_token = "tok-push-rotated"
        pushed_again = reg.append_layer(
            base_image=parsed.base_image,
            target_repo="cr.hf.co/org/tasks",
            target_tag="task-2",
            layer_tar_gz=gz,
            diff_id=diff_id,
            workdir=parsed.workdir,
            base_client=pub,
        )
        assert pushed_again.registry_digest == pushed.registry_digest


def test_registry_token_is_reused_until_30_seconds_before_it_expires(
    monkeypatch: pytest.MonkeyPatch,
):
    now = [1000.0]
    monkeypatch.setattr("openenv.harbor.images.time.monotonic", lambda: now[0])
    fake = FakeOCIRegistry()
    # The registry accepts both tokens, so only the client's own clock retires the first.
    fake.valid_pull_token, fake.valid_push_token = "tok-1", "tok-2"
    fake.seed_image("org/app", "v1")
    issued: list[str] = []
    presented: list[str | None] = []
    next_expires_in: list[int] = [600, 5, 600]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            issued.append(f"tok-{len(issued) + 1}")
            ttl = next_expires_in.pop(0) if next_expires_in else 600
            return httpx.Response(200, json={"token": issued[-1], "expires_in": ttl})
        presented.append(request.headers.get("Authorization"))
        return fake.handler(request)

    with OCIRegistryClient(
        http=httpx.Client(transport=httpx.MockTransport(handler)), anonymous=True
    ) as client:
        client.resolve_linux_amd64("ghcr.io/org/app:v1")
        assert issued == ["tok-1"]

        # One second short of the margin, the cached token is still used.
        now[0] += 569
        client.resolve_linux_amd64("ghcr.io/org/app:v1")
        assert issued == ["tok-1"]

        # Inside the margin a new token is requested, and the old one is not sent again.
        now[0] += 1
        presented.clear()
        client.resolve_linux_amd64("ghcr.io/org/app:v1")
        assert issued == ["tok-1", "tok-2"]
        assert "Bearer tok-1" not in presented

        # A short-lived token (expires_in < 10s) is never cached past its own expires_in.
        fake.valid_pull_token = "tok-3"
        now[0] += 5
        presented.clear()
        client.resolve_linux_amd64("ghcr.io/org/app:v1")
        assert issued == ["tok-1", "tok-2", "tok-3"]
        assert "Bearer tok-2" not in presented


def test_registry_reads_retry_429_and_5xx_and_writes_do_not(
    monkeypatch: pytest.MonkeyPatch,
):
    sleeps: list[float] = []
    monkeypatch.setattr("openenv.harbor.images.time.sleep", sleeps.append)
    fake = FakeOCIRegistry(require_push_auth=False)
    digest = fake.seed_image("org/app", "v1")
    # Scripted failures for manifest requests, each served to the next request of its method.
    failures: list[tuple[str, httpx.Response]] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        if (
            "/manifests/" in request.url.path
            and failures
            and failures[0][0] == request.method
        ):
            return failures.pop(0)[1]
        return fake.handler(request)

    with OCIRegistryClient(
        http=httpx.Client(transport=httpx.MockTransport(flaky)), anonymous=True
    ) as client:
        # A read is retried three times, waiting 250 ms and then doubling.
        failures[:] = [("GET", httpx.Response(status)) for status in (429, 503, 504)]
        resolved, _, _ = client.resolve_linux_amd64("ghcr.io/org/app:v1")
        assert resolved.registry_digest == digest
        assert sleeps == [0.25, 0.5, 1.0]

        # `Retry-After` sets the wait.
        sleeps.clear()
        failures[:] = [("GET", httpx.Response(429, headers={"Retry-After": "2"}))]
        client.resolve_linux_amd64("ghcr.io/org/app:v1")
        assert sleeps == [2.0]

        # A `Retry-After` above 30 seconds is not waited out.
        sleeps.clear()
        failures[:] = [("GET", httpx.Response(429, headers={"Retry-After": "31"}))]
        with pytest.raises(HarborImageError, match="HTTP 429"):
            client.resolve_linux_amd64("ghcr.io/org/app:v1")
        assert sleeps == []

        # The fourth failure in a row is returned.
        failures[:] = [("GET", httpx.Response(502)) for _ in range(4)]
        with pytest.raises(HarborImageError, match="HTTP 502"):
            client.resolve_linux_amd64("ghcr.io/org/app:v1")
        assert sleeps == [0.25, 0.5, 1.0]

        # A write is sent once: a retry could repeat a push that went through.
        failures[:] = [("PUT", httpx.Response(503)), ("PUT", httpx.Response(503))]
        with pytest.raises(HarborImageError, match="HTTP 503"):
            client.tag_manifest(parse_image_ref("ghcr.io/org/app"), "v1", "v2")
        assert len(failures) == 1
        assert "v2" not in fake.manifests["org/app"]


def test_cr_hf_co_public_verification_explains_a_private_repository(tmp_path: Path):
    _write_task(
        tmp_path / "tasks",
        "pinned",
        docker_image="cr.hf.co/org/private@sha256:" + "a" * 64,
    )

    def private_repo(request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            return httpx.Response(200, json={"token": "anonymous"})
        return httpx.Response(
            401,
            headers={
                "WWW-Authenticate": (
                    f'Bearer realm="{HF_REGISTRY_REALM}",service="container_registry",'
                    'scope="repository:org/private:pull",error="insufficient_scope"'
                )
            },
            text="DENIED",
        )

    with OCIRegistryClient(
        http=httpx.Client(transport=httpx.MockTransport(private_repo)), anonymous=True
    ) as pub:
        summary = build_harbor_images(tmp_path, registry_client=pub, public_client=pub)

    assert summary["failed"] == 1
    error = summary["tasks"]["pinned"]["error"]
    assert "HTTP 401" in error
    assert "repository may be private" in error
    assert "--no-verify-public" in error


def test_build_harbor_images_cr_hf_co_creates_repo_and_retains_gc_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake = FakeOCIRegistry()
    fake.expected_creds = ("hf", "hf_write_tok")

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.PAX_FORMAT) as base_tar:
        info = tarfile.TarInfo(name="etc/os-release")
        info.size = 3
        base_tar.addfile(info, io.BytesIO(b"ok\n"))
    raw_tar = tar_buf.getvalue()
    raw_digest = _sha(raw_tar)

    def seed_base(created_by: str) -> None:
        """Point `org/base:v1` at an `hf containers`-style image with an uncompressed `.tar` layer."""
        cfg_bytes = json.dumps(
            {
                "os": "linux",
                "architecture": "amd64",
                "config": {"Env": ["PATH=/usr/bin:/bin"], "WorkingDir": "/"},
                "rootfs": {"type": "layers", "diff_ids": [raw_digest]},
                "history": [{"created_by": created_by}],
            },
            sort_keys=True,
        ).encode()
        cfg_digest = _sha(cfg_bytes)
        base_manifest = json.dumps(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "config": {
                    "mediaType": "application/vnd.oci.image.config.v1+json",
                    "size": len(cfg_bytes),
                    "digest": cfg_digest,
                },
                "layers": [
                    {
                        "mediaType": "application/vnd.oci.image.layer.v1.tar",
                        "size": len(raw_tar),
                        "digest": raw_digest,
                    }
                ],
            },
            sort_keys=True,
        ).encode()
        fake.blobs.setdefault("org/base", {}).update(
            {raw_digest: raw_tar, cfg_digest: cfg_bytes}
        )
        entry = (base_manifest, "application/vnd.oci.image.manifest.v1+json")
        fake.manifests.setdefault("org/base", {}).update(
            {"v1": entry, _sha(base_manifest): entry}
        )

    seed_base("hf-containers")

    # Three distinct images for the stubbed RUN builder to "push", with no tag of their own.
    run_digests = []
    for n in (1, 2, 3):
        run_digests.append(fake.seed_image("org/tasks", f"seed-{n}", workdir=f"/v{n}"))
        del fake.manifests["org/tasks"][f"seed-{n}"]

    def tags_of(digest: str) -> list[str]:
        return sorted(
            ref
            for ref, (raw, _) in fake.manifests["org/tasks"].items()
            if not ref.startswith("sha256:") and _sha(raw) == digest
        )

    def digest_tag(digest: str) -> str:
        return "p-" + digest.replace(":", "-")

    def hf_cdn_handler(request: httpx.Request) -> httpx.Response:
        if (
            request.url.host == "huggingface.co"
            and request.url.path == "/api/registry/token"
        ):
            scope = request.url.params.get("scope", "")
            auth = request.headers.get("Authorization", "")
            if "push" in scope:
                expected = "Basic " + base64.b64encode(b"hf:hf_write_tok").decode()
                if auth != expected:
                    return httpx.Response(401, json={"error": "unauthorized"})
                return httpx.Response(200, json={"token": fake.valid_push_token})
            return httpx.Response(200, json={"token": fake.valid_pull_token})

        if request.url.host == "us.aws.cdn.hf.co":
            # Signed Xet CDN redirect must not receive registry Authorization headers
            assert "Authorization" not in request.headers
            _, repo_part, digest = request.url.path.split("/", 2)
            repo = repo_part.replace("__", "/")
            return httpx.Response(200, content=fake.blobs[repo][digest])

        if (
            request.url.host == "cr.hf.co"
            and request.method == "GET"
            and "/blobs/" in request.url.path
            and request.headers.get("Authorization")
            in {f"Bearer {fake.valid_pull_token}", f"Bearer {fake.valid_push_token}"}
        ):
            repo, digest = request.url.path[len("/v2/") :].split("/blobs/", 1)
            if digest in fake.blobs.get(repo, {}):
                return httpx.Response(
                    307,
                    headers={
                        "Location": f"https://us.aws.cdn.hf.co/{repo.replace('/', '__')}/{digest}?sig=ok"
                    },
                )

        resp = fake.handler(request)
        if resp.status_code == 401 and "WWW-Authenticate" in resp.headers:
            hdr = resp.headers["WWW-Authenticate"].replace(
                f"{request.url.scheme}://{request.url.netloc.decode()}/token",
                HF_REGISTRY_REALM,
            )
            return httpx.Response(401, headers={"WWW-Authenticate": hdr})
        return resp

    created_repos: list[tuple[str, dict[str, Any]]] = []

    class FakeHubSession:
        def post(
            self, url: str, *, headers: dict[str, str], json: dict[str, Any]
        ) -> SimpleNamespace:
            created_repos.append((url, json))
            return SimpleNamespace(
                status_code=200,
                headers={},
                json=lambda: {"url": "https://huggingface.co/containers/org/tasks"},
                raise_for_status=lambda: None,
            )

    monkeypatch.setenv("HF_TOKEN", "hf_write_tok")
    monkeypatch.setenv("DOCKER_CONFIG", "/nonexistent")
    transport = httpx.MockTransport(hf_cdn_handler)

    suite = tmp_path / "suite" / "tasks"
    copy_task = _write_task(
        suite,
        "copy-one",
        dockerfile="FROM cr.hf.co/org/base:v1\nWORKDIR /app\nCOPY app.py /app/app.py\n",
        env_files={"app.py": "v = 1\n"},
    )
    run_task = _write_task(
        suite,
        "run-one",
        dockerfile="FROM cr.hf.co/org/base:v1\nRUN echo v1\n",
    )

    # Conflicting --private + verify_public=True fails fast before creating repo or building
    with pytest.raises(HarborImageError, match="--no-verify-public"):
        build_harbor_images(
            tmp_path / "suite",
            registry="cr.hf.co/org/tasks",
            private=True,
            verify_public=True,
            hub_session=FakeHubSession(),
        )
    assert created_repos == []

    current_run_digest = {"digest": run_digests[0]}

    class StubRunBuilder:
        def build(self, **kwargs: Any) -> tuple[str, str]:
            d = current_run_digest["digest"]
            raw, mt = fake.manifests["org/tasks"][d]
            fake.manifests["org/tasks"][kwargs["target_tag"]] = (raw, mt)
            return d, "job-hf-1"

    with (
        OCIRegistryClient(
            http=httpx.Client(transport=transport),
            credential_registry="cr.hf.co",
        ) as reg,
        OCIRegistryClient(
            http=httpx.Client(transport=transport), anonymous=True
        ) as pub,
    ):
        v1 = build_harbor_images(
            tmp_path / "suite",
            registry="cr.hf.co/org/tasks",
            tag_prefix="p-",
            in_place=True,
            run_builder=StubRunBuilder(),
            registry_client=reg,
            public_client=pub,
            hub_session=FakeHubSession(),
        )
        assert v1["resolved"] == 2
        assert created_repos == [
            ("https://huggingface.co/api/containers/org/tasks", {})
        ]
        copy_v1 = v1["tasks"]["copy-one"]["registry_digest"]
        assert v1["tasks"]["run-one"]["registry_digest"] == run_digests[0]
        assert tags_of(copy_v1) == ["p-copy-one", digest_tag(copy_v1)]
        assert tags_of(run_digests[0]) == ["p-run-one", digest_tag(run_digests[0])]

        # Change both tasks and rebuild into the same repository. The task tags move
        # to the new images. cr.hf.co deletes images that no tag points to, so each
        # earlier image must keep its digest tag for its `@sha256:` pin to stay pullable.
        (copy_task / "environment" / "app.py").write_text("v = 2\n", encoding="utf-8")
        (run_task / "environment" / "Dockerfile").write_text(
            "FROM cr.hf.co/org/base:v1\nRUN echo v2\n", encoding="utf-8"
        )
        current_run_digest["digest"] = run_digests[1]

        v2 = build_harbor_images(
            tmp_path / "suite",
            registry="cr.hf.co/org/tasks",
            tag_prefix="p-",
            in_place=True,
            skip_pinned=False,
            run_builder=StubRunBuilder(),
            registry_client=reg,
            public_client=pub,
            hub_session=FakeHubSession(),
        )
        assert v2["resolved"] == 2
        copy_v2 = v2["tasks"]["copy-one"]["registry_digest"]
        assert copy_v2 != copy_v1
        assert tags_of(copy_v1) == [digest_tag(copy_v1)]
        assert tags_of(run_digests[0]) == [digest_tag(run_digests[0])]

        # Rebuild the same sources. The base tag has moved and the RUN build is not
        # reproducible, so the same environment hash yields new digests.
        seed_base("hf-containers, rebuilt")
        current_run_digest["digest"] = run_digests[2]

        v3 = build_harbor_images(
            tmp_path / "suite",
            registry="cr.hf.co/org/tasks",
            tag_prefix="p-",
            in_place=True,
            skip_pinned=False,
            per_task_receipts_dir=tmp_path / "receipts",
            run_builder=StubRunBuilder(),
            registry_client=reg,
            public_client=pub,
            hub_session=FakeHubSession(),
        )
        assert v3["resolved"] == 2
        for task_id in ("copy-one", "run-one"):
            assert v3["tasks"][task_id]["env_hash"] == v2["tasks"][task_id]["env_hash"]
        assert v3["tasks"]["copy-one"]["registry_digest"] not in {copy_v1, copy_v2}
        assert v3["tasks"]["run-one"]["registry_digest"] == run_digests[2]
        assert tags_of(copy_v2) == [digest_tag(copy_v2)]
        assert tags_of(run_digests[1]) == [digest_tag(run_digests[1])]

        # A run that resumes every task from receipts pushes nothing, so it does not
        # ask the Hub for the repository again.
        created_repos.clear()
        resumed = build_harbor_images(
            tmp_path / "suite",
            registry="cr.hf.co/org/tasks",
            tag_prefix="p-",
            skip_pinned=False,
            per_task_receipts_dir=tmp_path / "receipts",
            run_builder=StubRunBuilder(),
            registry_client=reg,
            public_client=pub,
            hub_session=FakeHubSession(),
        )
        assert resumed["resolved"] == 2
        assert created_repos == []


def test_docker_buildx_builder_injects_isolated_hf_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    user_docker = tmp_path / "user-docker"
    (user_docker / "buildx").mkdir(parents=True)
    (user_docker / "config.json").write_text(
        json.dumps(
            {
                "credsStore": "osxkeychain",
                "auths": {"ghcr.io": {"auth": base64.b64encode(b"u:p").decode()}},
            }
        ),
        encoding="utf-8",
    )
    # Relative DOCKER_CONFIG must still produce valid absolute symlinks in the isolated config dir.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DOCKER_CONFIG", "user-docker")
    monkeypatch.setenv("HF_TOKEN", "hf_buildx_push_secret")

    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text(
        "FROM python:3.12-slim\nRUN echo ok\n", encoding="utf-8"
    )
    expected = "sha256:" + "8" * 64
    captured_cfg: dict[str, Any] = {}
    saw_buildx_symlink = {"ok": False}

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        run_env = kwargs.get("env") or {}
        cfg_dir = Path(run_env["DOCKER_CONFIG"])
        assert cfg_dir != user_docker
        buildx_link = cfg_dir / "buildx"
        saw_buildx_symlink["ok"] = (
            buildx_link.is_symlink()
            and buildx_link.is_dir()
            and buildx_link.resolve() == (user_docker / "buildx").resolve()
        )
        captured_cfg.update(
            json.loads((cfg_dir / "config.json").read_text(encoding="utf-8"))
        )
        meta_idx = cmd.index("--metadata-file") + 1
        Path(cmd[meta_idx]).write_text(
            json.dumps({"containerimage.digest": expected}), encoding="utf-8"
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("openenv.harbor.images.subprocess.run", fake_run)
    digest, _ = DockerBuildxBuilder().build(
        env_dir=env_dir,
        env_hash="1" * 64,
        target_repo="cr.hf.co/openenv/tasks",
        target_tag="t1",
    )
    assert digest == expected
    assert saw_buildx_symlink["ok"] is True
    assert captured_cfg["credsStore"] == "osxkeychain"
    assert captured_cfg["credHelpers"]["cr.hf.co"] == ""
    assert "ghcr.io" in captured_cfg["auths"]
    assert (
        base64.b64decode(captured_cfg["auths"]["cr.hf.co"]["auth"]).decode()
        == "hf:hf_buildx_push_secret"
    )


def test_cli_build_images_forwards_private_and_public_visibility_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seen_private: list[bool | None] = []

    def fake_build(root: Path, **kwargs: Any) -> dict[str, Any]:
        seen_private.append(kwargs.get("private"))
        return {
            "total_tasks": 0,
            "unique_environments": 0,
            "resolved": 0,
            "built_no_push": 0,
            "failed": 0,
            "actions": {
                "keep_pinned": 0,
                "verify_shared": 0,
                "oci_append": 0,
                "build": 0,
            },
            "registry": kwargs.get("registry"),
            "tasks": {},
        }

    monkeypatch.setattr("openenv.harbor.images.build_harbor_images", fake_build)

    for extra_flags, expected in [
        ([], None),
        (["--public"], False),
        (["--private", "--no-verify-public"], True),
    ]:
        res = CliRunner().invoke(
            app,
            [
                "build-images",
                str(tmp_path),
                "--registry",
                "cr.hf.co/org/tasks",
                "--json",
                *extra_flags,
            ],
        )
        assert res.exit_code == 0, res.output

    assert seen_private == [None, False, True]
