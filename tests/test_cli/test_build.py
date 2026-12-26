# SPDX-License-Identifier: BSD-3-Clause

"""Tests for openenv build helpers."""

import builtins
from pathlib import Path
from unittest.mock import patch

import pytest
from openenv.cli.__main__ import app
from openenv.cli.commands.build import (
    _detect_build_context,
    _docker_build_command,
    _parse_build_args,
    _prepare_inrepo_build,
    _prepare_standalone_build,
    tomllib,
)
from typer.testing import CliRunner


def test_detect_build_context_uses_envs_child_as_in_repo(tmp_path: Path) -> None:
    """An environment below repo_root/envs uses the repository as build context."""
    repo_root = tmp_path / "repo"
    env_path = repo_root / "envs" / "example_env"
    env_path.mkdir(parents=True)
    (repo_root / ".git").mkdir()

    assert _detect_build_context(env_path) == (
        "in-repo",
        repo_root.absolute(),
        repo_root.absolute(),
    )


def test_detect_build_context_keeps_repo_sibling_standalone(tmp_path: Path) -> None:
    """A repo-local directory outside envs/ remains a standalone environment."""
    repo_root = tmp_path / "repo"
    env_path = repo_root / "examples" / "example_env"
    env_path.mkdir(parents=True)
    (repo_root / ".git").mkdir()

    assert _detect_build_context(env_path) == (
        "standalone",
        env_path.absolute(),
        None,
    )


def test_detect_build_context_keeps_non_git_path_standalone(tmp_path: Path) -> None:
    """A path outside any repository remains a standalone environment."""
    env_path = tmp_path / "example_env"
    env_path.mkdir()

    assert _detect_build_context(env_path) == (
        "standalone",
        env_path.absolute(),
        None,
    )


def test_parse_build_args_preserves_values_with_equals() -> None:
    """Build arg parsing only splits on the first equals sign."""
    assert _parse_build_args(["ENV=prod", "TOKEN=a=b=c"]) == {
        "ENV": "prod",
        "TOKEN": "a=b=c",
    }


def test_parse_build_args_warns_and_skips_invalid(capsys) -> None:
    """Malformed build args keep the existing warning-and-skip behavior."""
    assert _parse_build_args(["missing_equals", "ENV=prod"]) == {"ENV": "prod"}

    captured = capsys.readouterr()
    assert "Warning: Invalid build arg format: missing_equals" in captured.err


def test_docker_build_command_preserves_existing_order(tmp_path: Path) -> None:
    """Docker command assembly keeps the existing option ordering."""
    dockerfile = tmp_path / "Dockerfile"
    build_dir = tmp_path / "build"

    assert _docker_build_command(
        tag="openenv-example",
        dockerfile=dockerfile,
        build_dir=build_dir,
        build_args={"BUILD_MODE": "standalone", "ENV_NAME": "example"},
        no_cache=False,
    ) == [
        "docker",
        "build",
        "-t",
        "openenv-example",
        "-f",
        str(dockerfile),
        "--build-arg",
        "BUILD_MODE=standalone",
        "--build-arg",
        "ENV_NAME=example",
        str(build_dir),
    ]


def test_docker_build_command_includes_no_cache_before_build_args(
    tmp_path: Path,
) -> None:
    """No-cache builds keep the current flag placement before build args."""
    dockerfile = tmp_path / "Dockerfile"
    build_dir = tmp_path / "build"

    assert _docker_build_command(
        tag="openenv-example",
        dockerfile=dockerfile,
        build_dir=build_dir,
        build_args={"TOKEN": "a=b=c"},
        no_cache=True,
    ) == [
        "docker",
        "build",
        "-t",
        "openenv-example",
        "-f",
        str(dockerfile),
        "--no-cache",
        "--build-arg",
        "TOKEN=a=b=c",
        str(build_dir),
    ]


def test_standalone_build_checks_dependencies_without_tomli(
    tmp_path, monkeypatch, capsys
):
    env = tmp_path / "env"
    env.mkdir()
    (env / "pyproject.toml").write_text(
        '[project]\nname = "example"\ndependencies = []\n'
    )
    original_import = builtins.__import__

    def without_tomli(name, *args, **kwargs):
        if name == "tomli":
            raise ImportError("tomli unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_tomli)
    _prepare_standalone_build(env, tmp_path / "build")
    assert "doesn't list the openenv dependency" in capsys.readouterr().out


def test_inrepo_build_preserves_environment_dependencies(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src" / "openenv").mkdir(parents=True)
    (repo / "src" / "openenv" / "__init__.py").touch()
    env = repo / "envs" / "example"
    env.mkdir(parents=True)
    (env / "pyproject.toml").write_text(
        '[project]\nname = "example"\ndependencies = ["openenv>=0.2.0", "openenv-echo-env"]\n'
    )
    (env / "uv.lock").write_text("old lock")
    built = _prepare_inrepo_build(env, repo, tmp_path / "build")
    with (built / "pyproject.toml").open("rb") as f:
        dependencies = tomllib.load(f)["project"]["dependencies"]
    assert dependencies == ["openenv-echo-env", "openenv @ file:///app/env/openenv"]
    assert not (built / "uv.lock").exists()


@pytest.mark.parametrize("custom_dockerfile", [False, True])
def test_build_uses_explicit_context(tmp_path, monkeypatch, custom_dockerfile):
    monkeypatch.chdir(tmp_path)
    env = Path("demo_env")
    (env / "server").mkdir(parents=True)
    (env / "openenv.yaml").write_text("name: demo_env\n")
    (env / "server" / "Dockerfile").write_text("FROM scratch\n")
    context = Path("alternate")
    (context / "server").mkdir(parents=True)
    (context / "server" / "Dockerfile").write_text("FROM scratch\n")
    dockerfile = Path("Customfile") if custom_dockerfile else context / "Dockerfile"
    dockerfile.write_text("FROM scratch\n")
    args = ["build", str(env), "--context", str(context)]
    if custom_dockerfile:
        args.extend(["--dockerfile", str(dockerfile)])

    with patch("openenv.cli.commands.build._run_command") as run:
        run.return_value.returncode = 0
        result = CliRunner().invoke(app, args)

    assert result.exit_code == 0, result.output
    command = run.call_args.args[0]
    assert Path(command[-1]).resolve() == context.resolve()
    assert Path(command[command.index("-f") + 1]).resolve() == dockerfile.resolve()


@pytest.mark.parametrize("invalid", ["missing", "Dockerfile"])
def test_build_rejects_invalid_context_before_docker(tmp_path, invalid):
    (tmp_path / "openenv.yaml").write_text("name: demo_env\n")
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    with patch("openenv.cli.commands.build._run_command") as run:
        run.return_value.returncode = 0
        result = CliRunner().invoke(
            app, ["build", str(tmp_path), "-c", str(tmp_path / invalid)]
        )

    assert result.exit_code == 2
    assert "--context" in result.output
    run.assert_not_called()
