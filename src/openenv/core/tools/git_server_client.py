#!/usr/bin/env python3
"""
Git Server Client for connecting to external Gitea instance.

This module provides a lightweight client for interacting with a shared
Gitea service, optimized for task-based isolation where multiple environment
instances share the same Gitea server but have isolated workspaces.
"""

import atexit
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlparse

# Git subcommands an agent may run. Left out: those that run other programs (submodule, bisect,
# difftool, filter-branch) or read files outside the repository (hash-object, apply, am), and
# global options before the subcommand (`-c`, `-C`, `--git-dir`).
_AGENT_SUBCOMMANDS = frozenset(
    {
        "add",
        "blame",
        "branch",
        "checkout",
        "cherry-pick",
        "commit",
        "config",
        "describe",
        "diff",
        "fetch",
        "grep",
        "init",
        "log",
        "ls-files",
        "merge",
        "mv",
        "pull",
        "push",
        "rebase",
        "remote",
        "reset",
        "restore",
        "rev-parse",
        "revert",
        "rm",
        "shortlog",
        "show",
        "stash",
        "status",
        "switch",
        "tag",
    }
)
# Options that run a program or read or write a path outside the repository. Git also accepts any
# unambiguous prefix of a long option, so prefixes are refused too.
_BLOCKED_LONG_OPTIONS = (
    "--config",
    "--exec",
    "--ext-diff",
    "--extcmd",
    "--file",
    "--no-index",
    "--open-files-in-pager",
    "--output",
    "--pathspec-from-file",
    "--receive-pack",
    "--template",
    "--upload-pack",
)
_BLOCKED_SHORT_OPTIONS = "FOx"  # -F <file>, grep -O <pager>, rebase -x <cmd>
_SECRET_ENV_NAME = re.compile(r"(^|_)(TOKEN|KEY|SECRET|PASSWORD)(_|$)", re.IGNORECASE)


def _refusal(args: list[str]) -> str | None:
    """Why an agent's git arguments are refused, or `None` when they may run."""
    if not args or args[0] not in _AGENT_SUBCOMMANDS:
        return f"git {args[0] if args else ''} is not available here"
    if args[0] == "config" and (
        len(args) > 3 or args[1:2] not in (["--get"], ["--get-all"], ["--list"])
    ):
        return "git config is not available here, except --get <key>, --get-all <key> and --list"
    for arg in args[1:]:
        name = arg.split("=", 1)[0]
        if name.startswith("--") and len(name) > 2:
            if any(option.startswith(name) for option in _BLOCKED_LONG_OPTIONS):
                return f"{name} is not available here"
        elif name.startswith("-") and set(name[1:]) & set(_BLOCKED_SHORT_OPTIONS):
            return f"{name} is not available here"
    return None


@dataclass
class RepoInfo:
    """Information about a repository."""

    name: str
    url: str
    commit: str
    clone_url: str


class GitServerClient:
    """
    Client for connecting to an external Gitea server.

    This client is optimized for task-based isolation where:
    - Multiple tasks share the same Gitea instance
    - Each task has its own isolated workspace
    - Fast reset() via git operations (no server restart)
    - Repos are pre-migrated to Gitea once

    Args:
        gitea_url: URL of the Gitea server (e.g., "http://gitea:3000")
        username: Gitea username for authentication
        password: Gitea password for authentication
        workspace_dir: Local workspace directory for cloning repos

    Examples:

        ```python
        import os

        # Connect to shared Gitea (credentials from environment)
        client = GitServerClient(
            gitea_url=os.getenv("GITEA_URL"),
            username=os.getenv("GITEA_USERNAME"),
            password=os.getenv("GITEA_PASSWORD")
        )
        client.wait_for_ready()
        # Clone repo to workspace
        path = client.clone_to_workspace("my-repo", commit="abc123")
        # Fast reset to base state
        client.reset_workspace("my-repo", commit="abc123")
        ```
    """

    def __init__(
        self,
        gitea_url: str,
        username: str,
        password: str,
        workspace_dir: str = "/workspace",
    ):
        """Initialize Git Server Client."""
        self.gitea_url = gitea_url.rstrip("/")
        self.username = username
        self.password = password
        self.workspace_dir = Path(workspace_dir)
        self.is_ready = False

        # Parse Gitea URL
        parsed = urlparse(self.gitea_url)
        self.domain = parsed.hostname or "localhost"
        self.port = parsed.port or 3000

        # Ensure workspace exists
        os.makedirs(self.workspace_dir, exist_ok=True)

        # Configure git credentials
        self._configure_git()

    def _configure_git(self):
        """
        Configure git identity and credentials for automatic authentication.

        The config lives in a client-owned temp directory and is passed to git via
        `GIT_CONFIG_GLOBAL`, so the user's `~/.gitconfig` and `~/.git-credentials`
        are never touched.
        """
        config_dir = Path(tempfile.mkdtemp(prefix="openenv-git-"))
        atexit.register(shutil.rmtree, config_dir, ignore_errors=True)

        # Git credentials. The entry must match the URL git is given (scheme and
        # host[:port]), and the user name and password must be percent-encoded
        # so characters such as "@", ":", "/" or "#" do not break the URL.
        parsed = urlparse(self.gitea_url)
        user = quote(self.username, safe="")
        password = quote(self.password, safe="")
        git_credentials = f"{parsed.scheme}://{user}:{password}@{parsed.netloc}\n"
        gitcreds_path = config_dir / "git-credentials"
        gitcreds_path.write_text(git_credentials)
        gitcreds_path.chmod(0o600)

        # Git config
        git_config = f"""[user]
    name = {self.username}
    email = {self.username}@local.env
[init]
    defaultBranch = main
[credential]
    helper = store --file {gitcreds_path}
"""
        gitconfig_path = config_dir / "gitconfig"
        gitconfig_path.write_text(git_config)

        # Agents run git in this environment, so it carries no credentials of the server.
        self._git_env = {
            **{k: v for k, v in os.environ.items() if not _SECRET_ENV_NAME.search(k)},
            "GIT_CONFIG_GLOBAL": str(gitconfig_path),
            "GIT_ALLOW_PROTOCOL": "http:https",
        }

    def wait_for_ready(self, timeout: int = 30) -> bool:
        """
        Wait for Gitea server to be ready.

        Args:
            timeout (`int`, *optional*, defaults to `30`):
                Maximum seconds to wait.

        Returns:
            `bool`: True if server is ready, False otherwise.
        """
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                result = subprocess.run(
                    ["curl", "-sf", f"{self.gitea_url}/"],
                    capture_output=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    self.is_ready = True
                    return True
            except subprocess.TimeoutExpired:
                pass
            except Exception:
                pass

            time.sleep(1)

        return False

    def list_repositories(self) -> list[dict[str, str]]:
        """
        List all repositories in Gitea.

        Returns:
            `list` of repository information dictionaries.
        """
        if not self.is_ready:
            raise RuntimeError("Gitea server is not ready")

        result = subprocess.run(
            [
                "curl",
                "-s",
                f"{self.gitea_url}/api/v1/user/repos",
                "-u",
                f"{self.username}:{self.password}",
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            return []

        try:
            repos = json.loads(result.stdout)
            return [
                {
                    "name": repo["name"],
                    "full_name": repo["full_name"],
                    "clone_url": repo["clone_url"],
                    "description": repo.get("description", ""),
                }
                for repo in repos
            ]
        except (json.JSONDecodeError, KeyError):
            return []

    def clone_to_workspace(
        self, repo_name: str, target_dir: str | None = None, commit: str = "main"
    ) -> str:
        """
        Clone a repository to the workspace at a specific commit.

        This creates a fresh clone optimized for task isolation.

        Args:
            repo_name (`str`):
                Name of repository to clone.
            target_dir (`str`, *optional*):
                Target directory name. Defaults to `repo_name`.
            commit (`str`, *optional*, defaults to `"main"`):
                Commit hash or branch to check out.

        Returns:
            `str`: Path to cloned repository.

        Raises:
            RuntimeError: If clone fails.
        """
        if not self.is_ready:
            raise RuntimeError("Gitea server is not ready")

        target_dir = target_dir or repo_name
        workspace = self.workspace_dir.resolve()
        target_path = (workspace / target_dir).resolve()
        if target_path == workspace or not target_path.is_relative_to(workspace):
            raise ValueError(f"target_dir {target_dir!r} is outside the workspace")

        # Remove existing directory if present
        if target_path.exists():
            shutil.rmtree(target_path)

        clone_url = f"{self.gitea_url}/{self.username}/{repo_name}.git"

        # Clone repository
        result = subprocess.run(
            ["git", "clone", clone_url, str(target_path)],
            env=self._git_env,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(f"Clone failed: {result.stderr}")

        # Checkout specific commit
        if commit != "main":
            result = subprocess.run(
                ["git", "checkout", commit],
                cwd=str(target_path),
                env=self._git_env,
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                raise RuntimeError(f"Checkout failed: {result.stderr}")

        return str(target_path)

    def reset_workspace(self, repo_name: str, commit: str = "main") -> bool:
        """
        Fast reset of workspace to base state (optimized for task resets).

        This is much faster than re-cloning. It:
        1. Drops uncommitted changes, untracked files and any unfinished merge, rebase,
           cherry-pick or revert
        2. Checks out the target commit
        3. Resets to that commit (hard), as it is on the server when it is a branch

        Args:
            repo_name (`str`):
                Name of repository (directory in workspace).
            commit (`str`, *optional*, defaults to `"main"`):
                Commit hash or branch to reset to.

        Returns:
            `bool`: True if reset successful.

        Raises:
            RuntimeError: If reset fails.
        """
        repo_path = self.workspace_dir / repo_name

        if not repo_path.exists():
            raise RuntimeError(f"Repository not found in workspace: {repo_name}")

        # Fetch latest (in case commit is new)
        subprocess.run(
            ["git", "fetch", "--all"],
            cwd=str(repo_path),
            env=self._git_env,
            capture_output=True,
        )

        # Drop what the last episode left behind first: git refuses to check out over
        # uncommitted changes, untracked files or unresolved conflicts, and an unfinished
        # rebase, cherry-pick or revert of several commits outlives `reset --hard`. Each
        # `--quit` fails when that operation is not in progress, which is fine.
        for args in (
            ["rebase", "--quit"],
            ["cherry-pick", "--quit"],
            ["revert", "--quit"],
            ["reset", "--hard"],
            ["clean", "-fdx"],
        ):
            subprocess.run(
                ["git", *args],
                cwd=str(repo_path),
                env=self._git_env,
                capture_output=True,
            )

        # Checkout and hard reset to commit
        result = subprocess.run(
            ["git", "checkout", commit],
            cwd=str(repo_path),
            env=self._git_env,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(f"Checkout failed: {result.stderr}")

        # A local branch keeps the last episode's commits, so use the server's branch.
        result = subprocess.run(
            ["git", "reset", "--hard", f"origin/{commit}"],
            cwd=str(repo_path),
            env=self._git_env,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            # Not a branch on the server: a commit hash or a tag
            result = subprocess.run(
                ["git", "reset", "--hard", commit],
                cwd=str(repo_path),
                env=self._git_env,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"Reset failed: {result.stderr}")

        return True

    def execute_git_command(
        self, command: str, working_dir: str = ""
    ) -> tuple[int, str, str]:
        """
        Execute a git command in the workspace.

        Args:
            command (`str`):
                Git command to execute (without `git` prefix).
            working_dir (`str`, *optional*, defaults to `""`):
                Working directory relative to workspace.

        Returns:
            `tuple` of (exit_code, stdout, stderr).
        """
        workspace = self.workspace_dir.resolve()
        work_path = (workspace / working_dir).resolve()
        if not work_path.is_relative_to(workspace):
            return (1, "", f"working_dir {working_dir!r} is outside the workspace")

        if not work_path.exists():
            return (1, "", f"Working directory does not exist: {work_path}")

        args = shlex.split(command)
        refusal = _refusal(args)
        if refusal:
            return (1, "", refusal)
        cmd_parts = ["git"] + args

        result = subprocess.run(
            cmd_parts,
            cwd=str(work_path),
            env=self._git_env,
            capture_output=True,
            text=True,
        )

        return (result.returncode, result.stdout, result.stderr)

    def get_current_commit(self, repo_name: str) -> str:
        """
        Get current commit hash of a workspace repository.

        Args:
            repo_name (`str`):
                Name of repository in workspace.

        Returns:
            `str`: Commit hash.
        """
        repo_path = self.workspace_dir / repo_name

        if not repo_path.exists():
            raise RuntimeError(f"Repository not found: {repo_name}")

        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_path),
            env=self._git_env,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(f"Failed to get commit: {result.stderr}")

        return result.stdout.strip()

    def workspace_exists(self, repo_name: str) -> bool:
        """Check if a repository exists in workspace."""
        return (self.workspace_dir / repo_name).exists()
