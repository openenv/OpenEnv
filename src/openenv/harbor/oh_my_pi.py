"""Oh My Pi (`omp`, @oh-my-pi/pi-coding-agent) as a Harbor agent routed to OpenEnv's capture proxy.

The `oh-my-pi` seam (`seams.py`) points its `import_path` at `InterceptOhMyPi`; Harbor has no adapter for it. Its tool
set and output limit come from `OPENENV_OMP_TOOLS` and `OPENENV_OMP_MAX_TOKENS` where the server runs (see
`intercept_kwargs`).

Oh My Pi is a fork of pi, so this subclasses Harbor's `Pi` and keeps what is the same:
  - the session log under `agent/pi/sessions/`: Harbor turns it into `trajectory.json`, and OpenEnv's fallback reader
    (`atif._pi_session_as_atif`) reads it. The reconciliation needs one of the two: model calls that the harness's own
    trace does not count as agent steps (titles, compaction, cache warming) are marked auxiliary and get no reward;
  - the custom-provider config: a provider `intercept` (`openai-completions`) pointing at the proxy, with the
    capture session as its key, as OpenEnv's `InterceptPi` writes for pi.

What differs from pi (checked against omp 19.3.0):
  - omp runs on Bun (`engines: bun >=1.4.4`), not Node. Bun's zip is downloaded from its GitHub release (the target
    chosen as bun.sh's installer does) and extracted with `unzip`, else Python's `zipfile`, else `busybox unzip`;
    `unzip` is installed with the package manager only when none of those exists;
  - its config dir is `~/.omp/agent` (moved by `PI_CODING_AGENT_DIR`) and the provider file is `models.yml`; JSON is
    valid YAML, so the file is written as JSON;
  - it has many more tools than pi (eval, task, web_search, lsp, debug, ...). `tools` limits the run to a set of
    built-ins (`--no-tools --tools ...`, which also loads no MCP, LSP, extensions, custom tools or memory);
  - it makes model calls of its own (titles, compaction, the advisor). They are turned off with flags and a
    `--config` overlay, so each rollout is the agent's calls only.

The reasoning effort is not sent, so vLLM's `--default-chat-template-kwargs` sets it, as for pi. Without
`compat.supportsReasoningEffort: false`, omp 19.3.0 sends `reasoning_effort: "high"` on every call, even with no
`reasoning` flag on the model and no `--thinking`: that would override EFFORT=none runs.

Two more settings, found in the first HF Jobs smoke eval (10 TB 2.1 tasks, 2026-11-30):
  - `input: ["text"]` on the model: omp otherwise treats a custom model as image-capable, its `read` tool returns a
    PNG as an image, and vLLM (Inkling served text-only) refuses the next call with `At most 0 image(s) may be
    provided in one prompt`, ending the rollout (chess-best-move). Text-only, `read` returns the image's metadata;
  - `--thinking off`: for a model id omp's catalog does not know (a LoRA adapter's name, a checkpoint path), omp
    first probes its thinking support with up to 7 side calls ("What is 17 times 23?") and then sends
    `reasoning_effort` on every call, `supportsReasoningEffort: false` notwithstanding. `--thinking off` removes both
    and leaves the replayed history as it was (reasoning is still sent back with each assistant turn).

Found in the smoke training run (Slurm 551176) and a trace-dump eval (2026-12-01): omp replays earlier turns' reasoning
(`reasoning_content`) only when `compat.replayReasoningContent` is set, and its default is true only for a base URL that
looks local (loopback or a private address). The capture proxy is reached through a public tunnel (Cloudflare,
gradio.live), so omp dropped every past turn's reasoning: the next prompt then no longer extended the tokens the model
had generated, and the capture forked after every turn that thought (`fork_frac` 0.1–0.6 against pi's 0.01).
`replayReasoningContent: true` restores it; checked against the stub server on a non-local host name.

Found before the first full training run (2026-12-01): installing from npm and GitHub in every sandbox downloads
≈200 MB per rollout (Bun's zip, then ≈500 MB unpacked of npm packages, 286 MB of it omp's native binaries), about 10
installs a minute at 96 rollouts in flight. That risks npm/GitHub rate limits, and with no lockfile a dependency release
during a run would change the installed versions. So on x64 glibc images, `install()` first downloads a prebuilt bundle
(Bun 1.4.4 baseline + omp 19.3.0's global install with its `bun.lock`) from a Hugging Face dataset, checks its SHA-256
and unpacks it into `$BUN_INSTALL`. On another platform, another version, or any failure there, it installs as before.

Tested locally with omp 19.3.0 on Bun 1.4.4 against a stub OpenAI server: the command line and both files are
accepted, every call goes to `{base_url}/v1/chat/completions` with the session as the bearer key, with
`max_completion_tokens` and no `reasoning_effort`, and the six tools only. OpenEnv's pi session reader and Harbor's
pi trajectory converter both read the session log (one agent step per call, token counts kept). At startup omp also
calls `GET {base_url}/v1/models`, which the capture proxy serves.
"""

from __future__ import annotations

import json
import os
import shlex
from pathlib import PurePosixPath
from typing import Any

from harbor.agents.installed.base import PackageSpec
from harbor.agents.installed.pi import Pi
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


OMP_PACKAGE = "@oh-my-pi/pi-coding-agent"
OMP_VERSION = "19.3.0"
BUN_VERSION = "1.4.4"  # the minimum omp 19.3.0 declares
PROVIDER = "intercept"  # the same provider name OpenEnv's pi seam uses
# Outside the home folder: tasks may run the agent as a user whose home is read-only or shared
AGENT_DIR = PurePosixPath("/tmp/openenv-omp-agent")
# Close to pi's tool set. omp's own default adds eval (Python/JS with browser helpers), task (subagents),
# web_search, lsp, debug, ast_edit and todo
DEFAULT_TOOLS = "read,bash,edit,write,grep,glob"
# Settings omp reads from a `--config` overlay. Each one would add model calls that are not agent turns, or reach
# the network, during a rollout
SETTINGS = {
    "compaction": {
        "enabled": False
    },  # the proxy's context-window stop ends long rollouts instead
    "advisor": {"enabled": False},
    "memory": {"backend": "off"},
    "update": {"auto": False},
}
# Flags turning off what the settings above do not cover
FLAGS = (
    "--no-title --no-prewalk --no-lsp --no-pty --no-extensions --no-skills --no-rules "
    "--offline --no-judge --no-spotlight --approval-mode yolo "
    # The effort stays vLLM's; without this omp probes an unknown model and sends reasoning_effort (see the docstring)
    "--thinking off"
)
# The training images (UltraTerminals, with the harnesses in /opt/agents) have a /tmp of mode 755: the layer copying
# /tmp/hermes resets it. Root writes there anyway, but apt's `_apt` user cannot (`apt-get install` fails with
# "Couldn't create temporary file /tmp/apt.conf..."), nor can an agent running as another user: that one gets its
# config dir and TMPDIR under its home instead. The shell variable D is the config dir in every command below
PATH_PREFIX = (
    'export BUN_INSTALL="$HOME/.bun"; export PATH="$BUN_INSTALL/bin:$PATH"; '
    f'if [ -w /tmp ]; then D={AGENT_DIR.as_posix()}; else D="$HOME/.openenv-omp-agent"; '
    'export TMPDIR="$D/tmp"; mkdir -p "$TMPDIR"; fi; '
)
# Bun without its installer, which requires `unzip`: the same target choice (musl on Alpine, baseline without AVX2)
INSTALL_BUN = (
    "set -euo pipefail; "
    '[ -x "$BUN_INSTALL/bin/bun" ] && exit 0; '
    'case "$(uname -m)" in aarch64|arm64) t=linux-aarch64 ;; *) t=linux-x64 ;; esac; '
    '[ -f /etc/alpine-release ] && t="$t-musl"; '
    'case "$t" in linux-x64*) grep -q avx2 /proc/cpuinfo || t="$t-baseline" ;; esac; '
    'mkdir -p "$BUN_INSTALL/bin"; z="$BUN_INSTALL/bin/bun.zip"; '
    'curl -fsSL -o "$z" "https://github.com/oven-sh/bun/releases/download/bun-v{version}/bun-$t.zip"; '
    'if command -v unzip >/dev/null; then unzip -oqd "$BUN_INSTALL/bin" "$z"; '
    "elif command -v python3 >/dev/null; then "
    'python3 -c \'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])\' "$z" "$BUN_INSTALL/bin"; '
    'elif command -v busybox >/dev/null; then busybox unzip -oq -d "$BUN_INSTALL/bin" "$z"; '
    "else echo 'no unzip, python3 or busybox to extract bun' >&2; exit 3; fi; "
    'mv "$BUN_INSTALL/bin/bun-$t/bun" "$BUN_INSTALL/bin/bun"; chmod +x "$BUN_INSTALL/bin/bun"; '
    'rm -r "$BUN_INSTALL/bin/bun-$t"; rm "$z"; bun --version'
)

# Prebuilt Bun + omp (see the docstring). Built with `bun install -g @oh-my-pi/pi-coding-agent@19.3.0` into an empty
# BUN_INSTALL holding Bun 1.4.4's linux-x64-baseline binary (no AVX2 needed; omp's natives pick their own variant),
# then `tar -czf <file> bin install/global` from BUN_INSTALL (the download cache left out)
BUNDLE_URL = "https://huggingface.co/datasets/harness-hub/agent-bundles/resolve/main/omp-19.3.0-bun-1.4.4-linux-x64.tar.gz"
BUNDLE_SHA256 = "baf39dfb079255ff9c0c2a75e1ad3940f7d4511c6e758a93c0a245ced620c69c"
INSTALL_BUNDLE = (
    "set -euo pipefail; "
    'case "$(uname -m)" in x86_64|amd64) ;; *) echo "omp bundle: x64 only" >&2; exit 4 ;; esac; '
    '[ -f /etc/alpine-release ] && { echo "omp bundle: glibc only" >&2; exit 4; }; '
    'mkdir -p "$BUN_INSTALL"; f="$BUN_INSTALL/omp-bundle.tar.gz"; '
    # curl retries 429s and 5xx on its own
    'curl -fsSL --retry 5 --retry-delay 3 -o "$f" "{url}"; '
    'if command -v sha256sum >/dev/null; then h="$(sha256sum "$f" | cut -d" " -f1)"; '
    'else h="$(python3 -c \'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())\' "$f")"; fi; '
    '[ "$h" = "{sha256}" ] || { echo "omp bundle: sha256 $h" >&2; rm -f "$f"; exit 5; }; '
    'tar -xzf "$f" -C "$BUN_INSTALL"; rm "$f"; omp --version'
)


def build_models_yml(
    base_url: str, api_key: str, model: str, max_tokens: int | None
) -> str:
    # Text only: an image in a tool result would make vLLM refuse the call (see the docstring)
    entry: dict[str, Any] = {"id": model, "input": ["text"]}
    if max_tokens:
        # omp's default for an unknown model is lower; the proxy still clamps to --max-output-tokens
        entry["maxTokens"] = max_tokens
    return json.dumps(
        {
            "providers": {
                PROVIDER: {
                    "baseUrl": f"{base_url}/v1",
                    "api": "openai-completions",
                    "apiKey": api_key,
                    "compat": {
                        # Leave the effort to vLLM's default chat-template kwargs (see the docstring)
                        "supportsReasoningEffort": False,
                        # Send each turn's reasoning back. omp does so only for a base URL it recognizes as a local
                        # server (loopback, private address); behind the proxy's public tunnel it drops it, and every
                        # turn after one that thought forks the capture (see the docstring)
                        "replayReasoningContent": True,
                    },
                    "models": [entry],
                }
            }
        },
        indent=2,
    )


DEFAULT_MAX_TOKENS = (
    32768  # per call; the capture proxy still clamps to its --max-output-tokens
)


def intercept_kwargs(base_url: str, session: str, model: str) -> dict[str, Any]:
    """The seam's `AgentConfig.kwargs`: the route, plus the tool set and output limit set where the server runs."""
    return {
        "intercept_config": {
            "base_url": base_url,
            "api_key": session,
            "model": model,
            "tools": os.environ.get("OPENENV_OMP_TOOLS") or DEFAULT_TOOLS,
            "max_tokens": int(
                os.environ.get("OPENENV_OMP_MAX_TOKENS") or DEFAULT_MAX_TOKENS
            ),
        }
    }


class InterceptOhMyPi(Pi):
    """`Pi` running `omp` against the capture proxy. Settings arrive as `intercept_config`, as for `InterceptPi`."""

    SYSTEM_PACKAGES = {
        **Pi.SYSTEM_PACKAGES,
        "unzip": PackageSpec.standard("unzip"),
    }  # only the last resort
    _OUTPUT_FILENAME = "omp.txt"

    def __init__(
        self, *args: Any, intercept_config: dict[str, Any] | None = None, **kwargs: Any
    ):
        self._intercept_config = intercept_config or {}
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "oh-my-pi"

    def get_version_command(self) -> str | None:
        return PATH_PREFIX + "omp --version"

    async def install(self, environment: BaseEnvironment) -> None:
        version = self._version or OMP_VERSION
        try:
            # Already in the image (as pi, opencode and hermes in the harness images): nothing to install
            await self.exec_as_agent(environment, command=self.get_version_command())
            return
        except RuntimeError:
            pass  # Harbor raises on a failed command: install
        await self.ensure_system_dependencies(
            environment, ("curl",)
        )  # a no-op when curl is there, as in the images
        if version == OMP_VERSION:
            bundle = INSTALL_BUNDLE.replace("{url}", BUNDLE_URL).replace(
                "{sha256}", BUNDLE_SHA256
            )
            try:
                await self.exec_as_agent(environment, command=PATH_PREFIX + bundle)
                return
            except RuntimeError as exc:
                # Another platform, or the download failed: install from GitHub and npm as before
                self.logger.warning(
                    f"oh-my-pi bundle not used, installing from npm: {exc}"
                )
                await self.exec_as_agent(
                    environment,
                    command=PATH_PREFIX
                    + 'rm -rf "$BUN_INSTALL/bin/omp" "$BUN_INSTALL/install/global"',
                )
        install_bun = PATH_PREFIX + INSTALL_BUN.replace("{version}", BUN_VERSION)
        try:
            await self.exec_as_agent(environment, command=install_bun)
        except RuntimeError:
            # No extractor in the image (or a failed download, which this retry also covers): unzip, then once more
            await self.ensure_system_dependencies(environment, ("unzip",))
            await self.exec_as_agent(environment, command=install_bun)
        await self.exec_as_agent(
            environment,
            command=PATH_PREFIX
            + f"bun install -g {OMP_PACKAGE}@{version} && omp --version",
        )

    async def setup(self, environment: BaseEnvironment) -> None:
        # Pi's setup: the install above, then (patch_harbor_netlock) the network lock. Nothing below needs the network
        await super().setup(environment)
        config = self._intercept_config
        if not (
            config.get("base_url") and config.get("api_key") and config.get("model")
        ):
            # As InterceptPi: never run against a default provider with the session id as its key
            raise ValueError(
                "InterceptOhMyPi requires intercept_config with base_url, api_key, model"
            )
        models = build_models_yml(
            config["base_url"],
            config["api_key"],
            config["model"],
            config.get("max_tokens"),
        )
        await self.exec_as_agent(
            environment,
            command=(
                PATH_PREFIX
                + 'mkdir -p "$D" && chmod 700 "$D" && '
                + f"printf '%s' {shlex.quote(models)} > \"$D/models.yml\" && "
                + f"printf '%s' {shlex.quote(json.dumps(SETTINGS))} > \"$D/overlay.yml\" && "
                + 'chmod 600 "$D/models.yml"'
            ),
        )

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        # Pi's run builds a `pi` command line; this one is omp's. The session folder stays pi's (see the docstring)
        instruction = self.render_instruction(instruction)
        config = self._intercept_config
        tools = config.get("tools") or DEFAULT_TOOLS
        self._session_usage_start = (
            await self._session_positions(environment) if self._resume else {}
        )
        output_path = self.environment_logs_dir / self._OUTPUT_FILENAME
        session_dir = shlex.quote(
            str(self.environment_logs_dir / self._SESSIONS_DIRECTORY)
        )
        await self.exec_as_agent(
            environment,
            command=(
                PATH_PREFIX
                + f"mkdir -p {session_dir} && "
                + 'PI_CODING_AGENT_DIR="$D" omp --print --mode json '
                + f"--session-dir {session_dir} "
                + ("--continue " if self._resume else "")
                + f"--provider {PROVIDER} --model {shlex.quote(config['model'])} "
                + f"--no-tools --tools {shlex.quote(tools)} {FLAGS} "
                + '--config "$D/overlay.yml" '
                + f"{shlex.quote(instruction)} "
                # As Harbor's pi: streaming deltas are dropped from the log
                + '2>&1 </dev/null | grep -v \'"type":"message_update"\' '
                + f"| stdbuf -oL tee {shlex.quote(str(output_path))}"
            ),
        )
