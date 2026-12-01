"""DeepSeek Harness (`dsh`, MIT, a developer preview) as a Harbor agent behind OpenEnv's capture proxy.

Harbor 0.24 has no adapter for it. This is the harness-leaderboard's (joelniklaus/harness-leaderboard,
`hlb/harbor_ext/agents.py:HFDeepSeekHarness`) with the route pointed at the capture proxy instead of the board's meter, so
a rollout here runs the harness the board ranks:

- the same package and pin (npm `@deepseek-ai/dsh` 0.2.2-rc.1, every release a prerelease), on Node 24 through nvm;
- the same command, `dsh headless --patch <profile patch> --json --permission-mode danger-full-access -- <task>` (no
  sandbox, no approvals, as every harness runs), with a fresh `DSH_HOME` per trial;
- the same three-entry profile patch: the route model as a custom `openai-completions` provider of its pi-ai adapter
  (the model's context window and longest reply, the run's effort, the system prompt as role `system`), that model as
  the agent's default, and its web search off (it needs a DeepSeek platform key the sandbox does not hold).

What differs from the board: the provider's base URL is the capture proxy and its key the capture session; the input is
text only (vLLM serves the language model alone); the model's limits are the run's (`--max-model-len`,
`--max-output-tokens`), not the model's own.

The `deepseek-harness` seam (`seams.py`) points its `import_path` here. The run's effort and limits come from
`OPENENV_DSH_EFFORT`, `OPENENV_DSH_CONTEXT_WINDOW` and `OPENENV_DSH_MAX_TOKENS` where the server runs (see
`intercept_kwargs`); web fetch is off in training.
"""

import json
import os
import shlex
from typing import Any

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


DSH_PACKAGE = "@deepseek-ai/dsh"
DSH_VERSION = "0.2.2-rc.1"  # the board's pin, npm's `latest`
DSH_NODE = 24  # dsh needs Node >= 24.9
DSH_HOME = "/tmp/dsh-home"  # its profiles, sessions and storages; the sandbox is fresh per trial
DSH_PATCH = "/tmp/dsh-patch.yml"
DSH_PROVIDER = "openenv"
DSH_KEY_ENV = "OPENENV_DSH_API_KEY"  # the route's key, a variable of our own (the provider config names it)
DSH_EFFORTS = (
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)  # each level sent as itself (reasoningEfforts)
# dsh has no `none` level: its `off`, declared with a value, sends that value, Inkling's thinking-off effort
DSH_OFF = "none"
DSH_EVENTS = "dsh-events.jsonl"
NVM = '. "$HOME/.nvm/nvm.sh" --no-use && nvm use {node} >/dev/null'.format(
    node=DSH_NODE
)
# A prebuilt bundle of Node 24 with dsh installed (npm's default: no install scripts, as `npm install -g` in a sandbox), on
# the Hub: one download per sandbox from its CDN instead of nvm's script (GitHub), Node (nodejs.org) and dsh's packages
# (npm) in every one of the ~100 sandboxes a training run starts every few minutes. Checked by sha256; any failure
# (download, checksum, a non-x86_64 image) falls back to the nvm install.
DSH_BUNDLE_URL = (
    "https://huggingface.co/datasets/harness-hub/agent-bundles/resolve/main/"
    "dsh-0.2.2-rc.1-node24.23.0-linux-x64.tar.gz"
)
DSH_BUNDLE_SHA256 = "aef978f982a9fddedec11fffe7341ee50505a65b43584448680c692d625c7f99"
DSH_BUNDLE_DIR = "$HOME/.dsh-node"
# dsh on the PATH: the bundle's when installed, else nvm's Node
ACTIVATE = f'if [ -x "{DSH_BUNDLE_DIR}/bin/dsh" ]; then export PATH="{DSH_BUNDLE_DIR}/bin:$PATH"; else {NVM}; fi'


def profile_patch(
    model: str,
    base_url: str,
    effort: str,
    context_window: int,
    max_tokens: int,
    web_fetch: bool = True,
) -> list[dict[str, Any]]:
    """dsh's profile patch (`dsh --patch`): the route model at the capture proxy, as the agent's default, web search off
    (and web fetch too with `web_fetch=False`, as training runs it: safeagents blocks most fetches, which zeroes the reward)."""
    entry = {
        "id": model,
        "contextWindow": context_window,
        "maxTokens": max_tokens,
        "reasoningEfforts": {"off": DSH_OFF, **{e: e for e in DSH_EFFORTS}},
        "input": ["text"],
    }
    route = {
        "apiKeyEnv": DSH_KEY_ENV,
        "api": "openai-completions",
        "baseURL": f"{base_url.rstrip('/')}/v1",
        "reasoning": "off" if effort == DSH_OFF else effort,
        # With reasoning on, pi-ai sends the system prompt as role `developer`, which chat templates do not all take
        "compat": {"supportsDeveloperRole": False},
        "models": [entry],
    }
    return [
        {"id": "llm-pi-ai", "config": {"providers": {DSH_PROVIDER: route}}},
        {
            "id": "agent-default-model",
            "config": {"provider": DSH_PROVIDER, "model": model},
        },
        {
            "id": "tool-web",
            "config": {"search": False, "fetch": web_fetch, "searchTimeoutMs": 60000},
        },
    ]


# The run's settings when the server's environment does not give them: dsh's own default effort, and limits that
# fit a 64k-token served context. The capture proxy still clamps each reply to its --max-output-tokens
DEFAULT_EFFORT = "high"
DEFAULT_CONTEXT_WINDOW = 65536
DEFAULT_MAX_TOKENS = 32768


def intercept_kwargs(base_url: str, session: str, model: str) -> dict[str, Any]:
    """The seam's `AgentConfig.kwargs`: the route, plus the effort and limits set where the server runs."""
    return {
        "intercept_config": {
            "base_url": base_url,
            "api_key": session,
            "model": model,
            "effort": os.environ.get("OPENENV_DSH_EFFORT") or DEFAULT_EFFORT,
            "context_window": int(
                os.environ.get("OPENENV_DSH_CONTEXT_WINDOW") or DEFAULT_CONTEXT_WINDOW
            ),
            "max_tokens": int(
                os.environ.get("OPENENV_DSH_MAX_TOKENS") or DEFAULT_MAX_TOKENS
            ),
        }
    }


class InterceptDeepSeekHarness(BaseInstalledAgent):
    """DeepSeek Harness in its headless profile, routed to the capture proxy.

    The route arrives through `AgentConfig.kwargs` as `intercept_config` (`base_url`, `api_key` the capture session,
    `model`, `effort`, `context_window`, `max_tokens`, and optionally `web_fetch`, default on as on the board), as
    `InterceptPi` receives its own.
    """

    def __init__(
        self, *args: Any, intercept_config: dict[str, Any] | None = None, **kwargs: Any
    ):
        self._intercept_config = intercept_config or {}
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "deepseek-harness"

    def get_version_command(self) -> str | None:
        return f"{ACTIVATE} && dsh --version"

    def parse_version(self, stdout: str) -> str:
        return stdout.strip().splitlines()[-1].strip()

    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(environment, ("curl",))
        nvm_install = (
            "curl -fsSL -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash && "
            f'. "$HOME/.nvm/nvm.sh" && nvm install {DSH_NODE} && '
            f"npm install -g {DSH_PACKAGE}@{self._version or DSH_VERSION} && dsh --version"
        )
        # The bundle holds the pinned version only
        use_bundle = int((self._version or DSH_VERSION) == DSH_VERSION)
        archive = "$HOME/.dsh-bundle.tar.gz"
        bundle_install = (
            f'if [ {use_bundle} = 1 ] && [ "$(uname -m)" = x86_64 ] && command -v sha256sum >/dev/null; then '
            f'if curl -fsSL --retry 5 --retry-delay 3 -o "{archive}" "{DSH_BUNDLE_URL}" '
            f'&& echo "{DSH_BUNDLE_SHA256}  {archive}" | sha256sum -c - >/dev/null '
            f'&& mkdir -p "{DSH_BUNDLE_DIR}" && tar -xzf "{archive}" -C "{DSH_BUNDLE_DIR}" '
            f'&& PATH="{DSH_BUNDLE_DIR}/bin:$PATH" dsh --version; then bundled=1; fi; '
            f'rm -f "{archive}"; fi; '
            f'if [ "$bundled" = 1 ]; then echo "dsh: installed from the bundle"; '
            f'else rm -rf "{DSH_BUNDLE_DIR}"; echo "dsh: bundle unavailable, installing with nvm"; {nvm_install}; fi'
        )
        await self.exec_as_agent(
            environment,
            command="set -euo pipefail; bundled=0; " + bundle_install,
            env={"NVM_NODEJS_ORG_MIRROR": "https://nodejs.org/dist"},
        )

    def _patch(self) -> list[dict[str, Any]]:
        config = self._intercept_config
        missing = [
            k
            for k in (
                "base_url",
                "api_key",
                "model",
                "effort",
                "context_window",
                "max_tokens",
            )
            if not config.get(k)
        ]
        if missing:
            # Refuse rather than run against DeepSeek's own API with a session id as the key
            raise ValueError(
                f"InterceptDeepSeekHarness needs intercept_config with {missing}"
            )
        return profile_patch(
            config["model"],
            config["base_url"],
            config["effort"],
            int(config["context_window"]),
            int(config["max_tokens"]),
            web_fetch=config.get("web_fetch", True),
        )

    @with_prompt_template
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        # JSON is valid YAML: dsh reads the patch as YAML
        await self._upload_config_text(
            environment,
            content=json.dumps(self._patch(), indent=2),
            remote_path=DSH_PATCH,
            filename="dsh-patch.yml",
        )
        logs = self.environment_logs_dir
        try:
            await self.exec_as_agent(
                environment,
                env={DSH_KEY_ENV: self._intercept_config["api_key"]},
                command=(
                    f"{ACTIVATE} && DSH_HOME={DSH_HOME} dsh headless --patch {DSH_PATCH} --json "
                    f"--permission-mode danger-full-access -- {shlex.quote(instruction)} </dev/null "
                    f"2>{logs}/dsh-stderr.txt | stdbuf -oL tee {logs}/{DSH_EVENTS}"
                ),
            )
        except Exception as err:
            # The reason first: Harbor's message starts with the whole command (the task text), and logs cut it before
            # the command's own output (nvm's errors) and dsh's stderr, which goes to a file
            # Short: the harness cuts its warning at about 1000 characters. The last events, each cut to its start
            # (type, phase, error), say how the session ended
            detail = err.args[0] if err.args and isinstance(err.args[0], str) else ""
            tail = await environment.exec(
                command=f"tail -c 300 {logs}/dsh-stderr.txt 2>&1; echo ' | last events:'; tail -n 4 {logs}/{DSH_EVENTS} | cut -c1-140",
                timeout_sec=60,
            )
            reason = " ".join(f"dsh stderr: {tail.stdout or ''}".split())
            err.args = (f"{reason} || {detail}",)
            raise
        finally:
            # Its full session log, next to the event stream (which cuts strings at 8 KiB)
            try:
                await self.exec_as_agent(
                    environment,
                    timeout_sec=120,
                    command=f"cp -r {DSH_HOME}/sessions {logs}/dsh-sessions 2>/dev/null || true",
                )
            except Exception:  # noqa: BLE001 - a missing session log must not fail the rollout
                pass

    def populate_context_post_run(self, context: AgentContext) -> None:
        # Training and grading read the capture proxy's record, not the harness's own log
        return None
