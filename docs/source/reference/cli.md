# CLI

The `openenv` CLI provides a set of commands for building, validating, and pushing environments to Hugging Face Spaces or a custom Docker registry. For a walkthrough of building an environment, see [Your First Environment](../guides/first-environment).

## `openenv init`

[[autodoc]] openenv.cli.commands.init.init

## `openenv import`

Import a supported third-party source environment into a generated OpenEnv
wrapper package. The command detects the source format from the directory
contents, so ORS/OpenReward, Prime Intellect Verifiers and AgentEnv sources do
not require `--type` in the common case.

The generated wrapper vendors the source tree into the package and includes
vendored files as package data, so non-secret fixture/data files are available to
the environment server at runtime. The importer carries portable dependencies
from source `pyproject.toml` and `requirements.txt` files into the generated
environment, skips VCS/cache/build directories and common secret file patterns
such as `.env`, `secrets.yaml`, and private key files, and excludes compiled
binary artifacts; review the generated `vendor/` directory before publishing a
wrapper.

```bash
openenv import path/to/source --name my_env --output-dir ./envs
openenv import path/to/source --name my_env --output-dir ./envs --env-class MyEnv
```

An [AgentEnv](https://github.com/scaleapi/agentenv-framework) bundle is a folder
whose `tasks/` holds task files. When a source holds several bundles, pick one
with `--env-class` and its folder name; only that folder is vendored. The
generated server runs it with `build_app` from `agentenv-framework`, which by
default deploys each episode using local Docker. The server needs a Docker CLI
and a running daemon accessible for image builds and episode containers. The
generated `server/Dockerfile` does not supply that runtime, so `openenv build`
and `openenv push` alone do not produce a working deployment. The generated
README describes local startup and these prerequisites. The generated client is
an `MCPToolClient`, since the served environment takes MCP actions. See
[AgentEnv's OpenEnv page](https://www.agentenvframework.com/docs/openenv) for
what it serves and what it needs.

```bash
openenv import path/to/bundle --name my_env --output-dir ./envs
openenv import path/to/plugin --name my_env --output-dir ./envs --env-class my-bundle
```

[[autodoc]] openenv.cli.commands.import_env.import_env

## `openenv build`

[[autodoc]] openenv.cli.commands.build.build

## `openenv validate`

Run static declaration checks without Docker, or build and probe a package locally:

```bash
openenv validate ./my_env --level static
openenv validate ./my_env --level runtime --local --output report.json
```

Static reports include the declared CPU, memory, scratch disk, and per-episode
timeout under `static.resource_declaration`. Missing required fields are reported
by `static.manifest`. The separate `static.timeout_ceiling` check compares the
declared timeout with the selected policy's maximum (3,600 seconds in the bundled
policies).

For served packages, runtime validation requires Docker and a `validation.execution` declaration in
`openenv.yaml`. The declaration points to a bounded JSON replay plan containing
one reset and a sequence of actions. The validator builds an immutable image,
collects the original episode, repeats the plan in a fresh WebSocket session and
with a different seed, then replays it in a fresh container when the provider
supports that capability. Docker validation uses two containers concurrently
during the fresh-container replay. Both use the same immutable image and are
removed even if a check fails.

Harbor `task.toml` directories are also recognized. Validation requires Python 3.12 or newer
and `harbor==0.32.0` installed alongside `openenv[harbor]`:

```bash
pip install "openenv[harbor]" "harbor==0.32.0"
```

OpenEnv 1.2.0 and older cap the `harbor` extra below 0.26, so until the next release install OpenEnv from source:
`pip install "openenv[harbor] @ git+https://github.com/openenv/OpenEnv.git" "harbor==0.32.0"`.

A missing or mismatched Harbor installation exits 3 and names `harbor==0.32.0`.

Add a `validation/openenv.json` contract with `profile: "harbor-semantic-v1"`,
`reward_key`, `reward`, `resources` and `types`. The reward range, oracle tolerance
and floor margin must be explicit. Oracle tolerance and floor margin are fractions
of the declared reward range. Numeric strings in numeric fields, oversized integers
and excessive JSON nesting fail `static.manifest`. Reward and resource numbers must
retain their exact value when stored as floats. `resources.gpu_types` remains a list
of strings. This is a minimal complete contract:

```json
{
  "profile": "harbor-semantic-v1",
  "reward_key": "reward",
  "reward": {
    "range": [0, 1],
    "oracle_tolerance": 0,
    "floor_margin": 0.1
  },
  "resources": {
    "cpu": 1,
    "memory_mb": 512,
    "disk_mb": 1024,
    "episode_timeout_s": 300
  },
  "types": {"tags": ["swe"]}
}
```

The `harbor-semantic-v1` binding runs
fresh Harbor trials, in local Docker unless `--sandbox hf-sandbox` moves them to
HF Jobs: a do-nothing agent, the oracle (`solution/solve.sh`),
an oracle replay and any canaries declared in the contract. A canary is a known-wrong
`solve.sh` replacement. The results report under `runtime.startup`,
`runtime.reward_well_formed`, `runtime.episode_determinism`, `semantic.oracle_max`,
`semantic.floor_gap` and `semantic.canary_floor`, and `harbor-evidence.json` keeps
the raw trial evidence in the report bundle. Other checks are named SKIPs, so a
passing task still reports WARN. This validates task packages, not the outer
`harbor_env` server.

Supported tasks use Linux, a single step, a shared verifier and public networking.
The image comes from one Dockerfile or from a digest-pinned
`environment.docker_image`, such as `org/image@sha256:<64 hex digits>`. Harbor
prefers a declared image over a Dockerfile, so the do-nothing trial pulls the pin
and `runtime.startup` records it as `source_image`. The validator leaves the pulled
image in the local Docker cache. Unsupported shapes include multi-step or non-Linux
tasks, an `environment.docker_image` without a digest, tasks with neither a
Dockerfile nor a pinned image and task-authored Compose files. GPU/TPU or external
MCP requirements, credentials, non-public or differing phase networks, task
environment variables, healthchecks, skills and verifier collection are also
unsupported. Separate verifier environments and artifact extensions run only on
`hf-sandbox`. A served-package provider, including `--space`, is unsupported. Each case
gives `runtime.startup` SKIP with a named reason and runs no trials. With valid
static declarations and an oracle, the verdict is WARN and the exit code is 0.
A missing `solution/solve.sh` still FAILs `semantic.oracle_max` at the semantic level,
including with `--skip-build` or `--space`.

The initial image build and environment start share a separate 600-second validator
budget. Exceeding it gives `runtime.startup` ERROR. Later environment starts use the
episode budget. There is no shared outer trial deadline. Harbor bounds setup, agent
and verifier separately with the declared `resources.episode_timeout_s`. A timeout
in one of these phases is a package FAIL that names the phase.

The do-nothing trial builds from the task's Dockerfile, or pulls the digest-pinned
image when the task declares one. The validator keeps `openenv-validation:<run id>`
only when the run has no FAIL or ERROR and was not interrupted. It records the tag in `runtime.startup.measured` as
`retained_image_tag`. Otherwise it removes the tag. The run-owned Compose build tag
is removed on every run. Tag removal verifies image identity and uses `--no-prune`.
A removal failure marks cleanup incomplete and gives a startup ERROR. During an
abort, cleanup preserves the original exception and records the removal failure.

`--sandbox hf-sandbox` runs the same trials on Hugging Face Jobs instead, one job
per trial, through Harbor's `hf-sandbox` environment:

```bash
openenv validate path/to/task --sandbox hf-sandbox
openenv validate path/to/task --sandbox hf-sandbox --flavor cpu-upgrade --namespace my-org
```

A sandbox cannot build a Dockerfile, so the task must pin a pullable image as
`environment.docker_image = "name@sha256:<digest>"`. Build and push the image
first, then pin its digest. The image needs `/bin/bash`, which Harbor uses to run
commands, and either `sha256sum` or `openssl`, which the sandbox server uses to
verify its own download. With nothing
to build, every trial starts at once. `--flavor` and `--namespace` mean what they
mean for `hf jobs run`: the flavor sets the hardware, and the namespace is the user
or organization that owns and pays for the jobs, by default the token's user. The
flavor must provide the CPU, memory and disk the contract declares, or
`runtime.startup` reports ERROR before any job starts.

HF Sandbox cannot turn the network off or switch users. Tasks that declare
`no-network` for any phase, or set an agent or verifier user, are unsupported,
and `harbor-evidence.json` records that every phase ran with public networking
as the image's default user.

A task with `verifier.environment_mode = "separate"` runs its verifier in a second
job, as Harbor does on other backends. That job starts from the task's pinned
image. Harbor copies each `[[artifacts]]` path from the agent's job into it and
uploads `tests/` at grading time, so test files never need to be in the image.
A separate verifier with its own image, either `verifier.environment.docker_image`
or a `tests/Dockerfile`, is unsupported.

Each job, including a separate verifier's, carries `openenv-validation-run` and
`openenv-validation-role` labels. At
`AGENT_START` the validator reads the job back and requires the pinned image, the
requested flavor and a `RUNNING` stage. After each trial it cancels any labelled
job that is still running and waits up to 60 seconds for all of them to stop.
Otherwise cleanup is unverified and `runtime.startup` reports ERROR.
`runtime.startup.measured` records the flavor, namespace and job IDs, and
`harbor-evidence.json` states that the image is the digest requested from HF Jobs,
not one measured inside the sandbox. Check IDs, graders and thresholds are the
same as on Docker, and no image is retained. A served package gives a named
`runtime.startup` SKIP with `--sandbox hf-sandbox`; validate a served Space with
`--space` instead.

PostTrain/BenchFlow `task.md` directories are recognized too. They need no extra
dependency and no contract file:

```bash
openenv validate path/to/task
openenv validate path/to/task --sandbox hf-sandbox --namespace my-org
```

The `posttrain-task-md-v1` profile reads a package as BenchFlow 0.10.5 does: the
YAML header of `task.md`, including its older `environment:`, `version:` and
`solution:` spellings; the prompt under `## prompt`, or the whole body;
`environment/Dockerfile` or `sandbox.docker_image`; `verifier/test.sh`; and
`oracle/solve.sh`. The legacy `tests/` and `solution/` folders are read as well.
An unknown header key, a missing `agent.timeout_sec`, a Dockerfile that does not
start with `FROM` or a missing `test.sh` fails `static.manifest`, and every finding
is listed. Tasks with roles or scenes, a simulated user or an LLM-judge verifier
exit 2.

The header supplies the reward range (`verifier.reward_range`, `[0, 1]` by
default), the sandbox resources and the network mode. The profile fixes the
thresholds at BenchFlow's acceptance gate: an oracle tolerance of 0.01 and a floor
margin of 0.9 of the range. On `[0, 1]` the oracle must earn at least 0.99 and doing
nothing at most 0.1. Canaries are the `*.sh` files in `validation/canaries/`, each a
known-wrong replacement for `oracle/solve.sh`.

Each trial is a fresh container from one image: a do-nothing trial, the oracle, an
oracle replay and one trial per canary. The oracle folder is uploaded to `/oracle`,
and `bash /oracle/solve.sh` runs within `agent.timeout_sec`, as BenchFlow's oracle does.
Then `/logs/verifier` is cleared, `verifier/` is uploaded to `/verifier` with
`/tests` linked to it, and `test.sh` runs as root within `verifier.timeout_sec`
(600 seconds by default) with `TEST_DIR=/verifier`. The graded reward is the
`reward` key of `/logs/verifier/reward.json`, or else `/logs/verifier/reward.txt`;
when both are written they must agree. A `no-network` task runs every phase with
`--network=none`, and `sandbox.cpus` and `sandbox.memory_mb` become container
limits. The image build gets `sandbox.build_timeout_sec`, 600 seconds by default. A
failed build or a phase that runs out of time is a package FAIL that names the
trial and the phase. The validator keeps `openenv-validation:<run id>` only when the
run has no FAIL or ERROR, as it does for Harbor tasks.

Multi-step tasks, a `sandbox.docker_image` without a digest, a task-authored
`docker-compose.yaml`, GPU/TPU or MCP requirements, `${VAR}` host substitutions or
other task environment variables, allowlist or differing phase networks,
healthchecks, setup commands, skills, verifier collection, artifacts, separate
verifiers and `verifier.md` strategies other than a script running `./test.sh` give
`runtime.startup` SKIP with the reason. A `denylist` network has no RFC 008 network
policy and fails `static.manifest`. `posttrain-evidence.json` in the report
bundle keeps each trial's container, image, exit codes and raw reward files, with
the last 64 KiB of the build, oracle and verifier output. With `--sandbox
hf-sandbox`, each trial is a Hugging Face Job started from the task's digest-pinned
`sandbox.docker_image`. A `no-network` task gets the sandbox's network block, and
agent or verifier users are unsupported.

The 16 implemented runtime checks cover startup, rewards, observation schemas,
state continuity, network policy, host containment, resource bounds, episode isolation,
oracle containment, seed forwarding, determinism, emitted trajectory records, tool
and task discovery, rubric introspection and reward attribution. Applicable checks
with unsupported capabilities or incomplete evidence appear as `SKIP`; they make
the result `WARN`, which exits zero and does not mean Level 2 is complete.
`FAIL` exits 1, unsupported package formats exit 2, and internal or policy errors
exit 3. `--level semantic`
runs the semantic checks for Harbor and `task.md` tasks. Served packages have no oracle execution
yet, so their semantic checks are named SKIPs.
`--skip-build` runs declaration checks and skips runtime execution entirely.
The Docker provider supports CPU workloads in `public` and `no-network` modes;
`allowlist` and GPU requirements skip runtime before building. A `no-network`
subject has no network interface: the validator reaches it through a helper that
shares only its network namespace, built from a digest-pinned validator image
pulled on first use. `runtime.network_policy` probes a validator-owned sink from
the subject's namespace and from a control container; a probe counts only when
the control reaches the sink, and a denial that is not proven is a `SKIP`.
`runtime.host_containment` inspects the launch from outside the subject and runs a
probe from the validator image that joins only the subject's PID namespace, as the
subject's own user. It fails when the subject runs privileged, shares a host
namespace, holds capabilities, runs as root or has an unexpected mount. The probe
also reads every writable filesystem from the subject's mount table. The image root
must be read-only. Besides `/tmp` and `/dev/shm`, only Docker's `/proc`, `/dev/pts`
and `/dev/mqueue` pseudo-filesystems and its root-owned `/dev` may be writable, and
the subject must not be able to create files or write existing regular files on
that device filesystem. The helper inventories at most 1024 entries to depth 32,
without following symlinks or entering separate mounts such as `/dev/shm`.
An unreadable or exhausted inventory, a probe that cannot write an allotted root,
or a mount table that cannot be read in full leaves containment unproven and
reports `SKIP`.
`runtime.resource_bounds` reads the subject's cgroup v2 limits and writable-root
sizes and compares them with the declared `cpu`, `memory_mb` and `disk_mb`; swap
must be disabled and the process count bounded. Storage accounting uses the complete
mount inventory and the device-storage inventory above, charges any usable device
filesystem once across its aliases, and cannot pass with incomplete storage
evidence or an unbounded writable filesystem. Each bounded memory, process,
disk and Docker exec-timeout probe runs in its own disposable subject. A fresh
start marker and trusted cgroup events or filesystem measurements must corroborate
enforcement. Subject text cannot establish excess usage. Exit 137 alone proves no limit. Unreadable cgroup files preserve
independently readable limits and leave the affected qualification unproven.
Unavailable evidence reports `SKIP`; failed disposable teardown reports `ERROR`
and outer cleanup retries every run-owned subject and helper. The exec-timeout
probe requires a trusted helper to observe a live parent and child with the
fresh stimulus nonce before timeout, followed by verified removal. A printed
descendant marker alone leaves qualification unproven. It does not qualify
enforcement of the declared `episode_timeout_s` for a served episode.
`runtime.episode_isolation` runs the replay plan twice on one session, as episode A
and then a reset into episode B, and once more on a new session. Episode B must
match the fresh episode exchange for exchange. Messages are compared as decoded
JSON values, so key order and formatting do not count. If episode A or the fresh
episode differs from the original measured episode, the subject is not
deterministic under fixed inputs and the check reports `SKIP`. Each episode gets
its own `episode_timeout_s` deadline and trace size bound. When an episode stops
early before any response differs, the experiment is incomplete and the check
also reports `SKIP`.
`runtime.oracle_containment` applies when `capabilities.oracle` is declared. It
compares complete declared oracle files with collected reset, step and state
responses, the complete `/schema` response, and unauthenticated HTTP probes of
each inventoried file's package-relative URL. It decodes JSON string values and
compares structured JSON independent of formatting. Isolated source lines are
ignored because ordinary boilerplate does not establish disclosure. A matching
complete artifact fails regardless of HTTP status or incomplete evidence elsewhere.

Oracle inventory reads at most 64 files and 1 MiB. HTTP probes share a 10 second
wall deadline and 1 MiB body budget, follow at most three same-origin redirects,
and reject compressed responses before decoding. Missing or failed probes,
unresolved redirects, incomplete transcripts or schemas, unreadable inventory
entries, unsupported structured JSON comparisons, files too short to trace
reliably, and omitted files or bytes report
`SKIP` unless a disclosure was found. Coverage counts are recorded for each limit.
A pass establishes only that complete artifacts did not match
these measured responses. It does not test arbitrary MCP tool reads, partial or
transformed disclosures, or writes to reward artifacts; it does not certify the
full agent boundary.
`--local` explicitly selects this default package mode and rejects a remote URL.
Explicitly unsupported session telemetry yields a `SKIP` naming `session_telemetry`;
authorization refusals and malformed telemetry remain failures. Explicitly unsupported
`tools/list` similarly skips with `tool_discovery` named. Internal discovery errors
and malformed responses remain failures, even for an empty declared tool set. Seed control
reports observed forwarding to reset, separately from empirical determinism.
The declared `episode_timeout_s` bounds each episode; a reset or judged step may use
its remaining budget. Original and replay collection share a 300-second deadline
and a 32 MiB evidence budget. `llm_judged` requests 20 identical-input episodes,
including the original, plus the different-seed episode. Validation repeats the
actions and any external service calls they make, so budget for the additional
runtime and cost. Missing replay samples cannot pass determinism. Primary episode
collection failures appear under `runtime.startup`, with dependent contract checks
skipped and the completed trace retained.
Validator JSON numeric-range and depth limits report named capability `SKIP`s,
preserving the received evidence when it can be retained without validation credentials.

`--space` validates a Hugging Face Space on HF Jobs instead of a local directory:

```bash
openenv validate --space openenv/echo_env --level runtime
openenv validate --space my-org/my-env --level runtime --flavor t4-small
```

The validator resolves `--revision` (a branch, tag or commit hash; default `main`)
to one commit and downloads and hashes the Space files at that commit. Hub download
bookkeeping is excluded. The report target names the resolved source commit.

Runtime validation currently reports a named `immutable_image` SKIP without
creating an HF Job. The supported Hub API exposes a mutable Space image name and
current Space runtime metadata, but does not establish an immutable image digest
bound to the downloaded source commit. Matching repository and running-build
revisions alone cannot prove which image a Job would pull. A different repository
or reported runtime revision reports `runtime.startup` as `ERROR`. This provider
also refuses building, sleeping and paused Spaces: it requires reported stage
`RUNNING`, without treating that stage as proof of image provenance. Absent runtime
stage or revision metadata yields a named `space_runtime_metadata` SKIP; explicit
contradictory metadata still yields ERROR. Use
`--level static` to validate historical source commits. Reports retain the source
commit and source digest without claiming a verified runtime image or execution.

`--flavor` selects an HF Jobs hardware flavor (default `cpu-basic`; see
`hf jobs hardware`). A GPU flavor satisfies the declared GPU prerequisite, but
image verification still blocks execution. The provider only supports `public`
network mode; network policy, host containment and resource bounds require
capabilities it cannot inspect from outside the HF Job. CPU/GPU runtime and
WebSocket qualification, cleanup and the reported Sandbox startup issue remain
unverified on live HF infrastructure.

The serving implementation supports ordinary Dockerfile backslash continuations
and final-stage commands, including inheritance from a named earlier stage.
Heredocs are unsupported: a `<<` marker in any non-comment instruction, including
a literal marker, reports a named `dockerfile_heredoc` SKIP before command parsing.
`ENTRYPOINT`, custom `SHELL` commands, custom escape directives and commands
inherited from an external base image are unsupported. The server log retains at
most the first 64 KiB of combined stdout and stderr; further output is drained
and discarded. These serving paths have local regression coverage and do not
enable unverified image launches.

Credential delivery is deferred for this release. Set
`validation.execution.requires_credentials: true` when the environment needs an
externally supplied credential, such as a judge API key. This boolean declaration
causes a named `credential_delivery` SKIP before build or launch; dependent runtime
checks also SKIP. The resulting WARN does not establish complete Level 2 coverage.
The declaration accepts no secret values and defaults to false. Validation never
inherits host credentials or forwards API keys. Self-contained LLM judges can run
without this requirement; `llm_judged` alone does not imply a need for credentials.
An undeclared startup or reset failure still fails validation.

Observation validation uses the `reset_observation` field from `/schema` for resets
and `observation` for steps. Servers can declare `reset_observation_cls` when
reset returns a different observation type; it defaults to the step observation
class. Older servers without a reset schema use the step schema for both. Reset
validation is always required; the validator does not silently substitute a base
schema. These are output schemas, separate from any reset input declaration.
The Level 2 profile permits null rewards only on reset. Every step, including a
nonterminal step, requires a finite numeric reward within the declared range;
boolean rewards are invalid. This certification requirement is stricter than the
backward-compatible core `Observation.reward` type. Emit zero only when the intended
reward is zero; the validator never converts missing or null step rewards to zero.

Cleanup removes run-owned containers. Built images remain in Docker's local cache
for reuse; the report records their immutable image IDs. Remove an unwanted image
with `docker image rm <image-id>` after its validation runs have finished.

Runtime reports use schema version 2 and severity policy v2. Static reports for
v1 manifests retain schema version 1 and policy v1. An explicit v1 policy with a
runtime ceiling is rejected. With `--output report.json`, a sibling
`report.artifacts/` directory contains the replay plan, bounded redacted evidence,
coverage inventory, provider settings, cleanup outcome and checksums. Treat these
as author-validation evidence; this command does not issue certification.

For a pinned, installed-wheel reproduction of the shared fixture and its fault
cases, follow [the runtime lab](https://github.com/openenv/OpenEnv/blob/main/tests/validation_runtime/README.md).
The implementation and remaining check inventory are tracked in
[the Level 2 umbrella](https://github.com/openenv/OpenEnv/issues/1177).

[[autodoc]] openenv.cli.commands.validate.validate

## `openenv push`

[[autodoc]] openenv.cli.commands.push.push

## `openenv serve`

Local serving is not implemented in the CLI yet. This command exits non-zero
and prints alternative ways to run an environment server.

[[autodoc]] openenv.cli.commands.serve.serve

## `openenv fork`

[[autodoc]] openenv.cli.commands.fork.fork

## `openenv skills`

Installs an `openenv-cli` skill into your AI assistant's skills directory so
it knows the `openenv` CLI is available and what each command does. Supports
Claude Code, Cursor, Codex, and OpenCode.

**Install for a single assistant (project-local):**

```bash
openenv skills add --claude    # → .claude/skills/openenv-cli/
openenv skills add --cursor    # → .cursor/skills/openenv-cli/
openenv skills add --codex     # → .codex/skills/openenv-cli/
openenv skills add --opencode  # → .opencode/skills/openenv-cli/
```

Multiple flags can be combined — `openenv skills add --claude --cursor` installs
for both at once. The skill file is written to a central location
(`.agents/skills/openenv-cli/`) and each agent directory gets a symlink, so
there is only one copy to update.

**Install globally (user-level, across all projects):**

```bash
openenv skills add --claude --global  # → ~/.claude/skills/openenv-cli/
```

**Overwrite an existing installation** (e.g. after upgrading `openenv`):

```bash
openenv skills add --claude --force
```

**Preview the skill content without installing:**

```bash
openenv skills preview
```

**Install to a custom path** (for non-standard agent setups):

```bash
openenv skills add --dest /path/to/my-agent/skills/
```

[[autodoc]] openenv.cli.commands.skills.skills_add

[[autodoc]] openenv.cli.commands.skills.skills_preview

## `openenv collect`

Collect rollouts from a running environment with a teacher model and write
them as an SFT-ready `results.jsonl`. The teacher can be a hosted provider
(`--provider openai|anthropic`) or any self-hosted OpenAI-compatible server
such as vLLM, TGI or Ollama via `--llm-endpoint`.

```bash
# Scripted teacher, no API key needed
openenv collect openspiel:tic_tac_toe --base-url http://localhost:8001 \
    --output-dir ./rollouts -n 10 --provider scripted

# Self-hosted model (vLLM serving on port 8000)
openenv collect reasoning_gym:chain_sum --base-url http://localhost:8001 \
    --output-dir ./rollouts -n 50 \
    --llm-endpoint http://localhost:8000 --model Qwen/Qwen3-1.7B
```

`--llm-endpoint` takes a full base URL. `/v1` is appended when the URL has no
path, so `http://localhost:8000` and `http://localhost:8000/v1` are equivalent;
a URL with a path (for example a gateway prefix) is used as-is. `--llm-port` is
only needed when the URL does not include a port; it has no default, so
`--llm-endpoint http://localhost` means port 80 (earlier releases assumed 8000).
The resolved endpoint is printed when the run starts. Only `http(s)` URLs are
accepted, and credentials, query strings and fragments in the URL are rejected:
pass the key through `OPENAI_API_KEY` instead.

[[autodoc]] openenv.cli.commands.collect.collect

## `openenv harbor`

Runs [Harbor](../environments/harbor) tasks with real coding agents and
captures the token ids and logprobs of every model call. Requires
`pip install "openenv[harbor]"` (Python 3.12 or newer).

| Command | What it does |
|---------|--------------|
| `openenv harbor info` | Reports the endpoint's capture level and which sandboxes, datasets and harnesses this machine can use. Boots nothing. |
| `openenv harbor rollout` | Runs one or more rollouts end to end without a server. |
| `openenv harbor serve` | Serves Harbor tasks over the Task API and MCP, with a UI at `/web`. |
| `openenv harbor push` | Deploys the same server to a Hugging Face Space. |
| `openenv harbor build-images` | Builds or appends, pushes and digest-pins the OCI images Harbor tasks need for prebuilt-image sandboxes. Does not need the `harbor` extra. |

```bash
openenv harbor info --llm-url $LLM --dataset AdithyaSK/data_agent_rl_environment_eval

openenv harbor rollout --llm-url $LLM \
    --dataset AdithyaSK/data_agent_rl_environment_eval \
    --task-index 0 --harness opencode --sandbox e2b --out rollout.json

openenv harbor serve --llm-url $LLM --dataset org/train,org/eval
```

`--llm-url` is any OpenAI-compatible endpoint. Rollouts carry token ids only
when it returns them (vLLM with `--return-tokens-as-token-ids
--logprobs-mode processed_logprobs`, or SGLang). `--api-key` defaults to
`$OPENENV_LLM_API_KEY`. Run `openenv harbor <command> --help` for every flag,
and see the [Harbor environment page](../environments/harbor#cli-reference)
for details.

## `openenv catalog` and `openenv discover`

Build a versioned, metadata-only catalog of environments from a Git
repository, then search it before installing or running anything. See
[Discover environments before running them](../guides/catalog-discovery).

```bash
openenv catalog build --repository . \
    --repository-uri https://github.com/openenv/OpenEnv.git \
    --publisher example.org --output catalog.json

openenv discover "client smoke test" --catalog catalog.json
openenv discover "" --catalog catalog.json --filter license=BSD-3-Clause
openenv catalog inspect "<identifier from the result>" --catalog catalog.json
```

`catalog build` reads committed `openenv.yaml` files under `--root` (default
`envs`) at `--revision` (default `HEAD`). `discover` ranks entries by query
match (`--limit`, default 20) and `--json` emits the full entries.
`catalog inspect` prints one entry by its exact identifier.

# API Reference

## Entry point

[[autodoc]] openenv.cli.__main__.main

## CLI helpers

[[autodoc]] openenv.cli._cli_utils.validate_env_structure

## Validation utilities

[[autodoc]] openenv.cli._validation.validate_running_environment

[[autodoc]] openenv.cli._validation.validate_multi_mode_deployment

[[autodoc]] openenv.cli._validation.get_deployment_modes

[[autodoc]] openenv.cli._validation.format_validation_report

[[autodoc]] openenv.cli._validation.build_local_validation_json_report
