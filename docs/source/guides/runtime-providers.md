# Runtime Providers

A client connects to an environment server that is already running, or starts
one through a runtime provider.

## Connecting to a server

`AutoEnv.from_env` covers the common cases:

```python
from openenv import AutoEnv

# A Hugging Face Space (installs the environment's client package after asking)
env = AutoEnv.from_env("openenv/echo_env")

# A server you already run
env = AutoEnv.from_env("echo", base_url="http://your-server:8000")

# A local Docker container, started for you
env = AutoEnv.from_env("coding", docker_image="coding-env:latest", wait_timeout=60.0)
```

Pass `trust_remote_code=True` (or set `OPENENV_TRUST_REMOTE_CODE`) to install a
Hub environment's client without the prompt, or `skip_install=True` to connect
with a `GenericEnvClient` and install nothing. [Auto-Discovery](auto-discovery)
lists every option, and [Async vs Sync](async-sync) covers the client modes.
A sleeping Space wakes up on the first request, so the first call can take a
while. To keep your own copy running, duplicate the Space.

A private Space needs your Hugging Face token. Construct the client directly and
pass it in `headers`, which every client sends on each connection:

```python
from echo_env import EchoEnv
from huggingface_hub import get_token

env = EchoEnv(
    base_url="https://your-name-echo-env.hf.space",
    headers={"Authorization": f"Bearer {get_token()}"},
)
```

To run the server somewhere else, such as a cloud sandbox, pick a provider below.

## Providers

A runtime provider starts an environment server and returns a `base_url` that an
`EnvClient` connects to. Container providers implement the same
`ContainerProvider` contract, so switching from local Docker to a cloud sandbox
is a one-line change.

### Available providers

| Provider | Backend | Install | Status |
|----------|---------|---------|--------|
| `LocalDockerProvider` | Local Docker daemon | core | ✅ |
| `DockerSwarmProvider` | Docker Swarm cluster | core | ✅ |
| `UVProvider` | Local process via `uv` (no container) | core | ✅ |
| `DaytonaProvider` | Daytona cloud sandboxes | `pip install openenv[daytona]` | ✅ |
| `ACASandboxProvider` | Azure Container Apps Sandboxes | `pip install openenv[aca]` | ✅ |
| `ModalProvider` | Modal sandboxes | `pip install openenv[modal]` | ✅ |
| `NovitaSandboxProvider` | Novita AI sandboxes | `pip install openenv[novita]` | ✅ |
| `HFSandboxProvider` | Hugging Face sandboxes (billed as HF Jobs) | core | ✅ |
| `Kosa8Provider` | kosa8 Cloud microVM sandboxes | `pip install openenv[kosa8]` | ✅ |
| `KubernetesProvider` | Kubernetes cluster | `pip install openenv[kubernetes]` | ✅ |

Cloud-provider SDKs are optional extras, imported lazily, so installing core
OpenEnv pulls in no cloud SDK. The core providers (`LocalDockerProvider`,
`DockerSwarmProvider`, `UVProvider`) are re-exported from the runtime package;
cloud providers are imported from their module:

```python
from openenv.core.containers.runtime import LocalDockerProvider  # core
from openenv.core.containers.runtime.daytona_provider import DaytonaProvider  # cloud
```

See the [Core API reference](../reference/core#openenv.core.containers.runtime.ContainerProvider) for each
provider's full API.

### Lifecycle

Container providers that store their source image on the provider can be owned
by the client. In this form, the client starts the provider on first connect,
waits for readiness, and stops the provider when the client closes:

```python
image = DaytonaProvider.image_from_dockerfile("envs/echo_env/server/Dockerfile")
provider = DaytonaProvider(image=image)

async with MyEnv(provider=provider) as env:
    result = await env.reset()
    ...
```

`ModalProvider`, `DaytonaProvider`, `ACASandboxProvider`, `HFSandboxProvider`
and `Kosa8Provider` support this provider-owned flow. Providers that require an explicit image at
`start_container()` time, such as `LocalDockerProvider` and
`DockerSwarmProvider`, should still be started manually and passed in with the
returned `base_url`:

```python
base_url = provider.start_container(image)
provider.wait_for_ready(base_url, timeout_s=180)
try:
    async with MyEnv(base_url=base_url, provider=provider) as env:
        result = await env.reset()
        ...
finally:
    provider.stop_container()
```

`UVProvider` is not a container provider: it runs the server as a local process
and exposes `.start()` / `.wait_for_ready()` / `.stop()` instead.

## Reusing one server for multiple sessions

After a client has connected, call `new_session()` to open another independent
environment session against the same running server:

```python
async with MyEnv(provider=provider) as env:
    first = await env.reset()
    child = await env.new_session()
    second = await child.reset()
```

Child sessions are owned by the parent client: closing the parent also closes
any children it created. You can still close a child earlier when you no longer
need it. Server capacity limits still apply, so `new_session()` can fail while
opening the child WebSocket when the server has reached `MAX_CONCURRENT_ENVS`.

## Running many environments in parallel

Scaling out (for example, many concurrent RL rollouts) is a main reason cloud
providers exist. The model is one provider and one client per environment: each
provider starts its own isolated sandbox, so they run independently. Launch them
concurrently with `asyncio.gather`, wrapping the blocking provider calls in
`asyncio.to_thread` since most cloud SDKs are synchronous:

```python
async def run_one(env_id: int, image) -> dict:
    provider = DaytonaProvider()
    base_url = await asyncio.to_thread(provider.start_container, image)
    try:
        await asyncio.to_thread(provider.wait_for_ready, base_url, 300)
        async with MyEnv(base_url=base_url, provider=provider) as env:
            result = await env.reset()
            return result.observation.metadata
    finally:
        await asyncio.to_thread(provider.stop_container)

image = DaytonaProvider.image_from_dockerfile("envs/echo_env/server/Dockerfile")
results = await asyncio.gather(*(run_one(i, image) for i in range(20)))
```

Full example: [`examples/daytona_tbench2_concurrent.py`](https://github.com/openenv/OpenEnv/blob/main/examples/daytona_tbench2_concurrent.py)
spins up N sandboxes concurrently and reports per-stage timing.

## Per-provider setup

### ACASandboxProvider

Runs the server in an Azure Container Apps Sandbox. Install with
`pip install openenv[aca]`. Requires Azure credentials (`credential=None`
falls back to `DefaultAzureCredential`).

```python
from openenv.core.containers.runtime.aca_provider import ACASandboxProvider

provider = ACASandboxProvider(
    image="disk:my-env",
    subscription_id="<subscription-id>",
    resource_group="<resource-group>",
    sandbox_group="<sandbox-group>",
    region="eastus",   # used to derive the endpoint when endpoint=None
    endpoint=None,
    credential=None,   # defaults to DefaultAzureCredential()
    sdk_kwargs={},
)
```

### DaytonaProvider

Runs the server in a Daytona cloud sandbox. Install with
`pip install openenv[daytona]`. Requires the `DAYTONA_API_KEY` environment
variable.

```python
from openenv.core.containers.runtime.daytona_provider import DaytonaProvider

image = DaytonaProvider.image_from_dockerfile("envs/echo_env/server/Dockerfile")
provider = DaytonaProvider(image=image)
```

Full examples: [`examples/daytona_tbench2_simple.py`](https://github.com/openenv/OpenEnv/blob/main/examples/daytona_tbench2_simple.py)
and [`examples/daytona_tbench2_concurrent.py`](https://github.com/openenv/OpenEnv/blob/main/examples/daytona_tbench2_concurrent.py).

### DockerSwarmProvider

Deploys the server as a service on a Docker Swarm cluster. Initializes Swarm
automatically when it is not already active.

```python
from openenv.core.containers.runtime import DockerSwarmProvider

provider = DockerSwarmProvider()
```

### HFSandboxProvider

Runs the server in a Hugging Face sandbox, when your Hugging Face account is
the only cloud account you want to use. Included in core OpenEnv. Requires a
Hugging Face token (`HF_TOKEN` or `hf auth login`) for an account or
organization that can run [Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs).
The sandbox hosts are billed as Jobs.

```python
from coding_env import CodeAction, CodingEnv
from openenv.core.containers.runtime.hf_sandbox_provider import HFSandboxProvider

provider = HFSandboxProvider(
    image="hf.co/spaces/openenv/coding_env",
    command="uvicorn coding_env.server.app:app --host 0.0.0.0 --port 8000",
)

with CodingEnv(provider=provider).sync() as env:
    env.reset()
    result = env.step(CodeAction(code="print(40 + 2)"))
    print(result.observation.stdout)
```

Each provider runs its server in a dedicated sandbox until `stop_container()`
(or the end of the `with` block), at most 24 hours. `flavor` (default
`cpu-basic`) picks the hardware, `env_vars` passes environment variables to the
server as Job secrets, and `command` starts it (default:
the env Dockerfile template's `uvicorn server.app:app` from `/app/env`). Set
`command` to the image's own CMD when it differs, as for `coding_env` above. Start
the server with the `uvicorn` CLI: the provider turns HTTP keep-alive off through
`UVICORN_TIMEOUT_KEEP_ALIVE`, which `uvicorn.run()` ignores.

Full example: [`examples/hf_sandbox_coding_env.py`](https://github.com/openenv/OpenEnv/blob/main/examples/hf_sandbox_coding_env.py).

### Kosa8Provider

Runs the server in a [kosa8 Cloud](https://kosa8.com) sandbox, a microVM with
its own kernel. Install with `pip install openenv[kosa8]`. Requires a kosa8
Cloud API key in `KOSA8_API_KEY` (or `kosa8 login`); sign-up is open at
[app.kosa8.com](https://app.kosa8.com). The key stays in the orchestrator
process and never enters the sandbox.

```python
from echo_env import EchoEnv
from openenv.core.containers.runtime.kosa8_provider import Kosa8Provider

provider = Kosa8Provider(image="ghcr.io/openenv/openenv-echo-env:latest")
base_url = provider.start_container()
provider.wait_for_ready(base_url)

# The client stops the provider, deleting the sandbox, when the block ends.
with EchoEnv(base_url=base_url, provider=provider).sync() as env:
    env.reset()
    print(env.call_tool("echo_message", message="Hello!"))
```

**Source.** `image` is an OCI registry image, which kosa8 Cloud pulls and
boots as the sandbox's root filesystem. Images built by `openenv build`, such
as the one above, and Hugging Face Space images
(`registry.hf.space/<owner>-<space>:latest`) work as they are. The image's
`CMD` is not run: the provider builds the server command from `openenv.yaml`
(`/app/env/openenv.yaml`, or the first one under `/app`), or takes `cmd=`.
Dockerfiles are not built by the provider; build and push the image first.

**Ingress.** The server port (8000 unless `port=` says otherwise) is opened as
a kosa8 preview, an `https://` URL that proxies the `/ws` WebSocket upgrade. A
preview is private by default: it needs a token header that `EnvClient` does
not send, so `start_container()` returns a loopback proxy URL
(`http://127.0.0.1:<port>`) that adds the token and forwards HTTP and
WebSocket traffic to the `https`/`wss` preview, as `HFSandboxProvider` does.
`public=True` opens a public preview and returns its `https://` URL directly;
anyone who holds that URL can drive the environment.

**Lifetime.** Each sandbox gets `ttl_s` (default one hour). kosa8 deletes the
sandbox when it runs out, and the preview token expires at the same time (at
most after seven days), so the `base_url` is valid until `stop_container()`
or the end of `ttl_s`, whichever comes first. The sandbox never auto-sleeps,
since a sleeping sandbox would drop a live `/ws` transport mid-episode.
`stop_container()`, `close()` and leaving the client's `with` block delete
the sandbox, including after a failed start. Every sandbox carries the label
`openenv=1`.

**Network and limits.** `egress=` sets the sandbox's network policy at boot,
for example `{"internet": False}` for default-deny or
`{"internet": False, "allow": ["pypi.org"]}`; left out, the organization's
policy applies. Cloud metadata endpoints (`169.254.169.254`) are not
reachable from kosa8 sandboxes. `size=` (default `1x2`: 1 vCPU, 2 GiB) caps
CPU and memory. Server output is withheld from errors unless
`surface_server_logs=True`. Other keyword arguments to `start_container()`
(such as `region` or `disk_gb`) go to `kosa8.Cloud().sandboxes.create`.

**Owner.** SDK breakage in this provider is owned by @drvt69talati
([kosa8](https://github.com/kosa8ai)).

Full example: [`examples/kosa8_echo_env.py`](https://github.com/openenv/OpenEnv/blob/main/examples/kosa8_echo_env.py).

### KubernetesProvider

Runs one environment as one Pod and one Service in an existing namespace.
Install with `pip install openenv[kubernetes]`. The returned URL is the
in-cluster Service DNS name over `http://{name}.{namespace}:{port}`, which Pod
DNS search expands under `svc.<cluster-domain>`. `ModalProvider` and
`ACASandboxProvider` still require `https://`. Use this provider from a trainer
in the same cluster; it does not create a namespace, Deployment, Ingress, or
port-forward.

```python
from openenv.core.containers.runtime.kubernetes_provider import KubernetesProvider

provider = KubernetesProvider(namespace="openenv")
base_url = provider.start_container("echo-env:latest")
provider.wait_for_ready(base_url)
provider.stop_container()
```

Full example: [`examples/kubernetes_echo_env.py`](https://github.com/openenv/OpenEnv/blob/main/examples/kubernetes_echo_env.py).

### LocalDockerProvider

Runs the server on the local Docker daemon. This is the default for
`from_docker_image`, so you rarely construct it explicitly.

```python
from openenv.core.containers.runtime import LocalDockerProvider

provider = LocalDockerProvider()
```

### ModalProvider

Runs the server in a Modal sandbox over an encrypted tunnel. Install with
`pip install openenv[modal]`. Requires a configured Modal account
(`modal setup`).

```python
from openenv.core.containers.runtime.modal_provider import ModalProvider

image = ModalProvider.image_from_dockerfile("envs/echo_env/server/Dockerfile")
provider = ModalProvider(app_name="openenv", image=image)
```

Full example: [`examples/modal_echo_env.py`](https://github.com/openenv/OpenEnv/blob/main/examples/modal_echo_env.py).

### NovitaSandboxProvider

Runs the server in a Novita AI sandbox. Install with
`pip install openenv[novita]`. Requires the `NOVITA_API_KEY` environment
variable (and optionally `NOVITA_DOMAIN` to select a region — the default is
`us-phx-1`).

```python
from openenv.core.containers.runtime.novita_provider import NovitaSandboxProvider

provider = NovitaSandboxProvider(image="ghcr.io/org/echo-env:latest")
```

A local Dockerfile works too, and builds a Novita template on first use:

```python
image = NovitaSandboxProvider.image_from_dockerfile(
    "envs/echo_env/server/Dockerfile"
)
provider = NovitaSandboxProvider(image=image)
```

Novita's template parser does not accept multi-stage build definitions, which is
the layout every in-repo environment uses, so `image_from_dockerfile` rewrites
the Dockerfile before handing it over: BuildKit `--mount` flags are stripped,
`ARG`/`--platform` in `FROM` lines are resolved, and a two-stage build whose
stages share one base image is replayed as a single stage. A Dockerfile that
does not fit those rules raises with the registry route as the alternative —
build with `openenv build`, push with `openenv push --registry`, and pass the
resulting registry reference.

Two things the provider pins that the image does not: the sandbox runs as
`root` (Novita's parser otherwise rewrites USER to a non-root `user`, which
cannot write the root-owned `/app` the server installs into), and the template's
start command is a keepalive rather than the image's `CMD`, which leaves port
8000 free for the server the provider launches itself. That launch writes a PID
file, so `wait_for_ready` can report a crashed server immediately instead of
waiting out the full timeout.

### UVProvider

Runs the server as a local process via `uv`, without a container. Useful for
developing an environment from a checkout.

```python
from openenv.core.containers.runtime import UVProvider

provider = UVProvider(project_path="path/to/env")
base_url = provider.start()
provider.wait_for_ready()
```

The server inherits your environment except variables named like credentials
(`TOKEN`, `KEY`, `SECRET` or `PASSWORD` as a part of the name, such as
`HF_TOKEN`), since some environments run model-written code in the server. Pass
a credential the environment needs with `env_vars`:

```python
provider = UVProvider(
    project_path="path/to/env",
    env_vars={"OPENAI_API_KEY": os.environ["OPENAI_API_KEY"]},
)
```

`start()` logs a warning naming the variables it didn't pass. The same
environment is used by `uv` to install the environment's dependencies, so a
private package index password (`UV_INDEX_<NAME>_PASSWORD`) also has to go in
`env_vars`.
