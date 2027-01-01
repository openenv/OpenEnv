> Agents: page URLs you remember may be outdated. Fetch https://openenv.github.io/OpenEnv/v1.2.1/llms.txt to find the right page first, and add `.md` to a page's path (before any `#`) to get Markdown instead of HTML.

# Container Images

OpenEnv publishes prebuilt Docker images for its base image and for a set of environments. They live on the Hugging Face Container Registry, next to the environment Spaces in the [`openenv`](https://huggingface.co/openenv) organization, and are mirrored from GitHub Container Registry with the same digests.

| Registry | Image name | Browse |
|----------|------------|--------|
| Hugging Face (default) | `cr.hf.co/openenv/openenv-<name>` | `https://huggingface.co/containers/openenv/openenv-<name>` |
| GitHub | `ghcr.io/openenv/openenv-<name>` | [github.com/orgs/openenv/packages](https://github.com/orgs/openenv/packages) |

## Available images

- `openenv-base`: the base image every environment Dockerfile builds on.
- Environments: `openenv-echo-env`, `openenv-chat-env`, `openenv-coding-env`, `openenv-sumo-rl-env`, `openenv-atari-env`, `openenv-git-env`, `openenv-connect4_env`, `openenv-chess-env`, `openenv-tbench2-env`, `openenv-textarena-env`, `openenv-browsergym-env`, `openenv-snake-env`, `openenv-unity-env`, `openenv-openapp-env`, `openenv-maze-env`, `openenv-openspiel-env`.

Every environment deployed as a Space also has the image that the Space built, at `registry.hf.space/openenv-<env-name>:latest`. Use it for environments that are not in the list above.

## Tags

| Tag | Points to |
|-----|-----------|
| `latest` | The last build from `main`. |
| `X.Y.Z` | The build from the `vX.Y.Z` release tag, starting with 1.2.1. |
| `sha-<short>` | A build from one `main` commit. GitHub Container Registry only. |

Pin a version tag when you need a reproducible image. The Hugging Face registry deletes images that no tag points to, so a digest copied from `latest` stops working after the next build.

A version tag means the image was built from that release's source. Most environment images install the `openenv` version pinned in their own `uv.lock`, which can be older than the release.

## Run an image

Public images pull without logging in:

```bash
docker run -d -p 8000:8000 cr.hf.co/openenv/openenv-echo-env:latest
```

or let the client start the container:

```python
from echo_env import EchoEnv

with EchoEnv.from_docker_image("cr.hf.co/openenv/openenv-echo-env:latest").sync() as env:
    result = env.reset()
```

These images serve on port `8000`. An image built by a Space serves on the Space's `app_port`, which is also `8000` for the `openenv` Spaces.

Anonymous pulls count against the Hub rate limits for your IP address. If you start many containers at once, for example on a training cluster behind one address, log in with your Hugging Face username and a read token so pulls count against your account:

```bash
docker login cr.hf.co -u <your-username>
```

## Build on the base image

Environment Dockerfiles build on the base image through a build argument:

```dockerfile
ARG BASE_IMAGE=cr.hf.co/openenv/openenv-base:latest
FROM ${BASE_IMAGE}
```

Pass `--build-arg BASE_IMAGE=cr.hf.co/openenv/openenv-base:<version>` to build on a release, or `openenv push --base-image <image>` when deploying to a Space.
