#!/usr/bin/env python3
"""Hello-world example running the Echo environment on kosa8 Cloud.

Boots the echo-env image in a kosa8 Cloud sandbox (a microVM) via
``Kosa8Provider``, then talks to it through ``EchoEnv``. The server port is a
private kosa8 preview; the provider returns a loopback URL that adds the
preview token and forwards HTTP and WebSocket traffic over https/wss.

Usage:
    pip install "openenv[kosa8]"
    export KOSA8_API_KEY=k8_...   (or run `kosa8 login`)
    PYTHONPATH=src:envs uv run python examples/kosa8_echo_env.py
"""

import logging

from echo_env import EchoEnv
from openenv.core.containers.runtime.kosa8_provider import Kosa8Provider

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    provider = Kosa8Provider(
        image="registry.hf.space/openenv-echo-env:latest",
        ttl_s=900,
        egress={"internet": False},
    )
    base_url = provider.start_container()
    provider.wait_for_ready(base_url, timeout_s=180)
    # The client stops the provider (deleting the sandbox) when the block ends.
    with EchoEnv(base_url=base_url, provider=provider).sync() as env:
        env.reset()
        logger.info("Tools: %s", [t.name for t in env.list_tools()])
        logger.info(
            "echo_message -> %s", env.call_tool("echo_message", message="Hello!")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
