#!/usr/bin/env python3
"""Hello-world example running the Echo environment on BlinkVM.

Builds a BlinkVM template from the echo-env Dockerfile (first run only), boots
the server inside a BlinkVM sandbox via ``BlinkVMProvider``, then talks to it
through ``EchoEnv``.

Usage:
    pip install "openenv[blinkvm]"
    export BLINK_SANDBOX_API_KEY=...  (an API key from https://blinkvm.dev)
    PYTHONPATH=src:envs uv run python examples/blinkvm_echo_env.py
"""

import asyncio
import logging

from echo_env import EchoEnv
from openenv.core.containers.runtime.blinkvm_provider import BlinkVMProvider

logger = logging.getLogger(__name__)


async def _interact(base_url: str) -> None:
    """Run the async WebSocket interaction against the running sandbox."""
    async with EchoEnv(base_url=base_url) as env:
        await env.reset()

        tools = await env.list_tools()
        logger.info("Available tools: %s", [t.name for t in tools])

        echoed = await env.call_tool("echo_message", message="Hello, World!")
        logger.info("echo_message -> %s", echoed)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    image = BlinkVMProvider.image_from_dockerfile("envs/echo_env/server/Dockerfile")

    with BlinkVMProvider(timeout=600) as provider:
        logger.info("Starting BlinkVM sandbox (building template on first run)...")
        base_url = provider.start_container(image)
        logger.info("Sandbox up - waiting for server...")
        provider.wait_for_ready(base_url, timeout_s=180)
        logger.info("Server ready.")
        asyncio.run(_interact(base_url))
        logger.info("Stopping sandbox...")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
