#!/usr/bin/env python3
"""Hello-world example running the Echo environment on Platinum.

Boots the published echo-env image in a Platinum sandbox (a Cloud Hypervisor
microVM) via ``PlatinumProvider``, then talks to it through ``EchoEnv`` over the
sandbox's HTTPS preview URL (wss://).

Usage:
    PYTHONPATH=src:envs uv run python examples/platinum_echo_env.py

Requires:
    pip install openenv[platinum]
    PT_TOKEN: a Platinum API key.

Optional environment variables:
    OPENENV_IMAGE   image pinned to a tag or digest
                    (default: ghcr.io/openenv/openenv-echo-env:sha-568032f)
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "envs"))

from echo_env import CallToolAction, EchoEnv
from openenv.core.containers.runtime.platinum_provider import PlatinumProvider

IMAGE = "ghcr.io/openenv/openenv-echo-env:sha-568032f"

logger = logging.getLogger(__name__)


async def _interact(base_url: str) -> None:
    """Reset the episode and call the Echo tools.

    Args:
        base_url (`str`):
            Preview URL returned by ``start_container``.
    """
    async with EchoEnv(base_url=base_url) as env:
        await env.reset()

        tools = await env.list_tools()
        logger.info("Available tools: %s", [t.name for t in tools])

        result = await env.step(
            CallToolAction(
                tool_name="echo_message", arguments={"message": "Hello, World!"}
            )
        )
        logger.info("step(echo_message) -> %s", result.observation.result)

        with_length = await env.call_tool("echo_with_length", message="Hello, World!")
        logger.info("echo_with_length -> %s", with_length)


async def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not os.environ.get("PT_TOKEN"):
        raise SystemExit("Set PT_TOKEN to create the sandbox.")

    image = os.environ.get("OPENENV_IMAGE", IMAGE)
    provider = PlatinumProvider(image=image)

    # The first start from an image builds a Platinum template from it, which
    # can take minutes; later starts reuse the cached template.
    logger.info("Starting Platinum sandbox from %s...", image)
    base_url = await asyncio.to_thread(provider.start_container)
    try:
        await asyncio.to_thread(provider.wait_for_ready, base_url)
        logger.info("Server ready.")
        await _interact(base_url)
    finally:
        logger.info("Deleting sandbox...")
        await asyncio.to_thread(provider.stop_container)

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
