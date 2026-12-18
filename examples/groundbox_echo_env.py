#!/usr/bin/env python3
"""Hello-world example running the Echo environment on Groundbox.

Starts the echo-env server in a Groundbox sandbox from its Hugging Face Space
image via ``GroundboxProvider``, then talks to it through ``EchoEnv`` over the
sandbox's HTTPS preview URL (https/wss). The sandbox is deleted at the
end.

Usage:
    pip install "openenv[groundbox]"
    openenv groundbox login  (one-time; or set GROUNDBOX_API_KEY)
    PYTHONPATH=src:envs uv run python examples/groundbox_echo_env.py
"""

import logging

from echo_env import EchoEnv
from openenv.core.containers.runtime.groundbox_provider import GroundboxProvider
from openenv.core.env_server.mcp_types import CallToolAction

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    provider = GroundboxProvider(image="registry.hf.space/openenv-echo-env:latest")
    logger.info(
        "Starting Groundbox sandbox (the first start from an image is slower)..."
    )
    base_url = provider.start_container()
    try:
        provider.wait_for_ready(base_url)
        logger.info("Server ready in sandbox %s.", provider.sandbox_id)
        with EchoEnv(base_url=base_url).sync() as env:
            env.reset()
            result = env.step(
                CallToolAction(
                    tool_name="echo_message", arguments={"message": "Hello, World!"}
                )
            )
            logger.info("echo_message -> %s", result.observation)
    finally:
        provider.stop_container()
        logger.info("Sandbox deleted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
