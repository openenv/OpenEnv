# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Websearch Env Environment Implementation.

A web search environment that uses the google search API (via Serper API) to search the web.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

# Support both in-repo and standalone imports
try:
    from ..models import WebSearchAction, WebSearchObservation
except ImportError:
    from models import WebSearchAction, WebSearchObservation

from .web_search_tool import WebSearchTool

logger = logging.getLogger(__name__)


class WebSearchEnvironment(Environment):
    """
    A web search environment that uses the google search API (via Serper API) to search the web.

    This environment is designed for testing the HTTP server infrastructure.
    It maintains minimal state and simply returns the search results.

    Example:
        >>> env = WebSearchEnvironment()
        >>> obs = env.reset()
        >>> print(obs.web_contents)  # []
        >>>
        >>> obs = env.step(WebSearchAction(query="What is the capital of France?"))
        >>> print(obs.web_contents)  # [WebContent(title="Capital of France", content="The capital of France is Paris", url="https://en.wikipedia.org/wiki/Paris")]
    """

    def __init__(self):
        """Initialize the searchr1_env environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count = 0

        # Serper is the default provider; WEBSEARCH_PROVIDER=keenable opts into Keenable.
        provider = (os.environ.get("WEBSEARCH_PROVIDER") or "serper").strip().lower()
        key_name = "KEENABLE_API_KEY" if provider == "keenable" else "SERPER_API_KEY"
        api_key = os.environ.get(key_name)

        # Log API key status for debugging (without exposing the full key)
        if api_key:
            logger.info(f"{key_name} found (ends with: {api_key[-3:]}...)")
        else:
            logger.warning(f"{key_name} not found in environment variables!")
            logger.warning(
                f"Please set {key_name} in Hugging Face Spaces secrets or as an environment variable"
            )

        self._web_search_tool = WebSearchTool(
            api_key=api_key,
            top_k=5,
            timeout=60,
            snippet_only=False,
            proxy=None,
            provider=provider,
        )

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> WebSearchObservation:
        """
        Reset the environment.

        Args:
            seed: Accepted for API compatibility. Web search has no random
                state, so it has no effect.
            episode_id: Optional episode identifier (generated if omitted)

        Returns:
            WebSearchObservation with empty web contents
        """
        self._state = State(episode_id=episode_id if episode_id is not None else str(uuid4()), step_count=0)
        self._reset_count += 1

        return WebSearchObservation(
            content="",
            web_contents=[],
            done=False,
            reward=0.0,
        )

    def step(self, action: WebSearchAction) -> WebSearchObservation:  # type: ignore[override]
        """
        Execute a step in the environment by echoing the message.

        Args:
            action: WebSearchAction containing the message to echo

        Returns:
            WebSearchObservation with the echoed message and its length
        """
        self._state.step_count += 1

        return self._web_search_tool.execute(action)

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state
