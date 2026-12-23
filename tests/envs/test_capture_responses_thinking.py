# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How a Responses request's `reasoning` maps to `enable_thinking`, and the deployment override."""

from __future__ import annotations

import pytest
from openenv.core.harness.capture.dialects.openai_responses import (
    OpenAIResponsesTransformer,
)


def _thinking(reasoning=None):
    body = {"model": "m", "input": "hi"}
    if reasoning is not None:
        body["reasoning"] = reasoning
    result = OpenAIResponsesTransformer().transform_request(body)
    return (result.get("chat_template_kwargs") or {}).get("enable_thinking")


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    monkeypatch.delenv("OPENENV_CAPTURE_RESPONSES_THINKING", raising=False)


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [
        (None, None),
        ({"effort": "high"}, True),
        ({"effort": "none"}, None),
        ({"enabled": False}, None),
        ({"enabled": False, "effort": "medium"}, None),
        ({"enabled": True}, True),
    ],
)
def test_request_decides_by_default(reasoning, expected):
    assert _thinking(reasoning) is expected


@pytest.mark.parametrize(
    ("value", "reasoning", "expected"),
    [
        ("off", {"effort": "high"}, False),
        ("off", None, False),
        ("on", None, True),
        ("on", {"effort": "none"}, True),
        ("", {"effort": "high"}, True),
    ],
)
def test_deployment_override(monkeypatch, value, reasoning, expected):
    monkeypatch.setenv("OPENENV_CAPTURE_RESPONSES_THINKING", value)
    assert _thinking(reasoning) is expected
