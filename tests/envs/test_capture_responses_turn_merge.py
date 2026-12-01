# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A past Responses turn of text plus tool calls becomes one assistant message, as generated."""

from __future__ import annotations

import pytest
from openenv.core.harness.capture.dialects.openai_responses import (
    OpenAIResponsesTransformer,
)


def _messages(items):
    return OpenAIResponsesTransformer().transform_request(
        {"model": "m", "input": items}
    )["messages"]


def _user(text):
    return {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    }


def _assistant(text):
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def _call(call_id, command="ls"):
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": "terminal",
        "arguments": f'{{"command": "{command}"}}',
    }


def _output(call_id):
    return {"type": "function_call_output", "call_id": call_id, "output": "ok"}


def _reasoning(text):
    return {"type": "reasoning", "summary": [{"type": "summary_text", "text": text}]}


def test_text_and_tool_calls_of_one_turn_become_one_message():
    messages = _messages(
        [
            _user("fix the bug"),
            _assistant("Now let me look at the files:"),
            _call("c1"),
            _call("c2", "pwd"),
            _output("c1"),
            _output("c2"),
        ]
    )
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool"]
    turn = messages[1]
    assert turn["content"] == "Now let me look at the files:"
    assert [c["id"] for c in turn["tool_calls"]] == ["c1", "c2"]


def test_reasoning_stays_on_the_merged_turn():
    messages = _messages(
        [
            _user("fix the bug"),
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "check the files first"}],
            },
            _assistant("Let me look:"),
            _call("c1"),
            _output("c1"),
        ]
    )
    turn = next(m for m in messages if m["role"] == "assistant")
    assert turn["content"] == "Let me look:"
    assert turn["tool_calls"][0]["id"] == "c1"
    assert "check the files first" in turn.get("reasoning_content", "")
    assert sum(m["role"] == "assistant" for m in messages) == 1


@pytest.mark.parametrize(
    ("items", "reasoning"),
    [
        # A message item without `type` takes no reasoning, so it lands on the tool-call message.
        (
            [_reasoning("R1"), {"role": "assistant", "content": "Let me look:"}],
            "R1",
        ),
        ([_assistant("Let me look:"), _reasoning("R1")], "R1"),
        ([_reasoning("R1"), _assistant("Let me look:"), _reasoning("R2")], "R1\nR2"),
    ],
)
def test_reasoning_of_either_message_is_kept(items, reasoning):
    messages = _messages([_user("fix the bug"), *items, _call("c1"), _output("c1")])
    assert [m["role"] for m in messages] == ["user", "assistant", "tool"]
    turn = messages[1]
    assert turn["content"] == "Let me look:"
    assert turn["tool_calls"][0]["id"] == "c1"
    assert turn["reasoning_content"] == reasoning


def test_tool_only_and_text_only_turns_are_unchanged():
    messages = _messages(
        [
            _user("fix the bug"),
            _call("c1"),
            _output("c1"),
            _assistant("Done."),
            _user("thanks"),
        ]
    )
    assert [m["role"] for m in messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert messages[1]["tool_calls"][0]["id"] == "c1"
    assert not messages[1].get("content")
    assert messages[3]["content"] == "Done."
    assert not messages[3].get("tool_calls")
