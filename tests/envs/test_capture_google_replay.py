# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json

import pytest
from openenv.core.harness.capture.detection import APIType
from openenv.core.harness.capture.dialects.google import GoogleTransformer
from openenv.core.harness.capture.sse import replay, response_to_chunk


@pytest.mark.asyncio
async def test_google_replay_finishes_only_on_the_tool_event():
    model = GoogleTransformer()
    message = {
        "reasoning_content": "Check the row count.",
        "content": "Looking it up.",
        "tool_calls": [
            {
                "id": "call1",
                "type": "function",
                "function": {"name": "count", "arguments": '{"table":"results"}'},
            },
        ],
    }
    reply = {"choices": [{"message": message, "finish_reason": "tool_calls"}]}
    reply["usage"] = {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}
    events = [
        json.loads(line.removeprefix("data: "))
        async for frame in replay(APIType.GOOGLE, model, reply, {})
        for line in frame.splitlines()
        if line.startswith("data: ")
    ]
    candidates = [event["candidates"][0] for event in events]
    assert [c.get("finishReason") for c in candidates] == [None, "STOP"]
    assert "usageMetadata" not in events[0]
    assert events[-1]["usageMetadata"]["totalTokenCount"] == 15
    parts = [part for c in candidates for part in c["content"]["parts"]]
    buffered = model.transform_response(reply, {})
    assert parts == buffered["candidates"][0]["content"]["parts"]
    assert events[-1]["functionCalls"] == buffered["functionCalls"]


@pytest.mark.parametrize(
    "details",
    [{"prompt_tokens_details": {"cached_tokens": 12}}, {"cached_tokens": 12}, {}],
)
def test_google_stream_usage_matches_buffered_reply(details):
    model = GoogleTransformer()
    reply = {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 2,
            "total_tokens": 22,
            **details,
        },
    }
    chunk = response_to_chunk(reply)
    usage = model.transform_response(reply, {})["usageMetadata"]
    assert usage.get("cachedContentTokenCount") == (12 if details else None)
    [event] = model.create_stream_state({}).process_chunk(chunk)
    assert event["usageMetadata"] == usage
    assert model.transform_stream_chunk(chunk, {})["usageMetadata"] == usage


def test_google_replay_keeps_split_tool_arguments_until_the_final_event():
    state = GoogleTransformer().create_stream_state({})
    first = {
        "tool_calls": [
            {
                "index": 0,
                "id": "call1",
                "function": {"name": "count", "arguments": '{"n":'},
            }
        ]
    }
    assert state.process_chunk({"choices": [{"delta": first}]}) == []
    last = {
        "content": "Counting.",
        "tool_calls": [{"index": 0, "function": {"arguments": "3}"}}],
    }
    [text] = state.process_chunk(
        {"choices": [{"delta": last, "finish_reason": "tool_calls"}]}
    )
    assert "finishReason" not in text["candidates"][0]
    [tools] = state.finalize()
    assert tools["candidates"][0]["finishReason"] == "STOP"
    assert tools["functionCalls"][0]["args"] == {"n": 3}
    assert state.finalize() == []
