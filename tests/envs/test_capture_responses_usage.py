# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Responses clients read both token detail objects directly, including after SSE replay."""

import pytest
from openenv.core.harness.capture.dialects.openai_responses import (
    OpenAIResponsesTransformer,
)
from openenv.core.harness.capture.server import normalise_response
from openenv.core.harness.capture.sse import response_to_chunk


def _responses_reply(completion, stream):
    transformer = OpenAIResponsesTransformer()
    request = {"model": "test-model"}
    if stream:
        state = transformer.create_stream_state(request)
        state.process_chunk(response_to_chunk(completion), is_first=True)
        response = state.finalize()[-1]["response"]
    else:
        response = transformer.transform_response(completion, request)
    return response


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("include_usage", [False, True])
def test_responses_usage_details(stream, include_usage):
    completion = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ]
    }
    if include_usage:
        completion["usage"] = {
            "prompt_tokens": 80,
            "completion_tokens": 3,
            "total_tokens": 83,
            "prompt_tokens_details": {"cached_tokens": 24},
            "completion_tokens_details": {"reasoning_tokens": 1},
        }

    response = _responses_reply(completion, stream)
    usage = response["usage"]
    assert usage["input_tokens"] == (80 if include_usage else 0)
    assert usage["output_tokens"] == (3 if include_usage else 0)
    assert usage["total_tokens"] == (83 if include_usage else 0)
    assert usage["input_tokens_details"]["cached_tokens"] == (
        24 if include_usage else 0
    )
    assert usage["output_tokens_details"]["reasoning_tokens"] == (
        1 if include_usage else 0
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "details, expected",
    [
        ({}, 2),
        ({"completion_tokens_details": None}, 2),
        ({"completion_tokens_details": {"audio_tokens": 1}}, 2),
        ({"completion_tokens_details": {"reasoning_tokens": None}}, 2),
        ({"completion_tokens_details": {"reasoning_tokens": 0}}, 0),
        ({"completion_tokens_details": {"reasoning_tokens": 1}}, 1),
    ],
)
def test_responses_flat_reasoning_tokens(stream, details, expected):
    completion = {
        "choices": [
            {"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": 80,
            "completion_tokens": 3,
            "total_tokens": 83,
            "reasoning_tokens": 2,
            **details,
        },
    }
    normalise_response(completion)
    response = _responses_reply(completion, stream)
    assert response["usage"]["output_tokens_details"]["reasoning_tokens"] == expected
    assert response["usage"]["total_tokens"] == 83


def test_responses_usage_across_partial_chunks():
    state = OpenAIResponsesTransformer().create_stream_state({"model": "test-model"})
    state.process_chunk(
        {"usage": {"prompt_tokens": 80, "prompt_tokens_details": {"cached_tokens": 24}}}
    )
    state.process_chunk({"usage": {"completion_tokens": 3, "total_tokens": 83}})
    usage = state.finalize()[-1]["response"]["usage"]
    assert usage["input_tokens"] == 80
    assert usage["input_tokens_details"]["cached_tokens"] == 24
    assert usage["output_tokens_details"]["reasoning_tokens"] == 0
