# SPDX-License-Identifier: BSD-3-Clause

import json

import pytest
from openenv.harbor.sft import export_sft


def rollout(calls):
    return {
        "rollout_type": "eval",
        "turns": [
            {
                "turn": 1,
                "request_messages": [
                    {"role": "user", "content": "Count the rows."},
                    {"role": "assistant", "tool_calls": calls},
                    {"role": "tool", "tool_call_id": "c1", "content": "42"},
                ],
                "text": "42 rows.",
            }
        ],
    }


@pytest.mark.parametrize(
    "calls",
    [
        [None],
        [{"function": None}],
        [{"function": {"arguments": "{}"}}],
        [{"function": {"name": "count", "arguments": "null"}}],
        [{"function": {"name": "count", "arguments": None}}],
        {"function": {"name": "count", "arguments": "{}"}},
        42,
        0,
        {},
        [{"name": "  ", "arguments": "{}"}],
    ],
)
def test_malformed_history_skips_only_its_own_sft_row(calls):
    good = rollout(
        [{"id": "c1", "function": {"name": "count", "arguments": '{"limit":null}'}}]
    )
    batch = json.loads(json.dumps([rollout(calls), good]))

    rows, stats = export_sft(batch)

    assert (stats.rollouts, stats.malformed_tool_call, stats.rows) == (2, 1, 1)
    (call,) = rows[0]["messages"][1]["tool_calls"]
    assert call["id"] == "c1"
    assert call["function"] == {"name": "count", "arguments": {"limit": None}}


@pytest.mark.parametrize("arguments", ["null", None])
@pytest.mark.parametrize(
    "valid", [{"name": "count"}, {"name": "count", "arguments": ""}]
)
def test_flat_reply_rejects_null_but_keeps_a_no_argument_call(arguments, valid):
    bad, good = rollout([]), rollout([])
    bad["turns"][0]["tool_calls"] = [{"name": "count", "arguments": arguments}]
    good["turns"][0]["tool_calls"] = [valid]

    rows, stats = export_sft([bad, good])

    assert (stats.malformed_tool_call, stats.rows) == (1, 1)
    (call,) = rows[0]["messages"][-1]["tool_calls"]
    assert call["function"] == {"name": "count", "arguments": {}}
