# SPDX-License-Identifier: BSD-3-Clause

import json

import pytest
from openenv.core.harness.capture import (
    to_trace_entries,
    to_training_trace,
    to_turn_records,
    TurnNode,
)
from openenv.core.harness.capture.export import export_session
from openenv.core.harness.capture.sessions import Session


def capture_with_finding(finding):
    session = Session(session_id="capture", purpose="train")
    session.graph.add_turn(TurnNode("first", [1], [2], [-0.5]))
    session.findings.append(finding)
    document = json.loads(json.dumps(export_session(session)))
    assert finding in document["validation"]
    return session.graph, document


def test_fatal_session_finding_keeps_the_trace_but_closes_the_training_gate():
    _, document = capture_with_finding("[FATAL] capture_ingest_failed: lost response")

    assert document["sequences"][0]["input_ids"] == [1, 2]
    assert document["sequences"][0]["loss_mask"] == [0, 1]
    assert document["trainable"] is False


@pytest.mark.parametrize(
    "convert", [to_trace_entries, to_turn_records, to_training_trace]
)
def test_fatal_session_finding_blocks_export_of_earlier_valid_tokens(convert):
    graph, document = capture_with_finding("[FATAL] sampling_policy_changed: mismatch")

    with pytest.raises(ValueError, match="fatal validation"):
        convert(graph, document)


@pytest.mark.parametrize(
    "warning",
    [
        "[WARN] no_top_logprobs: sampled only",
        "[WARN] context_budget_exhausted: upstream mentioned [FATAL]",
    ],
)
def test_warning_still_allows_training(warning):
    graph, document = capture_with_finding(warning)

    assert document["trainable"] is True
    assert to_training_trace(graph, document).turns[0].node_id == "first"
    assert to_trace_entries(graph, document)[0]["loss_mask"] == [0, 1]
    assert to_turn_records(graph, document) == [([1], [2], [-0.5])]


def test_empty_session_can_be_polled_but_is_not_a_training_trace():
    session = Session(session_id="fresh", purpose="train")
    document = export_session(session)

    assert document["trainable"] is False
    assert to_trace_entries(session.graph, document) == []
    assert to_turn_records(session.graph, document) == []
    with pytest.raises(ValueError, match="fatal validation"):
        to_training_trace(session.graph, document)


@pytest.mark.parametrize("convert", [to_trace_entries, to_turn_records])
def test_failure_on_the_first_call_is_not_a_fresh_session(convert):
    session = Session(session_id="failed", purpose="train")
    session.findings.append("[FATAL] sampling_policy_changed: mismatch")

    with pytest.raises(ValueError, match="fatal validation"):
        convert(session.graph, export_session(session))
