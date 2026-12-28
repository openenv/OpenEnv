# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Masking an auxiliary call out of a sequence that also contains real agent turns.

Auxiliary detection is per node while demotion used to be per sequence, so a sequence mixing an aux
call with genuine agent turns stayed `agent` in full and shipped the aux call as a training turn
credited with the task's reward. Masking the aux node's sampled span is the fix — and getting the span
arithmetic wrong makes the function silently do nothing, which is what happened first: an offset was
advanced as if each turn were only prompt-plus-sampled, so from the second turn on it zeroed
already-masked context and left the real completion tokens at 1.

The middle turn is the load-bearing case. Masking the FIRST turn works under either arithmetic.
"""

from __future__ import annotations

import pytest

graph_mod = pytest.importorskip("openenv.core.harness.capture.graph")
export_mod = pytest.importorskip("openenv.core.harness.capture.export")
rollout_mod = pytest.importorskip("openenv.harbor.rollout")


def chain(lengths, *, context=1):
    """A linear agent chain with `context` interstitial tokens between turns."""
    graph = graph_mod.RolloutGraph()
    prompt = [1, 2, 3]
    for index, n_sampled in enumerate(lengths):
        sampled = list(range(100 + index * 50, 100 + index * 50 + n_sampled))
        graph.add_turn(
            graph_mod.TurnNode(
                node_id=f"n{index}",
                prompt_ids=list(prompt),
                sampled_ids=sampled,
                sampled_logprobs=[-0.1] * n_sampled,
                n_tools=1,
            )
        )
        prompt = prompt + sampled + [900 + index] * context
    return graph


def document(graph):
    class Session:
        session_id = "s"
        metadata: dict = {}
        findings: list = []

    session = Session()
    session.graph = graph
    return export_mod.export_session(session, include_messages=True)


def span(doc, node_id):
    node = next(t for t in doc["turns"] if t["node_id"] == node_id)
    return node["n_prompt"], node["n_prompt"] + node["n_sampled"]


@pytest.mark.parametrize("aux_index", [0, 1, 2])
def test_the_aux_span_is_zeroed_wherever_it_sits(aux_index):
    """Parametrised across positions because only the non-first cases catch the offset bug."""
    graph = chain([4, 5, 6])
    doc = document(graph)
    sequence = doc["sequences"][0]
    before = sum(sequence["loss_mask"])
    aux = f"n{aux_index}"
    start, end = span(doc, aux)

    rollout_mod._mask_out_nodes(doc, sequence, {aux})

    assert all(m == 0 for m in sequence["loss_mask"][start:end]), (
        f"the aux node's sampled span {start}:{end} must be fully masked"
    )
    expected_removed = [4, 5, 6][aux_index]
    assert sum(sequence["loss_mask"]) == before - expected_removed, (
        "exactly the aux node's tokens should stop being targets"
    )
    assert sequence["n_trainable"] == sum(sequence["loss_mask"])


def test_the_other_turns_keep_every_target():
    graph = chain([4, 5, 6])
    doc = document(graph)
    sequence = doc["sequences"][0]
    rollout_mod._mask_out_nodes(doc, sequence, {"n1"})
    for node_id, length in (("n0", 4), ("n2", 6)):
        start, end = span(doc, node_id)
        assert sum(sequence["loss_mask"][start:end]) == length, (
            f"{node_id} lost targets it should have kept"
        )


def test_masking_every_node_leaves_nothing_trainable():
    graph = chain([3, 3])
    doc = document(graph)
    sequence = doc["sequences"][0]
    rollout_mod._mask_out_nodes(doc, sequence, {"n0", "n1"})
    assert sum(sequence["loss_mask"]) == 0
    assert sequence["n_trainable"] == 0
    assert sequence["trainable"] is False


def test_wider_interstitial_context_does_not_shift_the_span():
    """The offset bug scaled with the amount of context between turns, so vary it."""
    graph = chain([4, 5], context=7)
    doc = document(graph)
    sequence = doc["sequences"][0]
    start, end = span(doc, "n1")
    rollout_mod._mask_out_nodes(doc, sequence, {"n1"})
    assert all(m == 0 for m in sequence["loss_mask"][start:end])
    assert sum(sequence["loss_mask"]) == 4


@pytest.mark.parametrize("shape", ["mixed", "only_aux_targets", "separate", "rejected"])
def test_training_summary_after_auxiliary_reconciliation(shape, tmp_path, monkeypatch):
    """ATIF accounts for the four-token call. The five-token call is auxiliary."""
    import asyncio
    from types import SimpleNamespace

    from openenv.core.harness.capture.sessions import SessionRegistry

    trial_module = pytest.importorskip("harbor.trial.trial")
    if shape == "separate":
        graph = chain([4])
        graph.add_turn(
            graph_mod.TurnNode(
                node_id="n1",
                prompt_ids=[7, 8],
                sampled_ids=[50] * 5,
                sampled_logprobs=[-0.1] * 5,
                n_tools=1,
            )
        )
    else:
        graph = chain([4, 5])
    if shape == "only_aux_targets":
        # A turn without logprobs is context only, even before masking.
        graph.get("n0").sampled_logprobs = None
    if shape in ("mixed", "only_aux_targets"):
        for node_id, reply in (("n0", "Done"), ("n1", "Session title")):
            node = graph.get(node_id)
            node.request_messages = [{"role": "user", "content": "Task"}]
            node.response_message = {"role": "assistant", "content": reply}
    doc = document(graph)
    assert doc["trainable"]
    if shape == "rejected":
        # The rollout can fail validation even when a row has targets.
        doc["trainable"] = False
    trace = {
        "schema_version": "1.0",
        "agent": {"name": "opencode"},
        "steps": [{"source": "agent", "metrics": {"completion_tokens": 4}}],
    }

    class Trial:
        @classmethod
        async def create(cls, config):
            return cls()

        async def run(self):
            return SimpleNamespace(
                verifier_result=SimpleNamespace(rewards={"reward": 1.0})
            )

    monkeypatch.setattr(trial_module, "Trial", Trial)
    monkeypatch.setattr(rollout_mod, "build_trial_config", lambda **kw: None)
    monkeypatch.setattr(rollout_mod, "export_session", lambda *a, **kw: doc)
    monkeypatch.setattr(rollout_mod, "_trial_dir", lambda *a: tmp_path)
    monkeypatch.setattr(rollout_mod, "load_trace", lambda path: (trace, "atif"))
    result = asyncio.run(
        rollout_mod.run_rollout(
            task_dir=tmp_path,
            harness="opencode",
            sandbox="e2b",
            registry=SessionRegistry(),
            intercept_url="http://127.0.0.1:9",
            model="m",
            trials_dir=tmp_path,
        )
    )

    assert result.atif == "match"
    assert result.reward == 1.0
    has_targets = shape != "only_aux_targets"
    trainable = has_targets and shape != "rejected"
    assert result.n_trainable_tokens == (4 if has_targets else 0)
    assert result.ok is trainable
    assert doc["trainable"] is trainable
    assert doc["stats"]["n_trainable_sequences"] == int(has_targets)
    assert doc["stats"]["n_trainable_tokens"] == result.n_trainable_tokens
    if shape in ("mixed", "only_aux_targets"):
        from openenv.harbor.sft import export_sft

        # Text export accepts genuine replies without logprobs, but must
        # never credit an auxiliary call with the task's reward.
        rows, _ = export_sft([result], min_reward=1.0)
        assert len(rows) == 1
        assert rows[0]["messages"][-1]["content"] == "Done"
        assert [turn.role for turn in result.turns] == ["agent", "auxiliary"]
    if shape == "separate":
        aux = next(row for row in doc["sequences"] if row["role"] == "auxiliary")
        assert not aux["trainable"]
