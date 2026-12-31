# SPDX-License-Identifier: BSD-3-Clause

"""The sampler's top-k logprobs, recorded by the capture proxy when a session asks for them.

Score centering subtracts each sampled token's expected score under the sampler, so it needs the
sampler's most likely tokens and their logprobs at every sampled position. A session that asks for
them sends `top_logprobs` upstream, asks for token ids rather than text, and records one dict per
sampled token. A session that does not ask leaves the request as it was.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from openenv.core.harness.capture import to_training_trace
from openenv.core.harness.capture.export import export_session
from openenv.core.harness.capture.server import create_app
from openenv.harbor.models import turns_from_document

MODEL = "test-model"
SAMPLED = [11, 12]


def _app(
    *,
    by_id: bool = True,
    top_logprob: float | None = None,
    last_candidates=None,
    logprob_payload=None,
):
    """The capture app in front of a mocked vLLM chat route, and the bodies sent to it.

    The engine names tokens `token_id:<id>` when the request sets `return_tokens_as_token_ids` and
    `by_id` is on. Otherwise it returns token text, like an engine that ignores the parameter.
    """
    app = create_app(llm_url="http://engine.invalid", model=MODEL)
    sent: list[dict[str, Any]] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)

        def name(token_id: int) -> str:
            if by_id and body.get("return_tokens_as_token_ids"):
                return f"token_id:{token_id}"
            return f"word{token_id}"

        content = [
            {
                "token": name(token_id),
                "logprob": -0.5,
                # vLLM lists the sampled token first, then the most likely others.
                "top_logprobs": [
                    {
                        "token": name(token_id + rank),
                        "logprob": -0.5 - rank if top_logprob is None else top_logprob,
                    }
                    for rank in range(body.get("top_logprobs") or 0)
                ],
            }
            for token_id in SAMPLED
        ]
        if last_candidates is not None:
            content[-1]["top_logprobs"] = last_candidates
        return httpx.Response(
            200,
            json={
                "id": "reply",
                "model": MODEL,
                "prompt_token_ids": [1, 2, 3],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "token_ids": SAMPLED,
                        "logprobs": logprob_payload
                        if logprob_payload is not None
                        else {"content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": len(SAMPLED)},
            },
        )

    app.state.inference._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="http://engine.invalid"
    )
    return app, sent


def _run(app, session_payload: dict[str, Any], **chat: Any):
    """Create a session, make one chat call through the proxy, and return the session."""
    with TestClient(app) as client:
        created = client.post("/sessions", json=session_payload)
        assert created.status_code == 200, created.text
        session_info = created.json()
        if session_payload.get("top_logprobs"):
            assert session_info["top_logprobs"] == session_payload["top_logprobs"]
        else:
            assert "top_logprobs" not in session_info
        session_id = session_info["session_id"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {session_id}"},
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                **chat,
            },
        )
        assert response.status_code == 200, response.text
    return app.state.registry.get(session_id)


@pytest.mark.parametrize("harness_top, sent_top", [(None, 8), (3, 8), (12, 12)])
def test_session_records_the_samplers_top_logprobs_by_token_id(harness_top, sent_top):
    app, sent = _app()
    chat = (
        {}
        if harness_top is None
        else {
            "logprobs": True,
            "top_logprobs": harness_top,
            "return_tokens_as_token_ids": True,
        }
    )
    session = _run(app, {"top_logprobs": 8}, **chat)

    # The larger of the session's and the harness's counts, asked for by token id.
    assert sent[0]["top_logprobs"] == sent_top
    assert sent[0]["return_tokens_as_token_ids"] is True

    expected = [
        {token_id + rank: -0.5 - rank for rank in range(sent_top)}
        for token_id in SAMPLED
    ]
    document = export_session(session, include_messages=True)
    trace = to_training_trace(session.graph, document)
    assert trace.turns[0].per_token_top_logps == expected
    assert turns_from_document(document)[0].per_token_top_logps == expected


def test_whole_vocabulary_request_is_preserved():
    app, sent = _app()
    _run(app, {"top_logprobs": 2}, logprobs=True, top_logprobs=-1)

    assert sent[0]["top_logprobs"] == -1


def test_harness_selected_logprob_ids_are_not_reported_as_top_tokens():
    app, sent = _app()
    session = _run(
        app, {"top_logprobs": 2}, logprobs=True, top_logprobs=1, logprob_token_ids=[11]
    )

    assert sent[0]["logprob_token_ids"] == [11]
    assert sent[0]["top_logprobs"] == 1
    assert "return_tokens_as_token_ids" not in sent[0]
    assert any("no_top_logprobs" in f for f in session.findings)
    trace = to_training_trace(session.graph, export_session(session))
    assert trace.turns[0].per_token_top_logps is None
    assert trace.turns[0].per_token_logps == [-0.5, -0.5]


def test_session_without_top_logprobs_leaves_the_request_alone():
    app, sent = _app()
    session = _run(app, {})

    assert sent[0]["top_logprobs"] == 0
    assert "return_tokens_as_token_ids" not in sent[0]
    trace = to_training_trace(session.graph, export_session(session))
    assert trace.turns[0].per_token_top_logps is None
    assert trace.turns[0].per_token_logps == [-0.5, -0.5]


def test_top_logprobs_named_by_text_are_dropped_and_the_turn_stays_trainable():
    app, _ = _app(by_id=False)
    session = _run(app, {"top_logprobs": 8})

    assert any("no_top_logprobs" in finding for finding in session.findings)
    trace = to_training_trace(session.graph, export_session(session))
    assert trace.turns[0].per_token_top_logps is None
    assert trace.turns[0].per_token_logps == [-0.5, -0.5]


def test_repeated_sampled_token_stays_trainable():
    sampled = {"token": "token_id:12", "logprob": -0.5}
    other = {"token": "token_id:41", "logprob": -1.5}
    app, _ = _app(last_candidates=[sampled, other, sampled])
    session = _run(app, {"top_logprobs": 2})

    turn = to_training_trace(session.graph, export_session(session)).turns[0]
    assert turn.per_token_logps == [-0.5, -0.5]
    assert turn.per_token_top_logps[-1] == {12: -0.5, 41: -1.5}


def test_invalid_top_logprobs_are_rejected_on_ingest():
    app, _ = _app(top_logprob=0.5)
    session = _run(app, {"top_logprobs": 8})

    assert any("invalid_top_logprob" in finding for finding in session.findings)
    node = session.graph.nodes()[0]
    assert node.sampled_logprobs is None and node.sampled_top_logprobs is None


@pytest.mark.parametrize(
    "malformed",
    [
        5,
        [None],
        [{"token": "token_id:-1", "logprob": -0.5}],
        [
            {"token": "token_id:1", "logprob": -0.5},
            {"token": "token_id:1", "logprob": -1.5},
        ],
    ],
)
def test_malformed_top_logprobs_preserve_context_tokens(malformed):
    app, _ = _app(last_candidates=malformed)
    session = _run(app, {"top_logprobs": 2})

    assert any("[FATAL] invalid_top_logprob" in f for f in session.findings)
    node = session.graph.nodes()[0]
    assert node.prompt_ids == [1, 2, 3] and node.sampled_ids == SAMPLED
    assert node.sampled_logprobs is None and node.sampled_top_logprobs is None


@pytest.mark.parametrize(
    "malformed",
    [
        {"content": [{"logprob": -0.5}, None]},
        {"content": ["bad", {"logprob": -0.5}]},
        {"content": 42},
        [{"logprob": -0.5}],
    ],
)
def test_malformed_sampled_logprobs_preserve_masked_context(malformed):
    app, _ = _app(logprob_payload=malformed)
    session = _run(app, {"top_logprobs": 2})

    assert session.graph.stats()["n_turns"] == 1
    assert any("[FATAL] no_logprobs" in f for f in session.findings)
    node = session.graph.nodes()[0]
    assert node.sampled_logprobs is None and node.sampled_top_logprobs is None
    sequence = session.graph.sequence_for(node.node_id)
    assert sequence.input_ids == [1, 2, 3, *SAMPLED]
    assert sequence.loss_mask == [0] * len(sequence.input_ids)


@pytest.mark.parametrize(
    "payload",
    [
        {"top_logprobs": -1},
        {"top_logprobs": 1.5},
        {"top_logprobs": True},
        {"metadata": {"top_logprobs": 8}},
    ],
)
def test_sessions_route_rejects_an_invalid_top_logprobs(payload):
    app, _ = _app()
    with TestClient(app) as client:
        assert client.post("/sessions", json=payload).status_code == 400
