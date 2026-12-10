# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""What reaches the engine, and what must not.

Every case here produces a normal-looking response containing nothing trainable, which is the
failure this whole layer exists to prevent. None of them raise, and none of them are visible in a
rollout summary.
"""

from __future__ import annotations

import json

import httpx
import pytest

upstream = pytest.importorskip("openenv.core.harness.capture.upstream")
validate_llm = pytest.importorskip("openenv.core.harness.capture.validate_llm")
dialects = pytest.importorskip("openenv.core.harness.capture.dialects")
detection = pytest.importorskip("openenv.core.harness.capture.detection")

prepare_request = upstream.prepare_request


def chat_transformer():
    return dialects.TransformManager().get(detection.APIType.OPENAI_CHAT)


# --- capture parameters -----------------------------------------------------
def test_capture_parameters_are_forced_on():
    out = prepare_request({"messages": []})
    assert out["logprobs"] is True
    assert out["return_token_ids"] is True


@pytest.mark.parametrize(
    "given,expected",
    [({}, 0), ({"top_logprobs": None}, 0), ({"top_logprobs": 5}, 5)],
)
def test_top_logprobs_is_never_left_as_none(given, expected):
    """`setdefault` keeps an explicit `None`, and vLLM then returns no logprobs at all.

    A harness sending `"top_logprobs": null` would get a perfectly normal response whose
    `logprobs.content[]` is empty, so every turn it produced would be silently untrainable.
    """
    assert prepare_request({"messages": [], **given})["top_logprobs"] == expected


def test_prior_thinking_is_renamed_for_vllm():
    """vLLM reads a prior turn's thinking from `reasoning`; the dialects emit `reasoning_content`.

    Without the rename the earlier turn renders as an empty `<think></think>`, so the prompt differs
    from what the model actually produced and prefix matching breaks for the turn after it.
    """
    out = prepare_request(
        {"messages": [{"role": "assistant", "reasoning_content": "thought"}]}
    )
    message = out["messages"][0]
    assert message["reasoning"] == "thought"
    assert "reasoning_content" not in message


# --- the internal marker ----------------------------------------------------
def test_served_model_marker_is_read_during_transform():
    """The marker has to be on the body before the transformer runs, because that is when it reads it.

    It used to be attached afterwards, by the upstream client, so every transformer saw `None`: the
    Qwen3.5 fix below never applied and the marker travelled on to the engine unused.
    """
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    out = chat_transformer().transform_request(
        {**body, "_served_model": "Qwen/Qwen3.5-9B"}
    )
    assert out["chat_template_kwargs"]["enable_thinking"] is False


def test_without_the_marker_the_model_specific_fix_cannot_apply():
    """Pins the old behaviour, so the test above cannot pass for the wrong reason."""
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    out = chat_transformer().transform_request(dict(body))
    assert "chat_template_kwargs" not in out


def test_the_fix_is_model_specific():
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    out = chat_transformer().transform_request(
        {**body, "_served_model": "meta-llama/Llama-3-8B"}
    )
    assert "enable_thinking" not in (out.get("chat_template_kwargs") or {})


def test_the_marker_never_reaches_the_engine():
    """It is an internal field. An unknown key on the wire is at best noise and at worst a 400."""
    assert "_served_model" not in chat_transformer().transform_request(
        {"model": "m", "messages": [], "_served_model": "Qwen/Qwen3.5-9B"}
    )
    assert "_served_model" not in prepare_request(
        {"messages": [], "_served_model": "leaked"}, served_model="x"
    )


# --- the caller's messages are the ones the graph stores ---------------------
def test_prepare_request_does_not_rewrite_the_callers_messages():
    """`reasoning_content` -> `reasoning` is for the engine only.

    The message dicts handed in here are the same objects the graph stores as `request_messages`.
    Renaming a field in place means the captured turn no longer records what the harness sent, so
    conversation export and any re-tokenisation downstream see the wrong shape.
    """
    message = {"role": "assistant", "content": "hi", "reasoning_content": "thinking"}
    request = {"messages": [message]}

    out = prepare_request(dict(request), served_model="m")

    assert message["reasoning_content"] == "thinking", "caller's message was mutated"
    assert "reasoning" not in message
    # The engine still gets the rename it needs.
    assert out["messages"][0]["reasoning"] == "thinking"
    assert "reasoning_content" not in out["messages"][0]


def test_messages_without_reasoning_are_passed_through_untouched():
    message = {"role": "user", "content": "go"}
    out = prepare_request({"messages": [message]})
    assert out["messages"][0] is message


# --- engine base URL --------------------------------------------------------
#
# The OpenAI SDK rule: a base with no path gets `/v1`, a base with a path is already the API root.
# `http://host:8000/v1` used to become `/v1/v1/models`; a gateway such as Gemini's
# `/v1beta/openai` used to become `/v1beta/openai/v1/chat/completions` and 404.
API_BASES = [
    ("http://localhost:8000", "http://localhost:8000/v1"),
    ("http://localhost:8000/", "http://localhost:8000/v1"),
    ("http://host:8000/v1", "http://host:8000/v1"),
    ("http://host:8000/v1/", "http://host:8000/v1"),
    ("https://router.huggingface.co/v1", "https://router.huggingface.co/v1"),
    ("https://gw.example/openai/v1", "https://gw.example/openai/v1"),
    (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "https://generativelanguage.googleapis.com/v1beta/openai",
    ),
    (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "https://generativelanguage.googleapis.com/v1beta/openai",
    ),
    ("https://api.z.ai/api/paas/v4", "https://api.z.ai/api/paas/v4"),
]


def _mock_client(client, seen):
    def respond(request):
        seen.append(str(request.url))
        if request.method == "GET":
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )

    client._client = httpx.AsyncClient(
        base_url=client.base_url, transport=httpx.MockTransport(respond)
    )


@pytest.mark.parametrize("given,api_base", API_BASES)
async def test_upstream_routes_keep_the_provider_base_path(given, api_base):
    client = upstream.InferenceClient(given, capture_level="text")
    seen: list[str] = []
    _mock_client(client, seen)
    try:
        await client.list_models()
        await client.completion({"messages": [{"role": "user", "content": "go"}]})
    finally:
        await client.aclose()
    assert seen == [f"{api_base}/models", f"{api_base}/chat/completions"]


@pytest.mark.parametrize(
    "given,expected",
    [
        ("https://api.anthropic.com", "https://api.anthropic.com/v1/messages"),
        ("https://api.anthropic.com/v1", "https://api.anthropic.com/v1/messages"),
        # Anthropic's SDK convention: the base excludes `/v1`, so a gateway path is kept and
        # `/v1/messages` goes after it.
        (
            "https://gw.example/api/anthropic",
            "https://gw.example/api/anthropic/v1/messages",
        ),
    ],
)
async def test_anthropic_route_keeps_the_anthropic_base_convention(given, expected):
    client = upstream.InferenceClient(given, provider="anthropic")
    seen: list[str] = []

    def respond(request):
        seen.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client._client = httpx.AsyncClient(
        base_url=client.base_url, transport=httpx.MockTransport(respond)
    )
    try:
        await client.completion(
            {"model": "m", "messages": [{"role": "user", "content": "go"}]}
        )
    finally:
        await client.aclose()
    assert seen == [expected]


@pytest.mark.parametrize("given,api_base", API_BASES)
def test_validate_llm_probes_keep_the_provider_base_path(monkeypatch, given, api_base):
    listed: list[str] = []
    posted: list[str] = []

    class Listing:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"data": [{"id": "m"}]}'

    def urlopen(request, timeout):
        listed.append(request.full_url)
        return Listing()

    def fake_post(url, body, timeout, api_key=None, auth_header="Authorization"):
        posted.append(url)
        return {
            "prompt_token_ids": [1, 2],
            "choices": [
                {
                    "message": {"content": "ok"},
                    "finish_reason": "stop",
                    "token_ids": [7],
                    "logprobs": {"content": [{"logprob": -0.1, "top_logprobs": []}]},
                }
            ],
        }

    monkeypatch.setattr(validate_llm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(validate_llm, "_post", fake_post)
    validate_llm.validate_llm(given, "m")
    assert listed == [f"{api_base}/models"]
    # The completion, tool and logprobs-mode probes all go to the same route.
    assert len(posted) > 1
    assert set(posted) == {f"{api_base}/chat/completions"}


# --- capture level: what a provider will actually accept --------------------
#
# Every case below was observed against a live endpoint. The `text` level exists because current
# OpenAI models answer `logprobs` with a 400, and the `tokens` level cannot be sent to them at all:
# `return_token_ids` is rejected outright, so injecting it unconditionally meant every single call
# failed rather than merely losing its token ids.
def test_tokens_level_is_the_existing_behaviour():
    out = prepare_request({"messages": []}, capture_level="tokens")
    assert out["logprobs"] is True
    assert out["return_token_ids"] is True
    assert out["top_logprobs"] == 0


def test_logprobs_level_asks_for_logprobs_but_not_token_ids():
    out = prepare_request({"messages": []}, capture_level="logprobs")
    assert out["logprobs"] is True
    assert out["top_logprobs"] == 0
    assert "return_token_ids" not in out


def test_text_level_injects_nothing():
    out = prepare_request({"messages": [], "model": "m"}, capture_level="text")
    assert out == {"messages": [], "model": "m"}


def test_text_level_strips_prior_thinking_instead_of_renaming_it():
    """`reasoning`/`reasoning_content` is a vLLM accommodation, and a non-standard message field is
    the same 400 hazard as a non-standard top-level param."""
    out = prepare_request(
        {"messages": [{"role": "assistant", "reasoning_content": "thinking"}]},
        capture_level="text",
    )
    message = out["messages"][0]
    assert "reasoning_content" not in message
    assert "reasoning" not in message


def test_text_level_still_does_not_rewrite_the_callers_messages():
    original = {"role": "assistant", "reasoning_content": "thinking"}
    messages = [original]
    prepare_request({"messages": messages}, capture_level="text")
    assert original["reasoning_content"] == "thinking", (
        "the caller's message objects are the ones the graph stores; rewriting them in place "
        "means a captured turn no longer records what the harness sent"
    )


# --- sampling knobs that bias a processed logprob -------------------------------------------------
#
# vLLM masks the top-p/top-k tail to -inf and takes the log-softmax afterwards, so under
# `--logprobs-mode processed_logprobs` a captured logprob is renormalised over the surviving set:
# `log p_full(t) - log(kept_mass)`. A trainer recomputing over the full vocabulary gets
# `log p_full(t)`, so GRPO's step-0 importance ratio lands on `kept_mass` instead of 1 — a silent,
# systematic bias that grows with how aggressive the truncation is. Penalties are worse still, since
# they reorder rather than merely shift.
#
# At the train tier these are therefore neutralised: an on-policy rollout has to sample from the
# distribution being trained. At the eval tiers they are left alone — eval should score exactly the
# configuration the harness asked for.


def test_the_train_tier_neutralises_truncation():
    body = upstream.prepare_request(
        {"model": "m", "messages": [], "top_p": 0.95, "top_k": 40, "min_p": 0.05},
        capture_level="tokens",
    )
    assert body["top_p"] == 1.0
    assert body["top_k"] == -1
    assert body["min_p"] == 0.0


def test_the_train_tier_neutralises_penalties():
    body = upstream.prepare_request(
        {
            "model": "m",
            "messages": [],
            "frequency_penalty": 0.5,
            "presence_penalty": 0.3,
            "repetition_penalty": 1.1,
        },
        capture_level="tokens",
    )
    assert body["frequency_penalty"] == 0.0
    assert body["presence_penalty"] == 0.0
    assert body["repetition_penalty"] == 1.0


def test_temperature_survives_the_train_tier():
    """Temperature scales the whole distribution without truncating it, so a processed logprob under
    it is still the sampling distribution's own — and it is the policy the trainer means to learn."""
    body = upstream.prepare_request(
        {"model": "m", "messages": [], "temperature": 0.7}, capture_level="tokens"
    )
    assert body["temperature"] == 0.7


@pytest.mark.parametrize("level", ["logprobs", "text"])
def test_the_eval_tiers_honour_what_the_harness_asked_for(level):
    body = upstream.prepare_request(
        {"model": "m", "messages": [], "top_p": 0.8, "frequency_penalty": 0.5},
        capture_level=level,
    )
    assert body["top_p"] == 0.8, (
        "an eval rollout must score the requested configuration"
    )
    assert body["frequency_penalty"] == 0.5


def test_the_callers_dict_is_not_edited():
    """The graph stores the harness's own request objects; overriding a copy is what keeps the trace
    honest about what was asked for."""
    original = {"model": "m", "messages": [], "top_p": 0.95}
    upstream.prepare_request(dict(original), capture_level="tokens")
    assert original["top_p"] == 0.95


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"top_p": 1.0, "top_k": -1, "min_p": 0.0},
        {"top_k": 0},  # 0 and -1 both mean "off", depending on engine
        {"top_p": None, "frequency_penalty": None},
        {
            "top_p": "0.9"
        },  # a string cannot be compared numerically; leave it to the engine
    ],
)
def test_nothing_is_flagged_when_nothing_truncates(body):
    assert upstream.truncating_params(body) == {}


def test_what_was_requested_is_reported_verbatim():
    found = upstream.truncating_params({"top_p": 0.95, "temperature": 0.7, "top_k": 40})
    assert found == {"top_p": 0.95, "top_k": 40}


# --- top-k log-probabilities --------------------------------------------------
SAMPLED = [5, 3, 7]
TOKEN_TEXT = {token_id: f"t{token_id}" for token_id in range(10)}
TOKEN_TEXT[3] = " é"


def _ranked(sampled):
    """vLLM lists the sampled token first, then the others by rank."""
    return [sampled] + [token_id for token_id in range(10) if token_id != sampled]


def _logprob(position, token_id):
    return -(token_id + 1) / 10 - position


def _fake_vllm(bodies, change_entry, ids_by_default):
    """A chat completion shaped like vLLM's, honouring `top_logprobs` and `return_tokens_as_token_ids`."""

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)

        def token(token_id):
            if body.get("return_tokens_as_token_ids", ids_by_default):
                return f"token_id:{token_id}"
            return TOKEN_TEXT[token_id]

        content = [
            {
                "token": token(sampled),
                "logprob": _logprob(position, sampled),
                "bytes": list(TOKEN_TEXT[sampled].encode()),
                "top_logprobs": [
                    {
                        "token": token(token_id),
                        "logprob": _logprob(position, token_id),
                        "bytes": list(token(token_id).encode()),
                    }
                    for token_id in (
                        body.get("logprob_token_ids")
                        or _ranked(sampled)[
                            : None
                            if body["top_logprobs"] == -1
                            else body["top_logprobs"]
                        ]
                    )
                ],
            }
            for position, sampled in enumerate(SAMPLED)
        ]
        if change_entry:
            change_entry(content[0])
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "m",
                "prompt_token_ids": [1, 2, 3],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "t5 ét7"},
                        "finish_reason": "stop",
                        "token_ids": SAMPLED,
                        "logprobs": {"content": content},
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 3},
            },
        )

    return respond


def _capture(top_logprobs, harness_request, change_entry=None, *, ids_by_default=False):
    from fastapi.testclient import TestClient

    server = pytest.importorskip("openenv.core.harness.capture.server")
    contract = pytest.importorskip("openenv.core.harness.capture.contract")
    from openenv.core.harness import TrainingTrace

    export = pytest.importorskip("openenv.core.harness.capture.export")

    app = server.create_app(llm_url="http://engine.test/v1", model="m")
    bodies = []
    app.state.inference._client = httpx.AsyncClient(
        base_url=app.state.inference.base_url,
        transport=httpx.MockTransport(_fake_vllm(bodies, change_entry, ids_by_default)),
    )
    with TestClient(app) as client:
        session_id = client.post(
            "/sessions", json={"top_logprobs": top_logprobs}
        ).json()["session_id"]
        reply = client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": "go"}],
                **harness_request,
            },
            headers={"Authorization": f"Bearer {session_id}"},
        )
        entries = client.get(f"/sessions/{session_id}/trace_entries").json()["entries"]
    assert reply.status_code == 200
    session = app.state.registry.get(session_id)
    document = export.export_session(
        session, include_messages=True, capture_level="tokens"
    )
    (turn,) = contract.to_training_trace(session.graph, document).turns
    assert TrainingTrace.from_entries(entries).turns == [turn]
    assert ("per_token_top_logps" in entries[0]) == (
        turn.per_token_top_logps is not None
    )
    return bodies[0], reply.json(), turn


def test_top_logprobs_are_off_by_default():
    body, _, turn = _capture(0, {})
    assert body["top_logprobs"] == 0
    assert "return_tokens_as_token_ids" not in body
    assert turn.per_token_top_logps is None


@pytest.mark.parametrize(
    "harness_request",
    [{}, {"top_logprobs": 2, "return_tokens_as_token_ids": True}],
)
def test_top_logprobs_are_recorded_without_changing_what_the_agent_sees(
    harness_request,
):
    _, plain_reply, _ = _capture(0, harness_request)
    body, reply, turn = _capture(8, harness_request)
    assert body["top_logprobs"] == 8
    assert body["return_tokens_as_token_ids"] is True
    assert turn.per_token_top_logps == [
        {token_id: _logprob(position, token_id) for token_id in _ranked(sampled)[:8]}
        for position, sampled in enumerate(SAMPLED)
    ]
    assert reply == plain_reply


@pytest.mark.parametrize(
    "harness_request",
    [
        {"top_logprobs": -1, "return_tokens_as_token_ids": True},
        {
            "logprob_token_ids": [5, 6],
            "logprobs": True,
            "return_tokens_as_token_ids": True,
        },
    ],
)
def test_harness_alternatives_preserve_native_response(harness_request):
    plain_body, plain_reply, _ = _capture(0, harness_request)
    body, reply, turn = _capture(8, harness_request)
    assert body == plain_body
    assert reply == plain_reply
    assert turn.per_token_top_logps is None


@pytest.mark.parametrize("ids_by_default", [True, False])
@pytest.mark.parametrize("harness_request", [{"logprobs": True}, {"top_logprobs": 2}])
def test_requested_logprobs_keep_native_token_rendering(
    harness_request, ids_by_default
):
    _, plain_reply, _ = _capture(0, harness_request, ids_by_default=ids_by_default)
    body, reply, turn = _capture(8, harness_request, ids_by_default=ids_by_default)
    assert "return_tokens_as_token_ids" not in body
    assert reply == plain_reply
    assert (turn.per_token_top_logps is not None) == ids_by_default


@pytest.mark.parametrize("top_token", ["42", "word", "token_id:-1"])
def test_unusable_top_token_preserves_sampled_turn(top_token):
    def invalid_candidate(entry):
        entry["top_logprobs"][0]["token"] = top_token

    _, _, turn = _capture(8, {}, invalid_candidate)
    assert turn.completion_token_ids == SAMPLED
    assert turn.per_token_top_logps is None


@pytest.mark.parametrize("token_bytes", [None, [0xC3]])
def test_unavailable_token_text_does_not_fail_generation(token_bytes):
    def incomplete_text(entry):
        entry["bytes"] = token_bytes

    _, reply, turn = _capture(8, {}, incomplete_text)
    assert reply["choices"][0]["message"]["content"] == "t5 ét7"
    assert turn.per_token_top_logps is not None


def test_missing_alternatives_preserve_sampled_turn():
    _, _, turn = _capture(8, {}, lambda entry: entry.pop("top_logprobs"))
    assert turn.completion_token_ids == SAMPLED
    assert turn.per_token_top_logps is None
