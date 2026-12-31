# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A scripted token engine, so a whole team rollout (proxy, capture graph, sandbox, verifier) runs with
no GPU and no model.

`ScriptedEngine` answers the capture proxy the way vLLM does under `--return-tokens-as-token-ids
--logprobs-mode processed_logprobs`: `prompt_token_ids` on the response, `token_ids` and logprobs on
the choice. Its tokenizer is one id per character of a simple chat rendering, which is prefix-stable:
turn k+1's prompt starts with turn k's prompt plus its completion, exactly the property the capture
graph links on. A `policy(member, messages, tools) -> (text, [(tool, args), ...])` decides each reply.

    engine = ScriptedEngine(policy)
    capture = scripted_capture(engine)          # a started CaptureServer that answers from `engine`
    result = await run_team_rollout(task, team=..., capture=capture, llm_url=ENGINE_URL, model=ENGINE_MODEL)
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Callable

ENGINE_URL = "http://scripted-engine.invalid/v1"
ENGINE_MODEL = "scripted"

Policy = Callable[
    [str, list[dict[str, Any]], list[dict[str, Any]]],
    tuple[str, list[tuple[str, dict[str, Any]]]],
]


def render_message(m: dict[str, Any]) -> str:
    calls = m.get("tool_calls") or []
    call_text = "".join(
        f"<call>{(c.get('function') or {}).get('name', '')} {_args_text((c.get('function') or {}).get('arguments'))}</call>"
        for c in calls
    )
    content = m.get("content") or ""
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return f"<{m.get('role', '')}>{content}{call_text}</{m.get('role', '')}>"


def _args_text(a: Any) -> str:
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except json.JSONDecodeError:
            return a
    return json.dumps(a, sort_keys=True)


def tokenize(text: str) -> list[int]:
    return [ord(c) for c in text]


def member_of(messages: list[dict[str, Any]]) -> str:
    system = next(
        (m.get("content") or "" for m in messages if m.get("role") == "system"), ""
    )
    found = re.search(r"You are (\w+)", system if isinstance(system, str) else "")
    return found.group(1) if found else "agent"


class ScriptedEngine:
    """Stands in for vLLM behind the capture proxy (seeded into its engine pool)."""

    served_model = ENGINE_MODEL
    param_fixes: dict[str, Any] = {}
    capture_level = "tokens"

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self.requests: list[dict[str, Any]] = []

    async def completion(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        messages = request.get("messages") or []
        tools = request.get("tools") or []
        text, calls = self.policy(member_of(messages), messages, tools)
        tool_calls = [
            {
                "id": f"call_{uuid.uuid4().hex[:10]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for name, args in calls
        ]
        reply = {
            "role": "assistant",
            "content": text,
            **({"tool_calls": tool_calls} if tool_calls else {}),
        }
        prompt = tokenize("".join(render_message(m) for m in messages) + "<assistant>")
        completion = tokenize(render_message(reply)[len("<assistant>") :])
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "model": ENGINE_MODEL,
            "prompt_token_ids": prompt,
            "choices": [
                {
                    "index": 0,
                    "message": reply,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                    "token_ids": completion,
                    "logprobs": {"content": [{"logprob": -0.25} for _ in completion]},
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": len(completion),
                "total_tokens": len(prompt) + len(completion),
            },
            # What a real engine client reports back: the sampling fields it actually submitted.
            "_openenv_sampling": {
                k: v
                for k, v in request.items()
                if k not in ("messages", "tools", "model")
            },
        }


def scripted_capture(engine: ScriptedEngine, port: int | None = None) -> Any:
    """A started `CaptureServer` whose every upstream call is answered by `engine`."""
    from openenv.core.harness.capture import CaptureServer
    from openenv.core.harness.capture.sessions import Upstream

    from .rollout import _free_port

    srv = CaptureServer(
        llm_url=ENGINE_URL, model=ENGINE_MODEL, port=port or _free_port()
    )
    pool = srv.app.state.upstreams
    pool._by_engine[Upstream(llm_url=ENGINE_URL, model=ENGINE_MODEL).cache_key] = (
        engine,
        "tokens",
    )
    pool._default = (engine, "tokens")
    srv.start()
    return srv


def steps_policy(
    plan: dict[str, list[tuple[str, list[tuple[str, dict[str, Any]]]]]],
) -> Policy:
    """A policy from a per-member list of replies: reply k is played on the member's k-th call."""

    def policy(
        member: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ):
        k = sum(1 for m in messages if m.get("role") == "assistant")
        replies = plan.get(member) or plan.get("*") or []
        return replies[k] if k < len(replies) else ("Nothing left to do.", [])

    return policy
