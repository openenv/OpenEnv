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

"""One capture session per member, grouped by team.

The proxy's rule is unchanged: the API key IS the session id. A team is the set of sessions whose
metadata carries its `team_id`; each also carries `agent`, `role` and `parent`, so a live view or an
audit can rebuild the team from the registry alone.

A trained member's session is `purpose=train` with the trainer's sampling policy. A frozen member
(`train: false`) gets `purpose=eval`: its calls are recorded for reading but can never become
training data, which is what lets frozen workers run on another engine or a hosted model.
"""

from __future__ import annotations

import os
from typing import Any

from openenv.core.harness.capture.export import export_session
from openenv.core.harness.capture.sessions import Upstream
from openenv.harbor.models import conversations_from_document, turns_from_document

from . import config as C
from .models import MemberResult, MemberRun
from .runtime import Member


class TeamCapture:
    def __init__(
        self,
        registry: Any,
        *,
        team_id: str,
        config: C.TeamConfig,
        upstream: Upstream,
        capture_level: str = "tokens",
        purpose: str = "auto",
        sampling: dict[str, Any] | None = None,
        team_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.registry = registry
        self.team_id = team_id
        self.config = config
        self.default = upstream
        self.capture_level = capture_level
        self.purpose = purpose
        self.sampling = sampling
        self.meta = dict(team_metadata or {})
        self.sessions: dict[str, Any] = {}

    def upstream_for(self, member: Member) -> Upstream:
        alias = member.spec.engine
        if alias == "default":
            return self.default
        eng = self.config.engines[alias]
        key = os.environ.get(eng.api_key_env) if eng.api_key_env else None
        return Upstream(llm_url=eng.llm_url, model=eng.model, api_key=key)

    def mint(self, member: Member) -> str:
        frozen = not member.spec.train
        purpose = "eval" if frozen and self.purpose == "train" else self.purpose
        budget = member.team._budget(member, "model_calls") or 0
        session = self.registry.create(
            upstream=self.upstream_for(member),
            capture_level=self.capture_level,
            purpose=purpose,
            sampling=None if purpose == "eval" else self.sampling,
            max_model_calls=budget,
            team_id=self.team_id,
            agent=member.name,
            role=member.role,
            parent=member.parent,
            **self.meta,
        )
        self.sessions[member.name] = session
        member.session_id = session.session_id
        return session.session_id

    def export(self, member: Member) -> MemberResult:
        session = self.sessions.get(member.name)
        res = MemberResult(
            name=member.name,
            role=member.role,
            parent=member.parent,
            depth=member.depth,
            train=member.spec.train,
            session_id=member.session_id,
            runs=[
                MemberRun(
                    stop=r.stop, turns=r.turns, tool_calls=r.tool_calls, error=r.error
                )
                for r in member.runs
            ],
            tool_calls=sum(r.tool_calls for r in member.runs),
        )
        if session is None:
            return res
        doc = export_session(
            session, include_messages=True, capture_level=session.capture_level
        )
        from openenv.core.harness.capture.sessions import rollout_type_for

        res.rollout_type = rollout_type_for(session.purpose, session.capture_level)
        res.turns = turns_from_document(doc)
        res.conversations = conversations_from_document(doc)
        res.n_turns = doc.get("stats", {}).get("n_turns", 0)
        res.n_trainable_tokens = sum(
            sum(t.loss_mask) if t.loss_mask is not None else len(t.completion_token_ids)
            for t in res.turns
            if t.trainable and not t.discarded
        )
        res.findings = [
            f for f in doc.get("validation", []) if not f.startswith("[INFO]")
        ]
        for row in doc.get("sequences", []):
            res.findings += [
                f"[sequence {row.get('root_id', '?')}] {f}"
                for f in row.get("validation", [])
                if not f.startswith("[INFO]")
            ]
        return res

    def release(self) -> None:
        for session in self.sessions.values():
            try:
                self.registry.delete(session.session_id)
            except Exception:  # noqa: BLE001
                pass
        self.sessions.clear()
