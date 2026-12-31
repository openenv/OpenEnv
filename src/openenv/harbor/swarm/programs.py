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

"""Preset programs. Each is a short `async def(team)`; copy one to start your own.

| program    | flow |
|------------|------|
| concurrent | every starting member works at once (roles and worlds decide the rest) |
| pipeline   | members in role order, each handed the previous one's final text |
| rounds     | everyone works, then `rounds - 1` more rounds reading each other's answers, then `final` |
"""

from __future__ import annotations

from . import config as C
from .runtime import Team


async def concurrent(team: Team) -> None:
    """Start every member the config begins with; the barrier waits for them and anything they spawn."""
    for m in await team.initial():
        m.start()


async def pipeline(team: Team) -> None:
    """Role order is the pipeline order. `params.handoff` formats what the next member is told."""
    template = team.params.get(
        "handoff",
        "{instruction}\n\nThe previous step ({prev}) finished with:\n{text}\n\nDo your part.",
    )
    prev = None
    for m in await team.initial():
        if prev is None:
            await m.run()
        else:
            await m.run(
                template.format(
                    instruction=team.instruction, prev=prev.name, text=prev.text
                )
            )
        prev = m


async def rounds(team: Team) -> None:
    """Debate / s3-style phases. `params`: `rounds` (default 2), `share` template, `final` prompt."""
    members = await team.initial()
    n = int(team.params.get("rounds", 2))
    share = team.params.get(
        "share",
        "Round {k} of {n}. Your teammates' latest answers:\n{answers}\n\nRevise your work and answer again.",
    )
    await team.run_all(None, members)
    for k in range(2, n + 1):
        answers = {m.name: m.text for m in members}
        await team.gather(
            m.run(
                share.format(
                    k=k,
                    n=n,
                    answers="\n".join(
                        f"- {o}: {t}" for o, t in answers.items() if o != m.name
                    ),
                )
            )
            for m in members
            if not m.done
        )
    final = team.params.get("final")
    if final:
        await team.gather(m.run(final) for m in members if not m.done)


C.PROGRAMS.update({"concurrent": concurrent, "pipeline": pipeline, "rounds": rounds})
