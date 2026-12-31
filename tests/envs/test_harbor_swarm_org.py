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

"""The Avalon-M1 organisation (`presets.organisation`) driven by scripted members: no model, no sandbox.

Covers what the harness promises: plan mode gates hiring, the payroll budget is enforced, posts reach
teammates by subscription level (an @mention always in full) with a receipt, mail is delivered at the
recipient's next turn and wakes waiters, the CEO is woken when every specialist waits, traces are
readable, and the CEO fires the rest with exit reviews before the episode ends.
"""

from __future__ import annotations

import asyncio

from openenv.harbor.swarm import presets
from openenv.harbor.swarm.org import OrgWorld
from openenv.harbor.swarm.runtime import run_team, RunResult, Team

SAGE, TEAL = "SageSchopenhauer", "TealKant"


class Scripted:
    """Plays `(tool, args)` steps per run and keeps a transcript (so traces are readable)."""

    resumable = True

    def __init__(self, member, runs):
        self.member, self.runs, self.messages, self.outputs = member, list(runs), [], []
        self.model_calls = 0

    async def run(self, member, prompt):
        steps = self.runs.pop(0) if self.runs else []
        if prompt:
            self.messages.append({"role": "user", "content": prompt})
        for name, args in steps:
            self.model_calls += 1
            self.messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": name, "arguments": str(args)}}
                    ],
                }
            )
            out = await member.team.call_tool(member, name, args)
            self.outputs.append((name, out.text))
            self.messages.append({"role": "tool", "content": out.text})
        return RunResult(stop="no_tool", turns=len(steps))

    async def close(self):
        return None


SCRIPTS = {
    "ceo": [
        [
            ("HireOrgAgent", {"role": "Analyst", "description": "too early"}),
            ("WritePlan", {"content": "Hire an analyst and a writer."}),
            ("ExitOrgPlanMode", {}),
            (
                "CreateChannels",
                {
                    "channels": [
                        {
                            "name": "models",
                            "description": "model runs",
                            "level": "light",
                        }
                    ]
                },
            ),
            ("HireOrgAgent", {"role": "Analyst", "description": "Run the analysis."}),
            (
                "HireOrgAgent",
                {
                    "role": "Writer",
                    "description": "Write it up.",
                    "tools": ["bash", "nope"],
                },
            ),
            ("HireOrgAgent", {"role": "Extra", "description": "over budget"}),
            ("SendMessage", {"to": SAGE, "text": "Go."}),
            *[("WaitForMessages", {})] * 6,
            ("ViewChannelMessages", {"channel": SAGE, "limit": 50}),
        ],
        [
            (
                "FireOrgAgent",
                {
                    "name": SAGE,
                    "delivered": "analysis",
                    "category": "solid",
                    "score": 8,
                },
            ),
            (
                "FireOrgAgent",
                {
                    "name": TEAL,
                    "delivered": "write-up",
                    "shortfalls": "late",
                    "score": 6,
                },
            ),
        ],
    ],
    SAGE: [
        [
            ("WaitForMessages", {}),
            (
                "PostToChannel",
                {
                    "channel": "general",
                    "text": f"@{TEAL} data is in notes.md",
                    "attachments": [],
                },
            ),
            ("WriteToArchive", {"path": "notes.md", "content": "# Notes\nAUC 0.96"}),
            (
                "PostToChannel",
                {
                    "channel": "models",
                    "text": "RandomForest AUC 0.96 " * 20,
                    "attachments": ["notes.md"],
                },
            ),
            (
                "ReportToCEO",
                {"status": "done", "summary": "AUC 0.96", "artifacts": ["notes.md"]},
            ),
            ("WaitForMessages", {}),
        ]
    ],
    TEAL: [
        [
            ("WaitForMessages", {}),
            ("ViewArchiveFile", {"path": "notes.md"}),
            ("ReportToCEO", {"status": "done", "summary": "written"}),
            ("WaitForMessages", {}),
        ]
    ],
}


def run_org():
    cfg = presets.organisation(max_specialists=2)
    runtimes = {}

    def factory(member):
        rt = Scripted(
            member, SCRIPTS.get(member.name) or SCRIPTS.get(member.role) or []
        )
        runtimes[member.name] = rt
        return rt

    team = Team(cfg, "Predict which customers are high value.", runtime_factory=factory)
    asyncio.run(asyncio.wait_for(run_team(team), 30))
    org = next(
        w.world for w in team.hosts.mounted.values() if isinstance(w.world, OrgWorld)
    )
    return team, org, {n: dict_list(rt.outputs) for n, rt in runtimes.items()}


def dict_list(pairs):
    out = {}
    for k, v in pairs:
        out.setdefault(k, []).append(v)
    return out


def test_organisation_runs_like_avalon():
    team, org, out = run_org()
    ceo = out["ceo"]
    assert "plan mode" in ceo["HireOrgAgent"][0]
    assert ceo["HireOrgAgent"][1].startswith(f"Hired {SAGE} as Analyst")
    assert (
        f"Hired {TEAL} as Writer with tools bash. Unknown tools ignored: nope"
        in ceo["HireOrgAgent"][2]
    )
    assert "budget of 2 specialists at a time" in ceo["HireOrgAgent"][3]
    assert (
        team.members[TEAL].tools[-1] == "bash"
        and "HireOrgAgent" not in team.members[TEAL].tools
    )

    sage = out[SAGE]
    assert sage["PostToChannel"][0].endswith(
        "delivered in full to 2, as a preview to 0, muted for 0."
    )
    assert sage["PostToChannel"][1].endswith(
        "delivered in full to 0, as a preview to 2, muted for 0."
    )
    assert "[DM from ceo] Go." in sage["WaitForMessages"][0]
    assert (
        f"@{TEAL} data is in notes.md" in out[TEAL]["WaitForMessages"][0]
    )  # the mention woke Teal
    assert "(preview; ViewChannelMessages #models to read)" in out[TEAL][
        "WaitForMessages"
    ][0] or any("preview" in t for t in out[TEAL]["WaitForMessages"])

    waits = "\n".join(ceo["WaitForMessages"])
    assert (
        f"[report from {SAGE}, done] AUC 0.96" in waits
        and f"[report from {TEAL}, done] written" in waits
    )
    assert "[quiescence] Every specialist is waiting" in waits
    assert "-> ReportToCEO" in ceo["ViewChannelMessages"][0]  # read Sage's trace

    assert ceo["FireOrgAgent"][0].startswith(f"Fired {SAGE}")
    assert team.members[SAGE].fired and team.members[TEAL].fired
    m = org.metrics()
    assert m == {
        "hired": 2,
        "peak_live": 2,
        "underhire": 0,
        "posts": 2,
        "dms": 1,
        "reports": 2,
        "archive_docs": 2,
        "exit_reviews": 2,
    }
    snap = org.snapshot()
    assert (
        snap["plan"] == "Hire an analyst and a writer."
        and snap["hires"][TEAL]["review"]["score"] == 6
    )


def test_underhire_term_and_metrics_reach_the_outcome():
    from openenv.harbor.swarm.outcome import compute_outcome

    cfg = presets.organisation(max_specialists=8, underhire_weight=0.05)
    out = compute_outcome(cfg, {"reward": 1.0, "org/underhire": 6.0}, ["ceo"])
    assert abs(out.reward - 0.7) < 1e-9 and out.terms == {
        "org/underhire": -0.30000000000000004
    }


def test_mail_never_restarts_the_ceo_but_restarts_an_idle_specialist():
    """A report landing after the CEO's final message must not start the CEO again (the program prompts
    it for exit reviews); an idle specialist with new mail does run again."""
    cfg = presets.organisation(max_specialists=2)
    runs = {"ceo": 0, "x": 0}

    class Count:
        resumable = True

        def __init__(self, member):
            self.member = member

        async def run(self, member, prompt):
            runs["ceo" if member.role == "ceo" else "x"] += 1
            return RunResult(stop="no_tool")

        async def close(self):
            return None

    async def go():
        team = Team(cfg, "task", runtime_factory=Count)
        org = next(
            w.world
            for w in team.hosts.mounted.values()
            if isinstance(w.world, OrgWorld)
        )
        ceo = (await team.initial())[0]
        await ceo.run()
        spec = await team.member("Spec", "specialist")
        await spec.run("work")
        org._send("ceo", "[report] late")
        org._send("Spec", "more work")
        await asyncio.sleep(0.05)
        return team

    asyncio.run(go())
    assert runs == {"ceo": 1, "x": 2}
