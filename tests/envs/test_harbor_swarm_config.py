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

"""Team configs: every level compiles to one validated `TeamConfig`, and bad configs fail with the key."""

from __future__ import annotations

import pytest

pytest.importorskip("harbor")

from openenv.harbor.swarm import load_team, TeamConfigError  # noqa: E402
from openenv.harbor.swarm.outcome import compute_outcome  # noqa: E402
from openenv.harbor.swarm.presets import PRESETS  # noqa: E402


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_every_preset_validates_and_round_trips(name):
    cfg = load_team(name)
    assert cfg.initial_members()
    again = load_team(__import__("yaml").safe_load(cfg.to_yaml()))
    assert again.initial_members() == cfg.initial_members()


def test_overrides_and_agents_shortcut():
    cfg = load_team(
        "lead-workers",
        agents=2,
        overrides=["roles.worker.count=5", "deadline_s=60", "roles.worker.train=false"],
    )
    names = [n for n, _ in cfg.initial_members()]
    assert names[:2] == ["lead1", "lead2"] and len(names) == 7
    assert cfg.deadline_s == 60 and cfg.roles["worker"].train is False


def test_yaml_file_with_preset_base(tmp_path):
    (tmp_path / "lead.md").write_text("You are {name}, the lead.")
    path = tmp_path / "team.yaml"
    path.write_text("preset: lead-workers\nroles:\n  lead: {role_file: lead.md}\n")
    cfg = load_team(path)
    assert cfg.role_prompt("lead") == "You are {name}, the lead."
    assert cfg.roles["worker"].count == 3  # kept from the preset


def test_legion_team_yaml_loads_and_lists_ignored_keys():
    legion = {
        "name": "mini-swarm-1",
        "model": "Qwen/Qwen3.8-27B",
        "inference": {"hf_router": {}},
        "task": {"repo": "x", "selector": "y"},
        "agents": {"count": 3},
        "resources": {"message_board": {"space_id": "b"}},
        "environment": {"backend": "hf-sandbox"},
        "limits": {"run_timeout_seconds": 600, "agent_max_turns": 20},
    }
    cfg = load_team(legion)
    assert [n for n, _ in cfg.initial_members()] == ["agent1", "agent2", "agent3"]
    assert (
        "board" in cfg.worlds
        and cfg.deadline_s == 600
        and cfg.roles["agent"].max_turns == 20
    )
    assert any("environment" in n and "inference" in n for n in cfg.notices)


@pytest.mark.parametrize(
    "raw, fragment",
    [
        (
            {"roles": {"a": {}}, "spawn": {"roles": ["ghost"]}},
            "spawn.roles: no role named 'ghost'",
        ),
        ({"roles": {"a": {"engine": "big"}}}, "engines.big"),
        ({"roles": {"a": {"harness": "opencode"}}}, "planned"),
        ({"roles": {"a": {}}, "outcome": {"reward": "vote"}}, "planned"),
        (
            {"roles": {"a": {}}, "outcome": {"reward": "mean"}},
            "needs per-member sandboxes",
        ),
        ({"roles": {"a": {}}, "outcome": {"credit": "own"}}, "needs sandbox: own"),
        ({"roles": {"a": {"sandbox": "own"}, "b": {}}}, "b use the shared sandbox"),
        (
            {"roles": {"a": {"sandbox": "own"}}, "spawn": {"roles": ["a"]}},
            "mid-episode is planned",
        ),
        ({"roles": {"a": {"count": 0}}}, "no member starts"),
        ({"roles": {"a": {}}, "program": "nope:missing"}, "program: cannot import"),
        (
            {"roles": {"a": {}}, "channels": {"board": {"visibility": {"a": ["b"]}}}},
            "no role named 'b'",
        ),
        ({"roles": {"a": {"role_file": "missing.md"}}}, "missing.md not found"),
        ({"roles": {"a": {"sandbox": "clone:b"}}}, "planned"),
    ],
)
def test_invalid_configs_name_the_key(raw, fragment):
    with pytest.raises(TeamConfigError) as err:
        load_team(raw)
    assert fragment in str(err.value)


def test_outcome_terms_and_credit_from_verifier_keys():
    cfg = load_team(
        {
            "roles": {"a": {"count": 2}},
            "outcome": {
                "reward_key": "f1",
                "credit": "verifier_keys",
                "terms": {
                    "balance": {"weight": 0.5, "scale_by": "f1"},
                    "absent": {"weight": 1.0},
                },
            },
        }
    )
    rewards = {"f1": 0.8, "balance": 0.5, "credit/a1": 0.3}
    out = compute_outcome(cfg, rewards, ["a1", "a2"])
    assert out.verifier_reward == 0.8 and out.reward == pytest.approx(
        0.8 + 0.5 * 0.5 * 0.8
    )
    assert out.credit == {"a1": 0.3}
    assert any("absent" in f for f in out.findings) and any(
        "a2" in f for f in out.findings
    )


def test_ambiguous_verifier_rewards_are_refused():
    cfg = load_team({"roles": {"a": {}}})
    with pytest.raises(ValueError):
        compute_outcome(cfg, {"f1": 1.0, "recall": 0.5}, ["a1"])


def test_legion_spec_loads_as_copies_with_its_team_text(tmp_path, monkeypatch):
    """Legion runs each agent in its own Trial: own sandboxes, mean team reward, own credit; the
    team_file text is the prompt; `${N:-4}` expands like Legion's loader."""
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "team.md").write_text("Share findings on the board.")
    (tmp_path / "team.yaml").write_text(
        "name: escape-room-1\nmodel: Qwen/Qwen3.8-27B\nteam_file: prompts/team.md\n"
        "resources:\n  message_board:\nagents:\n  count: ${N:-4}\nlimits:\n  agent_max_turns: 200\n"
        "  run_timeout_seconds: 3600\n"
    )
    monkeypatch.delenv("N", raising=False)
    cfg = load_team(str(tmp_path / "team.yaml"))
    role = cfg.roles["agent"]
    assert (role.count, role.sandbox, role.max_turns) == (4, "own", 200) and cfg.copies
    assert role.prompt == "Share findings on the board." and "board" in cfg.worlds
    assert (cfg.outcome.reward, cfg.outcome.credit, cfg.deadline_s) == (
        "mean",
        "own",
        3600.0,
    )
    monkeypatch.setenv("N", "2")
    assert load_team(str(tmp_path / "team.yaml")).roles["agent"].count == 2
    (tmp_path / "sweep.yaml").write_text("spec: team.yaml\nmax_runs: 4\n")
    with pytest.raises(TeamConfigError, match="Legion sweep file"):
        load_team(str(tmp_path / "sweep.yaml"))
