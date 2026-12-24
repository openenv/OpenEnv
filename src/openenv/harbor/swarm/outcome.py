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

"""Team reward, per-member credit and shaping terms, computed once, after the verifier.

Everything here reads the verifier's reward dict; nothing reads the episode while it runs, so a
custom reward cannot leak a score to the agents (single graded submit).

    outcome:
      reward: verifier            # or module:fn(rewards, members) -> float
      reward_key: f1              # which verifier key is the headline (default: `reward`)
      credit: verifier_keys       # equal | own | none | module:fn(rewards, members, reward) -> {member: float}

With per-member sandboxes (`sandbox: own`) each member's Trial is graded on its own copy; the rollout
writes `<member>/<key>` for every grade, `credit/<member>` (that member's reward) and each key
aggregated over members by `reward: mean | max | min | sum` (`verifier` means mean), then this runs.
      terms:                      # added to the reward; a missing key is skipped and reported
        balance: {weight: 0.1, scale_by: f1}
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import config as C


@dataclass
class OutcomeResult:
    reward: float | None
    verifier_reward: float | None
    reward_key: str
    credit: dict[str, float] = field(default_factory=dict)
    terms: dict[str, float] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)


def pick_reward(
    rewards: dict[str, float], reward_key: str = ""
) -> tuple[float | None, str]:
    from openenv.harbor.rollout import _pick_reward

    return _pick_reward(rewards, reward_key)


def aggregate_copies(
    cfg: C.TeamConfig, graded: dict[str, dict[str, float]]
) -> dict[str, float]:
    """Per-member verifier rewards -> one reward dict: `<m>/<key>`, `credit/<m>` and each key every member
    has, aggregated by `outcome.reward` (mean unless max, min or sum)."""
    out: dict[str, float] = {}
    for m, rewards in graded.items():
        for k, v in rewards.items():
            out[f"{m}/{k}"] = v
        own, _ = pick_reward(rewards, cfg.outcome.reward_key)
        if own is not None:
            out[f"credit/{m}"] = own
    how = cfg.outcome.reward if cfg.outcome.reward in C.AGGREGATES else "mean"
    keys = set.intersection(*(set(r) for r in graded.values())) if graded else set()
    for k in sorted(keys):
        vals = [graded[m][k] for m in graded]
        out[k] = {
            "mean": sum(vals) / len(vals),
            "max": max(vals),
            "min": min(vals),
            "sum": sum(vals),
        }[how]
    return out


def compute_outcome(
    cfg: C.TeamConfig, rewards: dict[str, float], members: list[str]
) -> OutcomeResult:
    out = cfg.outcome
    findings: list[str] = []
    if (
        out.reward == "verifier" or out.reward in C.AGGREGATES
    ):  # copies: `rewards` is already aggregated
        base, key = pick_reward(rewards, out.reward_key)
    else:
        base, key = (
            float(C.resolve(out.reward, {})(rewards, members)),
            str(C.ref_name(out.reward)),
        )
    if base is None:
        return OutcomeResult(
            None, None, key, findings=["[WARN] the verifier wrote no reward"]
        )
    terms: dict[str, float] = {}
    for name, term in out.terms.items():
        if name not in rewards:
            findings.append(
                f"[WARN] outcome.terms.{name}: the verifier wrote no '{name}'; term skipped"
            )
            continue
        scale = 1.0
        if term.scale_by:
            if term.scale_by not in rewards:
                findings.append(
                    f"[WARN] outcome.terms.{name}.scale_by: no '{term.scale_by}'; term skipped"
                )
                continue
            scale = rewards[term.scale_by]
        terms[name] = term.weight * rewards[name] * scale
    reward = base + sum(terms.values())
    credit: dict[str, float] = {}
    if out.credit == "equal":
        credit = {m: reward for m in members}
    elif out.credit in (
        "verifier_keys",
        "own",
    ):  # own: the rollout writes credit/<m> = m's own grade
        for m in members:
            if f"credit/{m}" in rewards:
                credit[m] = rewards[f"credit/{m}"]
        missing = [m for m in members if m not in credit]
        if missing:
            findings.append(
                f"[WARN] outcome.credit: no credit/<member> key for {', '.join(missing)}"
            )
    elif out.credit != "none":
        credit = {
            k: float(v)
            for k, v in C.resolve(out.credit, {})(rewards, members, reward).items()
        }
    return OutcomeResult(reward, base, key, credit, terms, findings)
