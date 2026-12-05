---
title: Structural Review Environment Server
emoji: 🏗️
colorFrom: gray
colorTo: blue
sdk: docker
pinned: false
app_port: 8000
tags:
  - openenv
  - engineering
  - expert-review
  - answer-key
---

# Structural Review Environment

An environment in which an agent checks structural engineering calculations,
as an engineer does before signing them, and is scored against an answer key.

## Overview

In structural review the arithmetic is rarely the hard part. The hard part is
knowing which rule applies, in which edition of the code, and noticing when a
plausible number is wrong. A calculation that reaches the right number for
the wrong reason, or the wrong verdict with nearly the right numbers, can
pass a reviewer who checks only whether the answer looks reasonable.

Each episode is one review task. The agent reads the task, can do arithmetic
with a `calculate` tool, and submits its findings once with `submit_review`
as a JSON object. The answer is scored field by field against a key.

There are two sources of tasks:

- **Expert tasks** (26, `data/expert_tasks.jsonl`): written by a structural
  engineer, on loads and load combinations (ASCE 7-22, EN 1990), load paths,
  structural analysis and reinforced concrete (ACI 318-19), with one bridge
  task (AASHTO LRFD). Each has an answer
  key and notes on the wrong answers models tend to give. They come from
  [expert-eval-harness](https://github.com/sabaazdn73/expert-eval-harness)
  (MIT).
- **Generated tasks** (`punching_shear`): a slab designer's punching shear
  check of a flat plate at an interior, edge or corner column, to ACI 318-19
  in SI units, with the key computed by the environment. As many as needed
  can be drawn. Three quarters of the submittals contain one error that
  engineers make in practice:
  - `omit_lambda_s`: the size effect factor of Eq. (22.5.5.1.3), new for
    two-way shear in the 2019 edition, is left out of vc;
  - `interior_alpha_s`: alpha_s = 40, the interior-column value, is used at
    an edge or corner column;
  - `no_gamma_v`: the share of the unbalanced moment carried by eccentric
    shear is left out of vu.

  Half of the submittals with an error conclude that a slab is adequate when
  it is not. The load is chosen so that vu / (phi vc) is clearly above or
  below 1, so the right verdict never depends on rounding.

## Reward

Every task has deterministic checks: numbers with a tolerance, true/false
findings and choices. The reward is

- **0** if a check marked critical fails. Critical checks are the reviewer's
  verdicts on safety or applicability, such as whether the slab is adequate
  or whether a support needs a hold-down. Nearly right numbers with the wrong
  verdict earn nothing.
- otherwise, the **fraction of checks that pass**.

The rubric is a `ReviewRubric` (RFC 004) with one child `CheckRubric` per
check, so the outcome of each check can be inspected. The final observation
lists them under `checks`, with the task's `expert_notes`.

An episode ends when the review is submitted or after `max_steps` tool calls
(reward 0).

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `calculate` | `expression`: arithmetic such as `0.33 * sqrt(30)` | the result, or an error message |
| `submit_review` | `answer`: JSON object with the keys the task asks for | confirmation; the episode ends |

`calculate` parses the expression with `ast` and evaluates only numbers,
operators, `pi`, `e` and a list of `math` functions. Nothing the agent writes
is executed as Python.

## Quick start

```python
import asyncio

from structural_review_env import StructuralReviewEnv


async def main():
    async with StructuralReviewEnv(base_url="http://localhost:8000") as env:
        result = await env.reset(source="generated", seed=1)
        print(result.observation.metadata["task"])
        print(await env.call_tool("calculate", expression="0.33 * sqrt(30)"))
        await env.call_tool(
            "submit_review",
            answer={"bo_mm": 3200, "lambda_s": 0.91, "adequate": False},
        )


asyncio.run(main())
```

`reset` accepts:

- `seed`: the same seed gives the same task;
- `source`: `expert`, `generated` or `mixed` (default);
- `task_id`: one expert task, for example `str-ld-llr-column`;
- `flaw`: for generated tasks, the planted error (`none`, `omit_lambda_s`,
  `interior_alpha_s` or `no_gamma_v`).

## Running the server

```bash
# From the OpenEnv repo root
PYTHONPATH=src:envs uvicorn envs.structural_review_env.server.app:app --port 8000

# Or with Docker
cd envs/structural_review_env
openenv build
docker run -p 8000:8000 structural_review_env:latest
```

| Variable | Default | Meaning |
|---|---|---|
| `STRUCTURAL_REVIEW_SOURCE` | `mixed` | default task source |
| `STRUCTURAL_REVIEW_MAX_STEPS` | `20` | tool calls per episode |
| `STRUCTURAL_REVIEW_DATA_FILE` | bundled set | JSONL file of expert tasks |

## Adding tasks

An expert task is one JSON object per line in the data file:

```json
{
  "id": "str-lp-cantilever-uplift",
  "family": "expert",
  "title": "Beam with a cantilever: reactions and uplift at the back support",
  "prompt": "A steel beam sits on support A ...",
  "answer_format": {"RA_kN": "number (upward positive)", "holddown_needed_at_A": "true or false"},
  "checks": [
    {"field": "RA_kN", "type": "number", "expected": -5.0, "tol_abs": 0.2},
    {"field": "holddown_needed_at_A", "type": "bool", "expected": true, "critical": true}
  ],
  "expert_notes": "Moments about B ...",
  "source": "..."
}
```

Number checks take `tol_abs` and/or `tol_rel`; any check can list accepted
alternatives under `also`. A new generated family is a module with a
`generate_task(rng)` function that returns a task in the same format.

## Limits

- The expert tasks are public, so a model may have seen them in training.
  The generated family does not have this problem.
- The generated family covers one check, punching shear without shear
  reinforcement. Moment transfer is generated at interior columns only,
  where the critical section is symmetric.
- Tasks are text only: no drawings or model files.

## Tests

```bash
PYTHONPATH=src:envs pytest tests/envs/test_structural_review_env.py -v
```
