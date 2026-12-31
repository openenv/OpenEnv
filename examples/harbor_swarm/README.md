# Swarm RL on Harbor tasks

Run a team of agents on any Harbor task, grade the team once, train on every member's tokens. Design: [RFC 016](../../rfcs/016-harbor-swarm-training.md).

```
Harbor Trial (task dir unchanged)
├── agent phase = TeamAgent: your program drives members; each member calls the model through the
│   capture proxy with its own key (exact engine tokens + logprobs per member)
│   shared state: the sandbox, the task's MCP servers, team worlds (board, spawn, your own)
└── verifier, once → team reward (+ optional credit/<member>)  →  one TRL rollout per team
```

## 1. Try it with no model (30 s, Docker)

```bash
openenv harbor team presets
openenv harbor team check lead-workers                     # runs the program with scripted members
openenv harbor team rollout --task examples/harbor_swarm/tasks/squares --team team --agents 2 \
    --scripted-engine examples/harbor_swarm/squares_plan.yaml --purpose train --temperature 1
```

Against a real model, replace `--scripted-engine` with `--llm-url http://vllm:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507`.

## 2. Define a team in Python

Teams are Python objects. Every setting takes a value, a function or a class.

```python
from openenv.harbor.swarm import Board, Budget, Role, SpawnConfig, presets, team

# a preset, with arguments
cfg = presets.lead_workers(workers=3, train_workers=False)

# or your own shape
async def build_then_review(t):                 # a program: any async Python
    *builders, reviewer = await t.initial()
    await t.gather(b.run() for b in builders)
    await reviewer.run("Check the builders' work in the sandbox and fix what is wrong.")

cfg = team(
    Role("builder", count=3, prompt="You are {name}. Split the work on the board."),
    Role("reviewer", train=False, engine="big"),          # frozen member on another engine
    board=Board(visibility={"builder": ["builder", "reviewer"], "reviewer": ["builder"]}),
    program=build_then_review,
    engines={"big": {"llm_url": "http://big:8000/v1", "model": "Qwen/Qwen3.6-35B-A3B"}},
    budgets={"builder": Budget(tool_calls=30)},
    credit=lambda rewards, members, reward: {m: rewards.get(f"credit/{m}", reward) for m in members},
)
```

| Building block | What you control |
|---|---|
| `Role` | count, prompt (`{name}`, `{members}`, `{parent}`), harness, engine, `train`, tools (globs), sandbox, per-member inputs, budget |
| program | `async def(team)`: `team.initial()`, `member.run(prompt)`, `member.start()`, `team.gather(...)`, `team.spawn(...)`, `team.post(...)` |
| `Board` | who can reach whom: `all`, `role`, a `{role: [roles]}` map, or a `router` object |
| worlds | shared state behind tools: a class with `@tool` methods (Legion's World API); `Spawn(...)` / `Done(...)` results start members or end turns |
| `SpawnConfig` | which roles can be spawned, `max_agents`, `max_depth` (enforced by the runtime, not the prompt) |
| hooks | `on_turn`, `on_tool`, `on_message`, `on_member_done`, `on_deadline` |
| barrier | `all`, `program`, `first_done`, or a function |
| sandbox | `main` (one shared sandbox), `own` (each member its own copy of the task, graded on its own), `none` |
| outcome | `reward` (verifier or a function), `reward_key`, `credit`, `terms` |

Fixed underneath, whatever you configure: every model call goes through a member's capture session, the
team is graded once after the episode, an infrastructure failure is `reward=None` (never 0), turns are
exported member by member.

Run it: `await run_team_rollout(task_dir, team=cfg, llm_url=..., sandbox="docker")`, or on the CLI
`--team my_team.py:make_team`. A Legion `team.yaml` loads as Legion runs it: every agent in its own copy
of the task (`sandbox: own`), its board, its team prompt (`--team legion/experiments/escape-room/team.yaml`).

| Swarm | Here |
|---|---|
| Legion experiments (escape-room, mini-swarm, aops-math, imo-*, s3-*, ...) | their `team.yaml` as is, or `presets.copies()` |
| Avalon-M1 agent organisation | `presets.organisation(max_specialists=8)` |
| lead and workers, checker, debate, pipeline, orchestrator | `presets.*` |

## 3. Train

TRL's stock `HarnessAsyncGRPOTrainer` trains teams through `TeamSessionFactory`; nothing in TRL changes.

```python
from functools import partial
from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer
from openenv.harbor.swarm.session import TeamSessionFactory

factory = partial(TeamSessionFactory, tasks="tasks/", team="toy/team.py:split_team",
                  llm_url="http://127.0.0.1:8000/v1", model="Qwen/Qwen3-4B-Instruct-2507", sandbox="hf-sandbox")
trainer = HarnessAsyncGRPOTrainer(model="Qwen/Qwen3-4B-Instruct-2507", harness_session_factory=factory, args=config,
                                  train_dataset=TeamSessionFactory.dataset("tasks/", repeat=50))
```

`train.py` is that script with arguments; `jobs/launch.py` runs it on HF Jobs (vLLM on GPU 0, the
trainer on the rest, team sandboxes on HF Sandbox):

```bash
HF_TOKEN=... python jobs/launch.py --name split-files-1 --namespace <user> --bucket <user>/<bucket> --submit -- --tasks toy \
    --team examples/harbor_swarm/toy/team.py:split_team --model Qwen/Qwen3-4B-Instruct-2507 --sandbox hf-sandbox
```

## 4. Make a Harbor task swarm-trainable

Nothing changes in the task: `harbor run -a oracle` still gives 1. Two optional additions:

- **Per-member credit:** the verifier writes `credit/<member>` keys next to `reward` in `reward.json`
  (it can read who did what from `/logs/agent/team/`), and the team uses `credit="verifier_keys"`.
- **Shared state outside the sandbox** (a search corpus, a game server): a world class. Its `snapshot()`
  is written to `/logs/agent/team/world-<name>.json` when the agent phase ends, and the verifier grades it.

## Examples here

| Path | What |
|---|---|
| `tasks/squares`, `squares_plan.yaml` | toy task and a scripted plan for the no-model run |
| `toy/` | `split-files` tasks (too much work for one agent's budget) and the team that trains on them |
| `escape_room/` | Legion's AgentEscapeBench swarm: each agent in its own room copy (`sandbox="own"`), shared board |
| `organisation/` | Avalon-M1's agent organisation (`presets.organisation()`): CEO, hired specialists, channels, archive |
| `train.py`, `jobs/` | the TRL script and the HF Jobs runner |
