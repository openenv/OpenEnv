# RFC: Multi-agent teams on Harbor tasks

**Status**: In Review
**Created**: 2026-12-06
**Authors**: @adithya-s-k
**RFC ID**: 016

Discussion: [#1827](https://github.com/openenv/OpenEnv/issues/1827). Implementation: [#1829](https://github.com/openenv/OpenEnv/pull/1829).

## Summary

This RFC adds `openenv.harbor.swarm`: run a team of agents on any Harbor task, grade the team with the task's
own verifier, and hand a trainer one sample per team. A sample holds every trained member's exact engine tokens
and log probabilities, the team reward, and optional per-member credit. Harbor tasks need no new files, and TRL's
stock `HarnessAsyncGRPOTrainer` trains teams without changes.

A team is a Python object: roles, an `async` program that drives the episode, shared tool-backed state
("worlds") and an outcome rule. Members share the task sandbox, or each works on its own copy of the task and is
graded on it. The same primitives reproduce the swarms we have seen so far: Legion's experiments (their
`team.yaml` loads unchanged), the AgentEscapeBench escape room, Avalon-M1's agent organisation, lead and workers,
debate, pipelines and spawning swarms.

## Motivation

### Problem statement

OpenEnv's Harbor integration (RFCs 005, 006, 012) trains one agent per task: one Trial, one capture session, one
reward. Multi-agent work has outgrown that:

- **Legion** runs long-lived swarms. Each agent gets its own Harbor Trial and they share a message board, but
  there is no team reward and no token capture, so its runs cannot be trained on.
- **Training examples** built one-off harnesses for one task each: the s3 aggregation example
  (huggingface/trl#8424), a Harbor Pi swarm (huggingface/trl#8472, closed), and an MCP environment whose
  sessions share a `team_id` (Wide SEC). None of them is reusable across tasks.
- **Organisation-style swarms**, such as Avalon-M1 (General Reasoning, 2026), need agents to hire, fire and
  message each other mid-episode. No existing harness expresses that without new runtime code.

Each new swarm shape meant a new harness, a new grader path and a new trainer adapter.

### Goals

1. Any Harbor task runs as a team, unchanged: `harbor run -a oracle` still scores 1.
2. One episode is one graded sample. The verifier runs once per task copy, never per message, and an
   infrastructure failure gives no reward, never 0.
3. Exact tokens per member, through the existing capture proxy (RFC 006), so teams are trainable.
4. Every swarm shape is user code, not a new enum: who exists, who acts when, who sees whom, what is trained,
   how reward and credit are computed.
5. Interoperate rather than duplicate: Legion specs and World API classes load, and TRL is used as is.

### Non-goals

- Long-lived, placement-aware swarms on Slurm or HF Jobs workers. That is Legion's job.
- A new learner. Advantages, credit weighting and batching stay in the trainer.
- Changes to Harbor's task format.

## Design

### Architecture overview

```
shared sandbox (sandbox: main, the default)            own copies (sandbox: own, Legion's model)

Harbor Trial (task unchanged)                          Trial 1        Trial 2        Trial N
└── agent phase = TeamAgent (host side)                MemberAgent    MemberAgent    MemberAgent
    ├── program: async def(team)                         │ lends its sandbox to one shared Team
    ├── members ── own capture session each ─► proxy ─► vLLM / provider
    ├── worlds: board, spawn, task worlds (shared)       worlds and board shared across the copies
    └── one shared sandbox                               each member works in its own copy
└── verifier, once ─► reward (+ credit/<member>)       each copy graded on its own ─► mean | max | min | sum
                     │
                     └─► one TRL Rollout per team: trained members' turns, member by member
```

| Layer | Owns | Does not own |
|---|---|---|
| Harbor | task spec, sandboxes, Trial lifecycle, verifier | teams, tokens, training |
| OpenEnv (`harbor.swarm`) | the team episode: members, program, worlds, barrier, per-member capture, outcome, trainer session | task content, the learner |
| Legion | long-lived swarms, placement, msgboard Spaces | token capture, team grading for RL |
| TRL | advantages, batching, staleness, weight sync | anything about teams |

### Core abstractions

| Abstraction | What it is |
|---|---|
| `team(...)` / `TeamConfig` | Roles, program, board, worlds, spawn limits, budgets, hooks, barrier, outcome, deadline, engines. Validated once with every problem reported by key path. Presets are plain functions (`presets.lead_workers(workers=3)`). |
| `Role` | `count`, `prompt` (`{name}`, `{members}`, `{parent}`), `harness`, `engine`, `train`, `tools` (globs), `sandbox` (`main` / `own` / `none`), per-member `inputs`, `budget`, turn and token limits, request parameters. |
| Program | `async def program(team)`: `team.initial()`, `member.run(prompt)`, `member.start()`, `team.gather(...)`, `team.spawn(...)`, `team.post(...)`. Library programs: `concurrent`, `pipeline`, `rounds`. |
| `Team`, `Member` | One episode. A member has a capture session, a runtime, an inbox (delivered at its next turn boundary, never mid-turn), wait and wake, and a per-member tool override. |
| `World` | Shared state behind tools, one instance per team, in Legion's World API shape: `@tool` methods (sync or async; schemas from type hints and docstrings) or `manifest()` / `call()`. A tool may return `Spawn(...)` (start a member) or `Done(...)` (end the caller's turn). `snapshot()` goes to `/logs/agent/team/world-<name>.json` for the verifier, and `metrics()` feeds outcome terms. Built-ins: board, spawn, finish, sandbox (shell and files). |
| `TeamContext` | What a world may do to its team, with the program's own operations: spawn, fire, deliver, wait, set tools, read transcripts, watch parked members. Spawn limits, budgets and the deadline still apply. |
| Member runtime | `tool-loop` (host-side chat completions with a context guard and text tool-call parsing), `scripted` (tests), or any class `module:Class`. |
| Outcome | `reward` (the verifier, or with own copies `mean`, `max`, `min`, `sum`, or a function), `credit` (`equal`, `own`, `verifier_keys`, `none` or a function), and shaping `terms` over verifier keys and world metrics. |
| `run_team_rollout` | One episode → `TeamRolloutResult`: reward, credit, terms, per-member turns, events. It never raises into a trainer. |
| `TeamSessionFactory` | A loop-owning OpenEnv session per team, so `HarnessAsyncGRPOTrainer` trains teams. |
| CLI | `openenv harbor team presets / show / check / rollout`. `check` dry-runs a program with scripted members; `rollout --scripted-engine` runs a full episode with no model. |

### Invariants: what customisation cannot break

These sit underneath every hook, program and world:

- Every model call goes through a member's capture session.
- The team is graded once per copy, after the barrier, by the task's verifier. Nothing during the episode
  computes the reward (built-in worlds report results, never scores).
- The deadline and budgets are enforced by the runtime, not by prompts.
- A crashed member run, a failed model call or a copy whose sandbox never started leaves the team ungraded
  (`reward=None`). It never scores 0.
- Turns are exported member by member.
- Frozen members (`train=False`) are captured for evaluation and never enter the trace.

### Key design decisions

**D1. A team episode is one Harbor Trial with a host-side team agent.**
- **Chosen approach**: `TeamAgent` is an ordinary Harbor `BaseAgent`. Its `run()` runs the program, and
  returning from it is the submit barrier.
- **Rationale**: "graded once, after everyone is done" falls out of Harbor's own lifecycle with no Harbor change.
  Members are coroutines, not processes, so many teams share one host (48 concurrent three-agent teams in the
  Wide SEC run).
- **Trade-offs**: Harbor's installed agents (claude-code, opencode) cannot yet be team members; members run
  host-side. That is future work (below).

**D2. Sandbox binding is a per-role choice: `main`, `own` or `none`.**
- **Chosen approach**: `own` starts one Trial per member, all at once. Each Trial's `MemberAgent` lends its
  sandbox to one shared `Team`. The program starts when every copy is up, and each copy is graded by its own
  verifier. Grades come back as `<member>/<key>`, plus `credit/<member>` and an aggregate per key.
- **Rationale**: escape rooms, independent attempts and Legion experiments need a copy per agent. Wide SEC,
  SWE-style and organisation tasks need one shared artifact. A binding covers both without a second runtime.
- **Trade-offs**: mixing `main` and `own` in one team is rejected for now. Spawning a member with its own copy
  mid-episode would need a new Trial while the episode runs, and is not built yet.

**D3. One capture session per member; one TRL `Rollout` per team, ordered member by member.**
- **Chosen approach**: the capture proxy mints one session per member (the API key is the session id, so all
  teams share one proxy). The trace concatenates trained members' turns member by member.
- **Rationale**: TRL starts a new training row whenever a turn does not extend the last row's prefix, so each
  member's turns become its own rows. Interleaving would fork a row at every switch.
- **Trade-offs**: every row of a team shares the team's advantage unless the trainer uses `credit`.

**D4. Policy is code; YAML only as a loader.**
- **Chosen approach**: programs, routers, worlds, credit and barriers are Python callables, or `module:attr`
  references for pickling and the CLI. YAML is accepted for Legion `team.yaml` files and `--set` overrides.
- **Rationale**: a fixed menu (`schedule: concurrent | sequential | rounds`) did not cover debate, s3
  aggregation, lead-and-workers or organisations. Each would have needed a new keyword.
- **Trade-offs**: a team defined in Python must be importable to run on remote workers (no lambdas in
  `TeamSessionFactory`). Validation catches bad references before any sandbox starts.

**D5. Worlds are host-side, in Legion's World API shape, and may steer the team.**
- **Chosen approach**: one world instance per team in the rollout process. Its snapshot reaches the verifier
  through the sandbox, and a `TeamContext` lets it spawn, fire, message and wait on members.
- **Rationale**: heavy shared state (a search corpus) loads once per process, not once per sandbox. An
  organisation (Avalon-M1) becomes a world (`OrgWorld`) instead of new runtime mechanism. A Legion world class
  runs unchanged.
- **Trade-offs**: a task's world lives outside the task image. That is purer for training but less
  self-contained than an MCP server baked into the image. Open question 1.

**D6. Credit is a contract with the verifier.**
- **Chosen approach**: a verifier may write `credit/<member>` next to `reward`, and `credit="verifier_keys"`
  reads it. With own copies, `credit="own"` is each member's own grade. Anything else is a function.
- **Rationale**: the task knows who did what (it can read `/logs/agent/team/`). The trainer should not reach into
  environment-specific state.
- **Trade-offs**: tasks that want per-member credit must emit it.

### Training integration

`TeamSessionFactory` implements the loop-owning session contract that `HarnessAsyncGRPOTrainer` already
consumes:
- `create` finds the task by its instruction.
- `wait_for_completion` runs the team.
- `fetch_training_trace` returns trained members' turns.
- `verify` returns the team reward, with credit in its metrics.

No TRL change is needed. Learners that weight members (team GRPO, leave-one-out credit) read
`session.result.credit`.

### Legion compatibility

A Legion `team.yaml` loads as Legion runs it:

| Legion | Here |
|---|---|
| `agents.count`, `agents.roles.<r>.count` | roles, each with `sandbox: own` (Legion gives every agent its own Trial) |
| `team_file`, `role_file` | the role prompt, team text first, as Legion composes them |
| `resources.message_board` | the board world. Prompts that mention `legion-tool message_board.*` get a note mapping it to `post` / `read_board` |
| `limits.agent_max_turns`, `limits.run_timeout_seconds` | `max_turns`, `deadline_s` |
| `${VAR:-default}` | expanded as Legion's loader does |
| inference, workers, environment, task | reported and ignored; set them on the rollout call |
| sweep files, task lists | a clear error naming what to load instead |

The team reward is the mean over copies, and each agent's credit is its own grade. Two Legion changes let
Legion runs feed training directly; nothing here depends on them:

1. huggingface/legion#273: an opt-in `agent_header` on Legion's gateway, so a capture proxy can key sessions
   per agent.
2. huggingface/legion#274: an optional `team_verifier` hook, so a Legion run reports one team outcome.

Legion's World base class already imports only pydantic; a lighter distribution is a packaging choice for
Legion.

### Alignment with principles and invariants

| Principle or invariant | How this design relates |
|---|---|
| Minimize lifecycle deltas | One team definition runs in `check` (scripted), evaluation (hosted providers, text capture) and training (vLLM, token capture) unchanged |
| Be hands-on | Presets, runnable examples, and a no-model `rollout --scripted-engine` |
| Rewards inside the environment | The team reward is the task verifier's. Aggregating own copies, credit functions and terms over world metrics run after grading, outside the task: the same position as external reward augmentation, and stated as such |
| Agents cannot reset | Agents see only tools. `TeamContext` (spawn, fire, deliver) is available to world and program code, never exposed as an agent tool, and no tool can reset or regrade an episode |
| One env = one trajectory | One Trial (or one per own copy) is one team episode and one trainer sample. Teams are batched by running many, not by multiplexing |
| No credential exposure | Members reach the model through the capture proxy with a per-member session key. Sandboxes receive no inference keys, and sandbox commands run through Harbor's environment |
| **MCP as the agent tool standard** | **Deviation:** world tools are served host-side as function-calling tools (Legion's World API shape), not as MCP servers. A task's own MCP servers still work inside the sandbox. Exposing worlds over MCP is open question 1 |

## Examples

```bash
openenv harbor team presets                                  # 12 shapes: solo ... copies, organisation
openenv harbor team check lead-workers                       # dry run: roles, tools, member timeline
openenv harbor team rollout --task tasks/squares --team team --agents 2 \
    --scripted-engine squares_plan.yaml                      # full episode, Docker, no model
# ok  reward=1.000  members: agent1(3t), agent2(3t)  5s
openenv harbor team rollout --task rooms/agentescape-20-skeleton-0052d9e8 \
    --team legion/experiments/escape-room/team.yaml --llm-url $URL --model $MODEL
```

A team of your own:

```python
from openenv.harbor.swarm import Board, Budget, Role, team

async def build_then_review(t):
    *builders, reviewer = await t.initial()
    await t.gather(b.run() for b in builders)
    await reviewer.run("Check the builders' work in the sandbox and fix what is wrong.")

cfg = team(
    Role("builder", count=3, prompt="You are {name}. Split the work on the board."),
    Role("reviewer", train=False, engine="big"),                    # frozen, on another engine
    board=Board(visibility={"builder": ["builder", "reviewer"], "reviewer": ["builder"]}),
    program=build_then_review,
    engines={"big": {"llm_url": "http://big:8000/v1", "model": "Qwen/Qwen3.6-35B-A3B"}},
    budgets={"builder": Budget(tool_calls=30)},
)
```

Own copies and an organisation:

```python
escape = team(Role("agent", count=4, sandbox="own", tools=["bash", "post", "read_board"], nudge=None),
              board=True, finish_tool=False, reward="mean", credit="own")

org = presets.organisation(max_specialists=8, underhire_weight=0.05)   # CEO hires specialists
```

A task world, whose snapshot the verifier grades:

```python
class Market(World):
    @tool
    def quote(self, ticker: str) -> str:
        """Price of a ticker.

        Args:
            ticker: e.g. "ACME".
        """
        ...

    @tool
    def submit(self, agent) -> Done:
        """Hand in your book."""
        return Done("Submitted.")

    def snapshot(self):
        return {"books": self.books}

cfg = team(Role("trader", count=3), worlds=[W(Market, name="market")], board=True, credit="verifier_keys")
```

Training with TRL's stock trainer:

```python
factory = partial(TeamSessionFactory, tasks="tasks/", team="toy/team.py:split_team",
                  llm_url=VLLM_URL, model=MODEL, sandbox="hf-sandbox")
trainer = HarnessAsyncGRPOTrainer(model=MODEL, harness_session_factory=factory, args=config,
                                  train_dataset=TeamSessionFactory.dataset("tasks/", repeat=50))
```

## Validation

| Check | Result |
|---|---|
| Tests | 51 (45 unit; 6 on Docker: shared sandbox, own copies, frozen members, ungraded-not-zero, crashed member, TRL session contract) |
| Training end to end | 3-agent team, Qwen3-4B-Instruct, toy split-files tasks, 25 updates on HF Jobs (vLLM + HF Sandbox): on the same 32 tasks, mean team reward went from 0.27 to 0.48; 2,599 episodes, 0 infrastructure errors |
| Port of an existing swarm (Wide SEC) | 440/440 recorded episodes reproduced through a `WideSecWorld` and snapshot verifier (430 identical to the old path's replay; in the other 10, the old replay drifts on spawn order and the new path matches the recorded reward). Training through the new path tracked the old trainer for 12 updates (mean F1 0.489 vs 0.506, correlation 0.85) before a vLLM hang; the full run is pending |
| Legion | all 31 team specs in `legion/experiments` load. The escape room, live with 4 × Qwen3.8-27B in their own room copies: 4/4 escaped |
| Avalon-M1 organisation | scripted test of every tool; live on Qwen3.8-27B: plan, hire, report, quiescence wake-up, exit review, reward 1.0 |

The Wide SEC port depends on a private task library and lives outside this repository. It is summarised here
because it is the parity bar for "same rewards on the same episodes".

## Scope of the implementation PR

- `src/openenv/harbor/swarm/` (about 4,500 lines) and the `openenv harbor team` command (registered in `harbor.py`).
- Tests under `tests/envs/test_harbor_swarm_*`.
- `examples/harbor_swarm/`: squares (no-model run), toy split-files (training), escape room (Legion), organisation
  (Avalon-M1), `train.py`, and HF Jobs scripts (with a vLLM stall watchdog).
- A "Teams" section in the Harbor docs.

No existing API changes.

## Future work

- **Spawning an own-copy member mid-episode.** This means starting a new Trial while the episode runs, and is
  needed for Legion's spawn resource.
- **Harbor's installed agents as members.** This needs per-member `HOME` and log paths in a shared sandbox.
- **Per-tool-call reward events** (Avalon-M1) next to the verifier's one-shot reward.
- **Engine-sticky routing per team**, so a team's prompts share one prefix cache. This is complementary to
  multi-server session spreading (#1802).

## Alternatives considered

- **Use Legion as is and add capture.** This gives tokens but no team reward and no shared-sandbox teams. Legion's
  unit is a long-lived per-agent Trial with a controller, while an RL step needs many short teams graded once.
- **A team section in Harbor's task format.** Rejected: team shape is an experiment choice, and tasks should
  stay agent-agnostic (Legion makes the same choice).
- **One OpenEnv environment session per agent, grouped by a `team_id`** (Wide SEC v1). It works for one task,
  but the barrier, grading and credit become environment-specific code.

## Open questions

1. Host-side worlds (D5) or task MCP servers in the image as the recommended way to share state? Should worlds
   also be servable over MCP, to meet the MCP principle?
2. Should `credit/<member>` verifier keys become a documented Harbor reward convention?
3. Is mean the right default aggregate for own copies, or should it be required explicitly?
