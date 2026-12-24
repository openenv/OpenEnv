# Escape room: Legion's AgentEscapeBench swarm

Reproduces Legion's `experiments/escape-room`: four agents each solve their own copy of one
AgentEscapeBench room and share findings on a board. A copy is won only by a correct
`escape submit-answer` within 500 puzzle actions.

```
team (one board, shared)
├── agent1 ── its own Harbor Trial: room copy 1 (agent shell + puzzle server + worker) → graded 0/1
├── agent2 ── room copy 2 → graded 0/1
├── agent3 ── room copy 3 → graded 0/1
└── agent4 ── room copy 4 → graded 0/1
team reward = mean of the four grades; each agent's credit = its own grade
```

This is `sandbox="own"`: one Trial per member, all built at once. The program starts when every copy is up,
and each copy's own verifier grades it afterwards.

## Needs

- Docker with Compose. Rooms are three containers, so HF Sandboxes cannot run them.
- An `HF_TOKEN` with read access to the private dataset `HuggingFaceSwarms/AgentEscapeBench`.

## Run

```bash
python fetch.py --out rooms agentescape-20-skeleton-0052d9e8      # Legion's room (1.4 MB)

# the Python team
openenv harbor team rollout --task rooms/agentescape-20-skeleton-0052d9e8 \
    --team examples/harbor_swarm/escape_room/team.py:escape_team \
    --llm-url https://router.huggingface.co/v1 --model "Qwen/Qwen3.8-27B:deepinfra" \
    --api-key "$HF_TOKEN" --capture-level text --purpose eval --set roles.agent.request.reasoning_effort=low

# or Legion's own spec, unchanged
openenv harbor team rollout --task rooms/agentescape-20-skeleton-0052d9e8 \
    --team path/to/legion/experiments/escape-room/team.yaml --llm-url ... --model ...
```

Legion's `team.yaml` loads as the same team: `agents.count` becomes four own-sandbox members,
`message_board` the board, `prompts/team.md` the prompt, and `agent_max_turns` / `run_timeout_seconds`
the turn limit and deadline. Infrastructure keys (inference, workers) are reported and ignored; set them on
the rollout call.

## Train

Against vLLM (`--capture-level tokens`), each episode is one TRL sample with four rows. Each row is rewarded
by the team mean, or by the agent's own grade under `credit="own"`. `python fetch.py --pattern
'agentescape-20-*' --limit 32` gives a training set; `TeamSessionFactory(tasks="rooms/",
team="escape_room/team.py:escape_team", sandbox="docker")` trains on it with the stock
`HarnessAsyncGRPOTrainer`, as in `../train.py`.
