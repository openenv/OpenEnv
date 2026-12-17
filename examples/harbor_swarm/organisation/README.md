# Organisation: Avalon-M1's agent organisation on any Harbor task

`presets.organisation()` reproduces the organisation harness of Avalon-M1 (General Reasoning, 2026,
section 2.1 and appendix B):

- A CEO designs the organisation in plan mode, then hires specialists (a role title, a job description and
  the environment tools they get). At most `max_specialists` can be on the payroll at once, and the CEO
  fires and retools them.
- Everyone shares the workspace (the task sandbox), `#general` plus topic channels, direct messages, an
  archive of documents, and each other's traces (`#self`, `#<name>`).
- Mail reaches an agent at its next turn. Agents park on `WaitForMessages`, and when the last live
  specialist parks the CEO is woken with a quiescence marker.
- The episode ends with the CEO's final message, after it fires the remaining specialists with exit
  reviews. One collective reward covers everyone.

```
CEO ── plan mode: WritePlan, ExitOrgPlanMode
 ├─ HireOrgAgent("Data Engineer", ..., tools=["bash"])   ─► SageSchopenhauer  (starts at once)
 ├─ HireOrgAgent("Analyst", ...)                          ─► TealKant
 ├─ CreateChannels, SendMessage, WaitForMessages ◄── reports, @mentions, quiescence
 └─ final message ─► exit reviews (FireOrgAgent ...) ─► verifier, once ─► collective reward
channels: full | light (preview) | muted (@mention still reaches)   archive   traces   todo lists
```

Tool names follow Avalon-M1's table 1: `EnterOrgPlanMode`, `WritePlan`, `ExitOrgPlanMode`,
`HireOrgAgent`, `FireOrgAgent`, `UpdateOrgAgentTools`, `CreateChannels`, `PostToChannel`,
`ListChannels`, `ViewChannelMessages`, `SearchChannelMessages`, `SetChannelSubscription`,
`ReactToMessage`, `SendMessage`, `WaitForMessages`, `ReportToCEO`, `ListArchive`, `ViewArchiveFile`,
`WriteToArchive`, `EditArchiveFile`, `MoveArchiveFile` and `TodoWrite`.

## Run

```bash
openenv harbor team rollout --task examples/harbor_swarm/tasks/squares --team organisation \
    --llm-url https://router.huggingface.co/v1 --model "Qwen/Qwen3.8-27B:deepinfra" \
    --api-key "$HF_TOKEN" --capture-level text --purpose eval
```

```python
from openenv.harbor.swarm import presets
cfg = presets.organisation(max_specialists=3, underhire_weight=0.05)   # size it in Python; Avalon's penalty
```

## Rewards and training

The team reward is the task verifier's, shared by every agent's tokens (Avalon's collective reward). The
world's `metrics()` reach the outcome as `org/<key>`: `hired`, `peak_live`, `underhire`, `posts`, `dms`,
`reports`, `archive_docs` and `exit_reviews`. That makes Avalon's underhire penalty one outcome term:
`underhire_weight` times the unused payroll slots at the peak. Trained, CEO and specialists share one set
of weights, so specialisation comes from context, as in Avalon. Pass `train_specialists=False` to freeze
specialists on another engine.

What differs from Avalon:

- Context compaction is the member runtime's job: the tool loop has a context guard, not two-tier
  compaction.
- Rewards come from the verifier once, not from per-tool-call reward events.
- The per-token penalties (malformed calls, tool errors) belong to the learner. The rollout reports the
  counts.
