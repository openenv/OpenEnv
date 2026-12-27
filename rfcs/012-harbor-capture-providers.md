# RFC: Harbor capture purpose, provider fidelity and live-session ownership

**Status**: In Review
**Created**: 2026-09-16
**Authors**: @adithya-s-k
**RFC ID**: 012

## Summary

This addendum defines the evaluation and training APIs implemented in Harbor integration PR #1036. It extends RFC 005 and the capture design in [RFC 006 / PR #941](https://github.com/openenv/OpenEnv/pull/941). Its change to RFC 006 decision D2 is explicit: hosted providers are supported for **evaluation**, while training export still requires exact engine tokens and processed log probabilities. Endpoint reachability is not training certification.

## Motivation

One long-lived environment serves multiple harnesses, sandboxes and inference endpoints. A hosted evaluation, a trainer-controlled rollout and a playground user can overlap. Capture purpose, upstream credentials, sampling policy and live traces must remain scoped to their own session. Prompt rewrites must not silently replace sampled tokens with re-tokenized text or fabricated log probabilities.

## Design

### Purpose and provider

`purpose` is `eval`, `train`, or legacy `auto`. An explicit evaluation remains evaluation even if its endpoint exposes tokens; training export rejects it. Explicit training fails when the endpoint cannot supply engine token capture. `auto` retains capability-based selection for existing clients.

The upstream descriptor adds `provider` (`openai`, `anthropic`, `hf`, `vllm`). Client caching includes the provider, endpoint, requested model, authentication header and credential identity. A session's credentials never become another session's defaults. Native Anthropic requests preserve signed blocks and supported metadata; cross-protocol conversion rejects semantics it cannot preserve.

`sampling` selects the training distribution and requires a positive finite temperature, full-vocabulary sampling and neutral unsupported penalties. Capture stores requested and submitted policies separately. A changed effective training policy is fatal. `eval_sampling` is an optional, validated override available only for explicit evaluation. Invalid combinations fail before sandbox allocation.

A server-side session may set a positive integer `metadata["max_output_tokens"]` before forwarding. Capture caps it at the server limit and validates it before inference. This lets one shared service reserve different output budgets for training and evaluation without mutating global configuration. The hook is not a client credential or a way to raise the server ceiling.

### Exact training contract

`openenv.harbor.contract.to_trace_entries` is the authoritative Harbor reader. The environment wrapper imports it, and the UI download uses `export_training_contract`, schema version 1. Each eligible entry contains engine `prompt_token_ids`, sampled `completion_token_ids`, aligned `per_token_logps`, and a `loss_mask` spanning prompt plus completion. Prompt positions are zero; partial completion masks survive export. Token IDs are nonnegative integers and supervised log probabilities are finite and nonpositive. Missing sampled probabilities are never filled with zeros.

Token-level sessions can request the sampler's top candidates with `top_logprobs` (default `0`). When available, `per_token_top_logps` carries one mapping from engine token IDs to log probabilities per completion token. Exporters omit the field when the session has no top-candidate data.

Evaluation and fatal capture findings reject training export. Auxiliary calls, discarded retries and ineligible turns cannot gain supervision in the downloadable audit. A zero verifier reward remains a valid grade; missing or failed grading remains distinguishable from zero. The trainer owns advantages, weighting, batching, staleness and weight synchronization. More captured rows do not imply fair rollout weighting or a memory-safe batch.

### Streaming and session ownership

Upstream responses are buffered to preserve complete capture, then replayed as protocol-compatible SSE. Keepalive comments maintain delayed connections without adding model output or captured tokens. Fast errors retain their HTTP status. After headers are sent, late errors use an error event in the caller's protocol. Disconnects cancel pending inference capture.

`run_rollout(..., on_session_created=callback)` reports only that rollout's session ID. A live UI follows this callback, never the difference between shared registry listings. The callback is local process state, not an HTTP or MCP request field. A callback failure returns a failed rollout and releases its session. Session creation precedes sandbox setup, so the UI does not claim a ready sandbox solely because a session exists.

### Qualification and profiles

A versioned external evidence report supplies stable, experimental and unstable classifications for the recorded provider/model/adapter combination. No report means unqualified; the UI requires an explicit experimental opt-in. Recorded evidence does not qualify a newly entered endpoint or pin installed agent versions. `harness_profile` selects an explicitly supported ACP or NeMo workflow on a local seam copy, without mutating global defaults. Unknown profiles fail.

### Sandbox supervision

Harbor stops a trial's sandbox in `Trial._finalize`. `openenv.harbor.supervisor` covers what that cannot: a signal that ends the process, provider throttling of creation, and a cancellation that abandons a start mid-flight. `run_rollout` adopts each trial into one process-wide supervisor, which wraps that trial's `agent_environment.start/stop` rather than replacing Harbor's lifecycle.

`OPENENV_HARBOR_MAX_SANDBOX_STARTS` caps how many sandboxes may be starting at once, across every event loop in the process. Unset or `0` is uncapped. It is separate from `MAX_CONCURRENT_ENVS`: a rollout holds a creation slot only while its sandbox starts, so rollout concurrency can stay above what a provider accepts for creation.

The supervisor owns exactly the sandboxes whose start it ran and has not yet stopped. Cleanup stops only those, never by listing or labels, so other processes' sandboxes are untouched. It is safe to call repeatedly and concurrently with Harbor's own stop: each sandbox is stopped once, on the loop that started it. A cancelled start is not abandoned; it completes, and stop waits for it (up to 120 s) before deleting. That wait also applies after Harbor's own start timeout, which delays a hung start's teardown rather than racing it.

On the first sandbox start from the main thread, handlers for SIGINT and SIGTERM are installed over whatever is there, including a server's. A signal stops owned sandboxes (bounded at 180 s: the 120 s wait for an in-flight start, then 60 s to stop), restores the previous handler and re-raises the signal to it, so default termination, `KeyboardInterrupt` and server shutdown behave as before. A second signal skips the wait. A process that starts sandboxes only from worker threads calls `install_signal_handlers()` itself; the Harbor server does so at app startup, since its UI runs each rollout in a worker thread, and a signal then stops those sandboxes on their own loops. Separate verifier environments and sandboxes on an already-closed loop are out of scope.

### Text-level SFT export

The training contract above is token-level and refuses evaluation rollouts. A second export is text-level: `openenv.harbor.sft.export_sft` (and `openenv harbor export-sft`) turns a rollout into one conversational row, the agent's last request (`request_messages`, `request_tools`) plus its reply. Supervised fine-tuning needs that conversation, not engine tokens, so this export accepts `eval` rollouts against hosted providers as well as `train` ones, and never reads token fields. It does not weaken the token contract: an `eval` rollout still cannot produce a `TrainingTrace`.

The row comes from the capture graph's labels. Discarded retries are never the row, and neither are auxiliary calls the capture gives a sequence of their own. An auxiliary node inside an agent sequence is masked at token level for training, a label a text row can't carry, so it stays in the turn list. Rollouts with an unusable capture (a `[FATAL]` finding or a trace mismatch) are skipped. Tool-call arguments are parsed into dicts, since chat templates iterate over them. Each row keeps the rollout's reward and named rewards. Filtering stays the caller's decision (`min_reward`), in line with RFC 006: the recorder labels and exports, it doesn't decide which rollouts train.

## Examples

```python
# Server-side rollout with exact training capture.
result = await run_rollout(
    task_dir=task_dir, harness="opencode", sandbox="daytona",
    registry=capture.registry, intercept_url=public_capture_url,
    model=model, trials_dir=trials_dir, upstream=upstream,
    capture_level="tokens", purpose="train",
    sampling={"temperature": 0.8, "top_p": 1.0, "top_k": -1},
    on_session_created=live_session_queue.put_nowait,
)

# Consumer and UI share the same validator and mask semantics.
entries = to_trace_entries(result)
contract = export_training_contract(result)
```

A hosted evaluation can still become supervised data, with no training contract involved:

```python
from openenv.harbor.sft import export_sft

rows, stats = export_sft(results, min_reward=1.0)  # one {messages, tools, reward, ...} per solved rollout
```

For a hosted evaluation, select its provider and use `purpose="eval"`, with no training sampling policy. Consume the verifier reward and captured messages; do not request a training contract.

## Validation and trade-offs

Deterministic tests cover invalid policies, exact masks/logprobs, provider conversion, signed content, SSE keepalives and disconnects, concurrent live-view ownership, cleanup and qualification filtering. Live provider smoke evidence is bounded by the tested tasks and versions. Optimizer replay is recorded separately from weight synchronization and reward-based learning. Buffering favors capture integrity over first-token latency; lossless prompt forks favor retention over row count.

This proposal preserves reset/step/state and the server/client boundary. It adds no trainer or tokenizer dependency to capture. Consolidating older environment-specific interceptors and implementing rollout-normalized trainer weighting remain separate work.
