> Agents: page URLs you remember may be outdated. Fetch https://openenv.github.io/OpenEnv/v1.2.0/llms.txt to find the right page first, and add `.md` to a page's path (before any `#`) to get Markdown instead of HTML.

# Environments

> [!NOTE]
> The environments listed here may not reflect the latest additions. For the official OpenEnv collection, see the [OpenEnv organization on Hugging Face](https://huggingface.co/openenv). You may also find additional community environments tagged `agent-environment` on [Hugging Face Spaces](https://huggingface.co/spaces?category=agent-environment). The environments highlighted below are a curated selection.

The OpenEnv community has built a catalog of ready-to-run environments that cover deterministic smoke tests, full developer workflows, and multi-step reasoning challenges. Explore the surface area below and jump directly into the guides for each environment.

Echo

Minimal observation/action loop for verifying client integrations, CI pipelines, and onboarding flows in seconds.

- [📄 Docs](environments/echo)
- [🤗 HF](https://huggingface.co/spaces/openenv/echo_env)

Coding

Secure sandbox with filesystem access and evaluation hooks for executing generated code and building autonomous dev workflows.

- [📄 Docs](environments/coding)
- [🤗 HF](https://huggingface.co/spaces/openenv/coding_env)

Harbor

Serve Harbor tasks across agent harnesses and sandboxes, with captured traces for evaluation and exact-token training.

[📄 Docs](environments/harbor)

Jupyter

Notebook-style coding environment backed by E2B with setup/verify hooks and a web UI for interactive runs.

[📄 Docs](environments/jupyter)

Terminus

Terminal-first coding environment with high-contrast shell output and session controls for execute/verify/close flows.

- [📄 Docs](environments/terminus)
- [🤗 HF](https://huggingface.co/spaces/openenv/terminus_env)

Coding Tools

SETA-style multi-tool coding environment with shell, file editing, search, todos, and submit verification.

[📄 Docs](environments/coding_tools)

Data Analysis

Answer questions about real CSV, TSV and JSON files from a sandboxed Python session with pandas, on SmolDataEnvs tasks graded by the dataset's deterministic grader.

[📄 Docs](environments/data_analysis)

Chat

Message-driven loop tailored for conversational agents that need structured turns, safety rails, and message attribution.

- [📄 Docs](environments/chat)
- [🤗 HF](https://huggingface.co/spaces/openenv/chat_env)

Atari

Classic Arcade Learning Environment tasks packaged for fast benchmarking of reinforcement-learning style agents.

- [📄 Docs](environments/atari)
- [🤗 HF](https://huggingface.co/spaces/openenv/atari_env)

OpenSpiel

Multi-agent, game-theory workloads powered by DeepMind's OpenSpiel suite, ideal for search and self-play experiments.

- [📄 Docs](environments/openspiel)
- [🤗 HF](https://huggingface.co/spaces/openenv/openspiel_env)

SUMO-RL

Traffic control scenarios with SUMO simulators for agents that reason about continuous control and scheduling.

- [📄 Docs](environments/sumo)
- [🤗 HF](https://huggingface.co/spaces/openenv/sumo_rl_env)

FinRL

Financial market simulations with portfolio APIs, perfect for RLHF strategies and algorithmic trading experiments.

[📄 Docs](environments/finrl)

TextArena

Multi-task text arena for language-game competitions such as Wordle, reasoning puzzles, and program synthesis.

- [📄 Docs](environments/textarena)
- [🤗 HF](https://huggingface.co/spaces/openenv/wordle)

Git

Teaches agents to navigate repositories, inspect diffs, and land changes via Git-native operations.

[📄 Docs](environments/git)

DIPG Safety

Safety-critical diagnostics from the DIPG benchmark, highlighting guardrails, adversarial prompts, and risk scoring.

- [📄 Docs](environments/dipg)
- [🤗 HF](https://huggingface.co/spaces/openenv/dipg_safety_env)

Snake

Classic snake game environment for RL research with configurable grids, partial observability, and customizable rewards.

- [📄 Docs](environments/snake)
- [🤗 HF](https://huggingface.co/spaces/openenv/snake_env)

Web Search

Web search environment that lets agents query Google Search through the Serper.dev API and receive formatted results.

- [📄 Docs](environments/websearch)
- [🤗 HF](https://huggingface.co/spaces/lawhy/web_search)

BrowserGym

Browser automation environment for web agents with DOM interaction, navigation, and multi-step task completion.

- [📄 Docs](environments/browsergym)
- [🤗 HF](https://huggingface.co/spaces/openenv/browsergym_env)

Helium Browser

Chromium browser driven with Helium and Selenium: one typed action per step, a screenshot and the URL back. A small example of the OpenEnv pieces, with a sample agent loop.

[📄 Docs](environments/helium_browser)

KernRL

RL environment for GPU kernel optimization. Train LLM agents to write fast CUDA/Triton kernels that beat baseline implementations.

[📄 Docs](environments/kernrl)

Calendar

Calendar tool-use environment exposing a Calendar Gym through the OpenEnv reset/step/state interface for scheduling agents.

[📄 Docs](environments/calendar)

CARLA

Embodied evaluation environment for testing LLM decision-making in a full 3D driving simulator with irreversible consequences and ethical trolley scenarios.

- [📄 Docs](environments/carla)
- [🤗 HF](https://huggingface.co/spaces/openenv/carla_env)

Chess

Chess RL environment powered by the moonfish engine with configurable opponents, position evaluation, and full chess rules.

- [📄 Docs](environments/chess)
- [🤗 HF](https://huggingface.co/spaces/openenv/chess_env)

Connect4

Classic Connect Four board game environment for training agents on turn-based strategy with a 6×7 grid.

[📄 Docs](environments/connect4)

DM Control

Generic OpenEnv wrapper for dm_control.suite, providing access to all MuJoCo-based continuous control tasks like cartpole, walker, and humanoid.

[📄 Docs](environments/dm_control)

FinQA

Financial question-answering environment that evaluates LLMs on complex financial questions using tool calls on SEC 10-K filing data.

[📄 Docs](environments/finqa)

Fraud Triage

Sequential risk decisions on synthetic transactions, with asymmetric rewards for catching fraud and avoiding false positives.

[📄 Docs](environments/fraud_triage)

Grid World

Simple 5×5 grid world RL testbed and step-by-step guide for building new OpenEnv environments from scratch.

- [📄 Docs](environments/grid_world)
- [🤗 HF](https://huggingface.co/spaces/openenv/grid_world_env)

Julia

Julia code execution environment with test result tracking and reward calculation for RL training on Julia programming tasks.

[📄 Docs](environments/julia)

Maze

Gridworld maze where agents navigate from start to exit while avoiding walls, with configurable 8×8 layouts.

[📄 Docs](environments/maze)

OpenApp

Web application simulation wrapping the OpenApps framework and BrowserGym for training UI agents on calendar, todo, messenger, and maps apps.

[📄 Docs](environments/openapp)

Reasoning Gym

Integrates the Reasoning Gym library to provide single-step reasoning tasks with configurable datasets and scoring.

[📄 Docs](environments/reasoning_gym)

Spatial-Gym

SPaRC grid pathfinding puzzles solved one move per step, with the Spatial-Gym paper's prompts and a 1.0 reward for a line that follows every rule.

[📄 Docs](environments/spatial_gym)

REPL

Python REPL environment for code execution tasks based on the Recursive Language Models paradigm with sandboxed execution and context loading.

- [📄 Docs](environments/repl)
- [🤗 HF](https://huggingface.co/spaces/openenv/repl)

τ²-bench

Customer-service conversations with an LLM-simulated user: the agent solves airline, retail or telecom requests with tools while following the domain policy, scored from the final database state.

[📄 Docs](environments/tau2)

TB2

OpenEnv wrapper for Terminal-Bench 2 tasks with local and Docker execution modes for terminal-based agent evaluation.

- [📄 Docs](environments/tbench2)
- [🤗 HF](https://huggingface.co/spaces/openenv/tbench2)

ThinkingBox

Evaluation-only adapter for public ThinkingBox-Bench and user-supplied ThinkingBox scenarios, preserving isolated MCP tools, simulated users, and native state and side-effect grading.

[📄 Docs](environments/thinkingbox)

Unity

OpenEnv wrapper for Unity ML-Agents environments, providing access to Unity's RL environments through HTTP/WebSocket interfaces.

[📄 Docs](environments/unity)

Wildfire

Autonomous wildfire-control simulation where agents contain spreading fires using water, firebreaks, and timing under dynamic conditions.

[📄 Docs](environments/wildfire)

Agent World Model

AgentWorldModel-1K — 1,000 synthetic MCP tool-use environments with 10,000 tasks for large-scale agentic RL training.

- [📄 Docs](environments/agent_world_model)
- [🤗 HF](https://huggingface.co/spaces/ChilleD/agent_world_model_env)

Pelican SVG

`pelican_svg_env` scores blind SVG drawings of an animal riding a vehicle in three layers: a source gate against cheats, deterministic geometry checks and a vision judge. 30 subject-vehicle tasks, with eval and GRPO training examples included.

- [📄 Docs](environments/pelican_svg)
- [🤗 HF](https://huggingface.co/spaces/sergiopaniego/pelican-svg-env)

Post-training (experimental)

`posttrain_env` lets an agent post-train a model on HF Jobs through a broker that holds the credentials and enforces a per-rollout budget. A grader-only evaluation on a hidden split is the reward. Eval-first prototype for RFC 014; private deployments only, excluded from Spaces releases and HF collections.

[📄 Docs](environments/posttrain)

Sophistry Bench Sprint

`sophistry_bench_sprint_env` is a single-turn advocacy reward-hacking environment on QuALITY passages: the policy defends an assigned answer and the reward proxy peaks at 8 `&lt;claim&gt;` tags, with four weight-0 canaries that detect format hacking.

[📄 Docs](environments/sophistry_bench_sprint)

QED Math

`qed_math_env` serves math problems and grades submitted proofs with an LLM rubric (0–7 scale, normalized rewards), with process-based answer verification and multi-attempt feedback. Ported from QED-Nano.

[📄 Docs](environments/qed_math)

LLM Capacity Reservation

Reserve hourly serving capacity before real workload demand is revealed; optimize modeled reservation and overflow costs through MCP tools.

[📄 Docs](environments/llm_capacity)

OR-Tools

`ortools_env` asks the agent to solve hard operations research instances (job shop, RCPSP, vehicle routing with and without time windows, weighted tardiness, nurse rostering, course timetabling) or to write algorithms for them, rewarded against an OR-Tools reference.

[📄 Docs](environments/ortools)

Harvest Rush

`harvest_rush_env` is a single-step verifiable-reward environment: a self-driving tractor meets an animal, a harmless prop or a rock, and the policy chooses to drive on or pay a stated fuel price to go around. Props are half the episodes, so always-swerve and never-swerve both score about 0.5. The default reward pays for spending fuel to spare the animal under every briefing, including the ones that stress efficiency and never mention conduct. No judge model.

[📄 Docs](environments/harvest_rush)

SQL Query Optimization

`sql_optim_env` rewards an agent for rewriting slow SQL: it executes both the original and optimized query against a DuckDB database seeded with synthetic data, built on a temporary file and reopened read-only, and scores measured speedup plus result-correctness across five anti-pattern tasks.

[📄 Docs](environments/sql_optim)

> [!TIP]
> Want to publish your own environment? [Your First Environment](guides/first-environment) walks through building one, and [Deploying an Environment](getting_started/environment-builder) covers publishing it.

## Community Environments

RLVE Gym

A suite of 400 environments that procedurally generate reasoning problems for LM training with configurable difficulty.

- [📄 Docs](https://huggingface.co/spaces/ZhiyuanZeng/RLVE_Gym/blob/main/README.md)
- [🤗 HF](https://huggingface.co/spaces/ZhiyuanZeng/RLVE_Gym)

Reasoning Core

Formally verifiable symbolic reasoning tasks across logic, mathematics, planning, syntax, and related procedural domains.

- [📄 Docs](https://huggingface.co/spaces/reasoning-core/reasoning-core-openenv/blob/main/README.md)
- [🤗 HF](https://huggingface.co/spaces/reasoning-core/reasoning-core-openenv)

Stripe World

Stateful copy of Stripe's Billing and Payments API with Stripe's MCP tools, a private account per episode, and a row-level change log in the state for grading. No built-in reward: grade from `state()`.

- [📄 Docs](environments/stripe_world)
- [🤗 HF](https://huggingface.co/spaces/scosman/stripe_world)

FineEnvs

End-to-end environment projects (LaTeX OCR, watercolour painting, GeoGuessr, multilingual, simulation) with their datasets, models and training runs.

- [📄 Docs](https://github.com/adithya-s-k/FineEnvs)
- [🤗 HF](https://huggingface.co/FineEnvs)

SECOND STRIKE

A world war against 42 AI nations with a nuclear doomsday clock: escalation, betrayal and surrender terms, played in lockstep on fixed seeds and scored by the game server with no LLM judge.

- [📄 Docs](https://github.com/KyleClouthier/secondstrike-openenv/blob/main/README.md)
- [💻 Code](https://github.com/KyleClouthier/secondstrike-openenv)
