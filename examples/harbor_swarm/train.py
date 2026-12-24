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

"""Swarm RL on Harbor tasks with TRL's stock `HarnessAsyncGRPOTrainer`. Nothing in TRL is changed.

One GRPO sample is one team episode (`TeamSessionFactory`): every trained member's turns become training rows,
and the team reward from the task's verifier is the reward of each of them. A group is `--num-generations`
teams on the same task.

    python train.py --tasks toy/tasks --team toy/team.py:split_team --model Qwen/Qwen3-1.7B \\
        --vllm-url http://127.0.0.1:8000 --sandbox daytona --output runs/split-files
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, help="a directory of Harbor tasks")
    ap.add_argument("--team", required=True, help="preset, file.py:fn or module:fn")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="team override key=value")
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-name", default="", help="the model name vLLM serves (default: --model)")
    ap.add_argument("--vllm-url", required=True)
    ap.add_argument("--sandbox", default="docker")
    ap.add_argument("--output", required=True)
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("--num-generations", type=int, default=8, help="teams per task (the GRPO group)")
    ap.add_argument("--concurrent", type=int, default=16, help="teams in flight")
    ap.add_argument("--repeat", type=int, default=50, help="passes over the task set in the dataset")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-staleness", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--token-budget", type=int, default=32768)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--report-to", default="none")
    a = ap.parse_args()

    from trl import AsyncGRPOConfig
    from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer

    from openenv.harbor.swarm.session import TeamSessionFactory

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    factory = partial(TeamSessionFactory, tasks=a.tasks, team=a.team, overrides=a.overrides or None,
                      llm_url=a.vllm_url.rstrip("/") + "/v1", model=a.served_name or a.model, sandbox=a.sandbox,
                      purpose="train", trials_dir=str(out / "trials"), log_path=str(out / "episodes.jsonl"))
    factory(sampling={"temperature": a.temperature})  # validate the team and tasks before any GPU work
    config = AsyncGRPOConfig(
        output_dir=str(out), run_name=out.name, num_generations=a.num_generations, temperature=a.temperature,
        max_completion_length=1024, token_budget=a.token_budget, per_device_train_batch_size=1,
        gradient_accumulation_steps=a.grad_accum, max_steps=a.updates, learning_rate=a.lr,
        lr_scheduler_type="constant", warmup_steps=0, weight_decay=0.0, max_grad_norm=1.0, epsilon=0.2,
        epsilon_high=0.28, max_staleness=a.max_staleness, max_concurrent_rollouts=a.concurrent,
        vllm_server_base_url=a.vllm_url, bf16=True, gradient_checkpointing=True, logging_steps=1,
        save_strategy="steps", save_steps=a.save_steps, save_only_model=True, report_to=a.report_to,
        log_completions=True, num_completions_to_print=1, rollout_worker_timeout=1800.0, seed=0,
    )
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    trainer = HarnessAsyncGRPOTrainer(model=a.model, harness_session_factory=factory, args=config,
                                      train_dataset=TeamSessionFactory.dataset(a.tasks, repeat=a.repeat))
    trainer.train()
    getattr(trainer, "end", lambda: None)()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
