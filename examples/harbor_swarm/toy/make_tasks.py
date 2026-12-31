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

"""Generate "split-files" tasks: normal Harbor tasks where a team only scores well if it splits the work.

Task k asks for 12 files /app/out/N.txt holding N*N + k (N = 1..12). The team in `team.py` gives each of three
agents 6 tool calls and only write_file / post / read_board / finish, so one agent can write at most 6 files
(reward 0.5) and three agents that all start at file 1 waste their budgets on the same files. Reward = files
correct / 12, from the task's own verifier. Each task passes `harbor run -a oracle` (1.0) and `-a nop` (0.0).

    python make_tasks.py --out tasks --n 32
"""

from __future__ import annotations

import argparse
from pathlib import Path

FILES = 12
TOML = """schema_version = "1.4"

[metadata]
description = "Toy team task: {files} files, too many for one agent's budget."

[agent]
timeout_sec = 900.0

[verifier]
timeout_sec = 60.0

[environment]
docker_image = "debian:bookworm-slim"
cpus = 1
memory_mb = 512
"""
INSTRUCTION = """Create {files} files in /app/out (create the directory if needed). For each N from 1 to {files}, the file
/app/out/N.txt must contain only the number N*N + {k} (for example /app/out/3.txt contains {ex}).
"""
TEST = """#!/bin/bash
# reward = files holding N*N + {k} / {files}
correct=0
for n in $(seq 1 {files}); do
  want=$((n * n + {k}))
  got=$(tr -d '[:space:]' < "/app/out/$n.txt" 2>/dev/null)
  [ "$got" = "$want" ] && correct=$((correct + 1))
done
mkdir -p /logs/verifier
echo "{{\\"reward\\": $(awk "BEGIN {{printf \\"%.4f\\", $correct / {files}}}"), \\"files_correct\\": $correct}}" > /logs/verifier/reward.json
"""
SOLVE = """#!/bin/bash
mkdir -p /app/out
for n in $(seq 1 {files}); do echo $((n * n + {k})) > "/app/out/$n.txt"; done
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="tasks")
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    for k in range(a.n):
        d = Path(a.out) / f"split-files-{k:03d}"
        for sub in ("tests", "solution"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        f = {"files": FILES, "k": k, "ex": 9 + k}
        (d / "task.toml").write_text(TOML.format(**f))
        (d / "instruction.md").write_text(INSTRUCTION.format(**f))
        (d / "tests" / "test.sh").write_text(TEST.format(**f))
        (d / "solution" / "solve.sh").write_text(SOLVE.format(**f))
        (d / "tests" / "test.sh").chmod(0o755)
        (d / "solution" / "solve.sh").chmod(0o755)
    print(f"wrote {a.n} tasks to {a.out}")


if __name__ == "__main__":
    main()
