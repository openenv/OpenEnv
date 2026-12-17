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

"""Launch a team training run (train.py) on HF Jobs: vLLM on GPU 0, TRL's HarnessAsyncGRPOTrainer on the rest,
team sandboxes on HF Sandbox (or Daytona with DAYTONA_API_KEY set).

This checkout's OpenEnv package and example go to your bucket (`code/harbor-swarm-<stamp>`), mounted read-only at
/src; outputs sync to `<bucket>/harbor-swarm/<name>`. Without `--submit` it prints the job spec and does nothing.

    HF_TOKEN=... python launch.py --name split-files-1 --namespace <user> --bucket <user>/<bucket> --submit -- \
        --tasks toy --team examples/harbor_swarm/toy/team.py:split_team --model Qwen/Qwen3-4B-Instruct-2507
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TRAIN_IMAGE = "huggingface/trl@sha256:8433cde7eaf3b289f3daffdaefcab6bb71499ca1ff59dc5d05abba7a71603a58"


def bundle(tmp: Path) -> None:
    oe = tmp / "OpenEnv"
    for rel in ("pyproject.toml", "README.md", "LICENSE"):
        if (REPO / rel).exists():
            (oe / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / rel, oe / rel)
    shutil.copytree(REPO / "src", oe / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "examples" / "harbor_swarm", oe / "examples" / "harbor_swarm",
                    ignore=shutil.ignore_patterns("__pycache__", "tasks", "runs"))
    leaked = subprocess.run(["grep", "-rIlE", r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|dtn_[A-Za-z0-9]{20,}",
                             str(tmp)], capture_output=True, text=True).stdout.strip()
    if leaked:
        raise SystemExit(f"refusing to publish files that look like they hold a token: {leaked}")


def main() -> None:
    argv = sys.argv[1:]
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--namespace", required=True, help="the HF user or org that runs the job")
    ap.add_argument("--bucket", required=True, help="an HF bucket you can write, e.g. <user>/swarm-runs")
    ap.add_argument("--flavor", default="h200x2")
    ap.add_argument("--timeout", default="3h")
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args(argv)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("set HF_TOKEN (a token that can run jobs and write the bucket)")
    secrets = {"HF_TOKEN": token}
    for k in ("DAYTONA_API_KEY", "DAYTONA_API_URL"):
        if os.environ.get(k):
            secrets[k] = os.environ[k]
    code = f"code/harbor-swarm-{time.strftime('%Y%m%dT%H%M%S')}"
    spec = {"image": TRAIN_IMAGE, "command": ["bash", "/src/OpenEnv/examples/harbor_swarm/jobs/train.sh", a.name, *rest],
            "flavor": a.flavor, "timeout": a.timeout, "namespace": a.namespace,
            "env": {"PYTHONUNBUFFERED": "1", "OUT_BUCKET": a.bucket}}
    print(json.dumps({**spec, "secrets": sorted(secrets), "code": f"{a.bucket}/{code}",
                      "outputs": f"{a.bucket}/harbor-swarm/{a.name}"}, indent=2))
    if not a.submit:
        return
    from huggingface_hub import Volume, run_job

    with tempfile.TemporaryDirectory() as tmp:
        bundle(Path(tmp))
        subprocess.run(["hf", "buckets", "sync", tmp, f"hf://buckets/{a.bucket}/{code}", "--format", "quiet"],
                       check=True)
    volumes = [Volume(type="bucket", source=a.bucket, mount_path="/src", read_only=True, path=code)]
    job = run_job(**spec, volumes=volumes, secrets=secrets, token=token)
    print(job.url)


if __name__ == "__main__":
    main()
