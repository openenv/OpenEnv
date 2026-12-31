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

"""Download AgentEscapeBench rooms (Harbor tasks) from the Hub.

The dataset `HuggingFaceSwarms/AgentEscapeBench` is private: `HF_TOKEN` needs read access. Each room is a
Harbor task (docker-compose: agent shell, puzzle server, execution worker; a separate verifier), so it runs
on local Docker; HF Sandboxes cannot run multi-container rooms.

    python fetch.py --out rooms agentescape-20-skeleton-0052d9e8        # Legion's room
    python fetch.py --out rooms --pattern 'agentescape-20-*' --limit 16  # a set for training
"""

from __future__ import annotations

import argparse
import fnmatch
from pathlib import Path

REPO = "HuggingFaceSwarms/AgentEscapeBench"
REVISION = "eeccfb09a986db1670b56673b22ebea4d473d2a8"  # the revision Legion's escape-room experiment pins


def main() -> None:
    from huggingface_hub import HfApi, snapshot_download

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rooms", nargs="*", help="room ids, e.g. agentescape-20-skeleton-0052d9e8")
    ap.add_argument("--pattern", default="", help="glob over room ids, e.g. 'agentescape-20-*'")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--out", default="rooms")
    a = ap.parse_args()
    rooms = list(a.rooms)
    if a.pattern:
        files = [s.rfilename for s in HfApi().dataset_info(REPO, revision=a.revision).siblings]
        ids = sorted({f.split("/")[1] for f in files if f.startswith("tasks/") and f.count("/") >= 2})
        rooms += [r for r in ids if fnmatch.fnmatch(r, a.pattern) and r not in rooms]
    if a.limit:
        rooms = rooms[: a.limit]
    if not rooms:
        raise SystemExit("name rooms or give --pattern")
    tmp = Path(a.out) / ".hub"
    snapshot_download(REPO, repo_type="dataset", revision=a.revision, local_dir=tmp,
                      allow_patterns=[f"tasks/{r}/**" for r in rooms])
    for r in rooms:
        src, dst = tmp / "tasks" / r, Path(a.out) / r
        if not (src / "task.toml").exists():
            raise SystemExit(f"{r}: not in {REPO}@{a.revision}")
        if not dst.exists():
            src.rename(dst)
    print(f"{len(rooms)} room(s) in {a.out}/")


if __name__ == "__main__":
    main()
