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

"""Stop a training job whose vLLM engine has hung.

vLLM 0.25 can stop generating right after a weight sync (pause, update, resume) with requests still
running: every model call then times out, every team episode fails without a reward, and the job idles
on GPUs until its timeout (seen in a 2xH200 team run: 95 requests running at 0 tokens/s for 4.7 h).
This polls `/metrics`; when requests are running but the generated-token counter has not moved for
`--stall-min` minutes, it sends SIGTERM to the trainer and exits 3, so the job fails fast.

    python vllm_watchdog.py --pid $TRAINER_PID --url http://127.0.0.1:8000 --stall-min 10 &
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import time
import urllib.request
from typing import Callable

_SAMPLE = re.compile(r"^(vllm:[a-z_]+?)(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$", re.M)


def read_metrics(text: str) -> tuple[float, float]:
    """(requests running, generated tokens so far) from a Prometheus page, summed over label sets."""
    running = generated = 0.0
    for name, value in _SAMPLE.findall(text):
        if name == "vllm:num_requests_running":
            running += float(value)
        elif name == "vllm:generation_tokens":
            generated += float(value)
    return running, generated


def watch(fetch: Callable[[], str], stall_polls: int, on_stall: Callable[[str], None],
          sleep: Callable[[float], None] = time.sleep, interval: float = 60.0, max_polls: int | None = None) -> bool:
    """Poll until a stall (True) or `max_polls` (False). A fetch error counts as no data, not as a stall."""
    last, same, polls = None, 0, 0
    while max_polls is None or polls < max_polls:
        polls += 1
        try:
            running, generated = read_metrics(fetch())
        except Exception:  # noqa: BLE001  vLLM restarting or briefly busy
            sleep(interval)
            continue
        same = same + 1 if running > 0 and generated == last else 0
        last = generated
        if same >= stall_polls:
            on_stall(f"vLLM stalled: {running:.0f} request(s) running, no new tokens for {same} poll(s)")
            return True
        sleep(interval)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", type=int, required=True, help="the trainer to stop")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--stall-min", type=float, default=10.0)
    ap.add_argument("--interval", type=float, default=60.0)
    a = ap.parse_args()

    def fetch() -> str:
        with urllib.request.urlopen(a.url.rstrip("/") + "/metrics", timeout=10) as r:
            return r.read().decode()

    def stop(msg: str) -> None:
        print(msg + "; stopping the trainer", flush=True)
        try:
            os.kill(a.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    polls = max(1, round(a.stall_min * 60 / a.interval))
    if watch(fetch, polls, stop, interval=a.interval):
        sys.exit(3)


if __name__ == "__main__":
    main()
