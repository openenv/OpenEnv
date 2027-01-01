# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Grade a submitted answer against a task's gold answer, inside the server.

The gold answer never leaves the server process: not in the prompt, the observations, the state
or the logs. The candidate is model output, so it is treated as untrusted text: length-capped and
only ever compared by the dataset's grader (grader.py), never executed.

math-verify, the grader's last tier, times out with signal.alarm, which only works in a process's
main thread, and anywhere else that tier would quietly fail. Tools run in worker threads, so grading
happens in a small helper process that runs the grader in its main thread, with an allowlisted
environment. A grade that takes longer than GRADE_TIMEOUT_S kills the helper and scores 0.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import selectors
import subprocess
import sys
import threading
from typing import Optional, Tuple

from .sandbox import set_non_dumpable

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

MAX_CANDIDATE_CHARS = 1000
GRADE_TIMEOUT_S = 30.0
GRADER_ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")

_GRADER_MODULE = __name__.rsplit(".", 1)[0] + ".grader"
_BOOT = f"from {__name__} import _grader_main\n_grader_main()\n"


def _tolerance(value) -> float:
    try:
        number = 1e-3 if value is None else float(value)
    except (TypeError, ValueError):
        return 1e-3
    return 1e-3 if math.isnan(number) else number  # NaN from the dataset: default


def _words(text: str, grader) -> list:
    """The words of a list item, without numbers, punctuation, case or order."""
    return sorted(
        re.sub(r"[\W_]+", " ", grader._NUMERIC_RE.sub(" ", text.lower())).split()
    )


def _close(gold: float, cand: float, atol: float, rtol: float, grader) -> bool:
    # An atol as wide as a nonzero gold would accept 0, so use rtol alone there.
    if 0 < abs(gold) <= atol:
        return abs(gold - cand) <= rtol * abs(gold)
    return grader._num_close(gold, cand, atol, rtol)


def _numbers(text: str, grader) -> list:
    """The numbers in a list item; a hyphen after a digit (as in 2020-2021) is a separator."""
    text = text.replace(",", "")
    out = []
    for m in grader._NUMERIC_RE.finditer(text):
        v = m.group(0)
        if v.startswith("-") and text[: m.start()].rstrip()[-1:].isdigit():
            v = v[1:]
        out.append(float(v))
    return out


def _bridges(gold: float, cand: float) -> bool:
    """The grader's percent bridge rule: one side a fraction below 1, the other at least 1."""
    return 0 < abs(cand) < 1 <= abs(gold) or 0 < abs(gold) < 1 <= abs(cand)


def _item_match(
    gold: str, cand: str, atol: float, rtol: float, grader, scaled=False
) -> bool:
    if grader._normalize(gold) == grader._normalize(cand):
        return True
    if _words(gold, grader) != _words(cand, grader):
        return False
    gn, cn = _numbers(gold, grader), _numbers(cand, grader)
    return (
        bool(gn)
        and len(gn) == len(cn)
        and all(
            any(
                _close(g, x, atol, rtol, grader)
                for x in ((c, c * 100, c / 100) if scaled and _bridges(g, c) else (c,))
            )
            for g, c in zip(gn, cn)
        )
    )


def _strict_grade(grader, r: dict):
    """Run the vendored grader, then re-check its numeric and list passes (#2014)."""
    gold, cand, atol, rtol = r["gold"], r["candidate"], r["atol"], r["rtol"]
    result = grader.grade(
        gold, cand, reward_mode=r["reward_mode"], abs_tol=atol, rel_tol=rtol
    )
    if result.method in ("numeric", "numeric_scaled"):
        g, c = grader._to_float(gold), grader._to_float(cand)
        scaled = (c * 100, c / 100) if result.method == "numeric_scaled" else ()
        if 0 < abs(g) <= atol and not any(
            _close(g, x, atol, rtol, grader) for x in (c, *scaled)
        ):
            result = grader.GradeResult(0.0, "miss")
    # A list accepted on its first number in numeric or flexible mode gets the list check too.
    as_list = result.method == "list" or (
        result.method in ("numeric", "numeric_scaled")
        and "," in gold
        and "," in cand
        and not grader._is_clean_number(gold)
    )
    if as_list:
        # In numeric mode a comma before three digits is a thousands separator.
        sep = r"," if result.method == "list" else r",(?!\d{3}(?!\d))"
        gl = [x.strip() for x in re.split(sep, gold) if x.strip()]
        cl = [x.strip() for x in re.split(sep, cand) if x.strip()]
        scaled = result.method == "numeric_scaled"

        def key(item):
            return _words(item, grader), _numbers(item, grader)

        pairings = ((gl, cl), (sorted(gl, key=key), sorted(cl, key=key)))
        if len(gl) != len(cl) or not any(
            all(_item_match(g, c, atol, rtol, grader, scaled) for g, c in zip(gs, cs))
            for gs, cs in pairings
        ):
            result = grader.GradeResult(0.0, "miss")
    return result


def _grader_main() -> None:
    """Helper process: one JSON request per line on stdin, one JSON reply per line on stdout."""
    from importlib import import_module

    set_non_dumpable()  # it holds gold answers
    grader = import_module(_GRADER_MODULE)
    for line in sys.stdin:
        try:
            r = json.loads(line)
            result = _strict_grade(grader, r)
            reply = {"reward": float(result.reward), "method": str(result.method)}
        except Exception as e:  # a grader bug must not take the helper down
            reply = {"reward": 0.0, "method": f"grader_error: {type(e).__name__}"}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


class _Grader:
    """The helper process, started on first use and restarted after a timeout or a crash."""

    def __init__(self):
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None

    def _start(self) -> subprocess.Popen:
        env = {k: os.environ[k] for k in GRADER_ENV_ALLOWLIST if k in os.environ}
        env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(p) for p in sys.path if p and os.path.isdir(p)
        )
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.Popen(
            [sys.executable, "-c", _BOOT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd="/",
            text=True,
        )

    def _stop(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None

    def grade(self, request: dict) -> Tuple[float, str]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = self._start()
            proc = self._proc
            try:
                proc.stdin.write(json.dumps(request) + "\n")
                proc.stdin.flush()
                with selectors.DefaultSelector() as sel:
                    sel.register(proc.stdout, selectors.EVENT_READ)
                    ready = sel.select(GRADE_TIMEOUT_S)
                if not ready:
                    logger.warning("data_analysis_env grader timed out")
                    self._stop()
                    return 0.0, "grader_timeout"
                reply = json.loads(proc.stdout.readline())
                reward, method = float(reply["reward"]), str(reply["method"])
            except (OSError, ValueError, KeyError, TypeError):
                logger.warning("data_analysis_env grader failed", exc_info=True)
                self._stop()
                return 0.0, "grader_error"
        return (1.0 if reward >= 1.0 else 0.0), method[:100]

    def close(self) -> None:
        with self._lock:
            self._stop()


_grader = _Grader()


def grade_answer(task: dict, candidate: Optional[str]) -> Tuple[float, str]:
    """Score a submission for a SmolDataEnvs row. Returns (reward, method).

    Uses the row's `reward_mode`, `atol` and `rtol`, as the dataset card does.
    """
    if candidate is None:
        return 0.0, "no_submission"
    candidate = str(candidate).strip()
    if not candidate:
        return 0.0, "empty"
    if len(candidate) > MAX_CANDIDATE_CHARS:
        return 0.0, "too_long"
    return _grader.grade(
        {
            "gold": str(task["answer"]),
            "candidate": candidate,
            "reward_mode": str(task.get("reward_mode") or ""),
            "atol": _tolerance(task.get("atol")),
            "rtol": _tolerance(task.get("rtol")),
        }
    )
