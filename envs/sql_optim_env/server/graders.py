"""
graders.py — Execution-Grounded Reward Function
=================================================
What makes this environment unique: reward is computed from REAL
DuckDB execution results, not just keyword heuristics.

Scoring breakdown (sums to 1.0):
  Real Execution Speedup    35%   — actual timing ratio from DuckDB
  Result Correctness        20%   — both queries return identical data?
  Issue Detection           25%   — keyword match vs ground truth
  Approval Correctness       8%   — correctly flags query as bad?
  Summary Quality            7%   — is the written analysis thorough?
  Severity Labels            5%   — are severity values present?

Optional ``GradeMask`` (keyword arg ``mask=``) zeroes components for ablations;
production calls omit ``mask`` (full scoring, including the 0.02 minimum when
appropriate).
"""

import functools
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    # In-repo imports (running from the OpenEnv repository)
    from ..models import SQLOptimAction as Action
    from .executor import get_executor
    from .scoring_models import Reward
    from .tasks import TASKS
except ImportError as e:
    if "relative import" not in str(e) and "no known parent package" not in str(e):
        raise
    # Standalone imports (running via uvicorn server.app:app)
    from models import SQLOptimAction as Action
    from server.executor import get_executor
    from server.scoring_models import Reward
    from server.tasks import TASKS


@dataclass(frozen=True)
class GradeMask:
    """Toggle reward components (for ablations). All True = production grading."""

    execution_speedup: bool = True
    result_correctness: bool = True
    issue_detection: bool = True
    approval_correctness: bool = True
    summary_quality: bool = True
    severity_labels: bool = True


# ── Helpers ──────────────────────────────────────────────────────────────


# Endings a keyword may carry and still name the same thing: plurals, tenses,
# `-ly` adverbs (`explicitly`), and the -ate/-ation family that the deliberate
# stems (`aggreg`, `concatenat`) are written to reach. Any other letter or digit
# after a keyword means it is only the start of a different word (`star` in
# `started`, `join` in `joint`).
_KW_SUFFIXES = (
    "s",
    "es",
    "d",
    "ed",
    "e",
    "ly",
    "ing",
    "ion",
    "ions",
    "ation",
    "ations",
    "ate",
    "ates",
    "ated",
    "ating",
)
# A final consonant can double before -ing/-ed (`scan` -> `scanning`,
# `map` -> `mapped`).
_KW_CONSONANTS = frozenset("bcdfghjklmnpqrstvz")


@functools.lru_cache(maxsize=None)
def _kw_pattern(keyword: str) -> "re.Pattern[str]":
    """Compile *keyword* to match as a whole word, allowing its usual endings.

    The boundary is a letter or digit, not `\\w`: an underscore separates words
    here, so a structured `issue_type` such as `select_star` still matches
    `star`. Boundaries only apply at an alphanumeric edge, since a keyword that
    starts or ends in punctuation (`cast(`, `select *`) delimits itself.
    """
    kw = keyword.lower()
    pattern = re.escape(kw)
    if kw[:1].isalnum():
        pattern = r"(?<![a-z0-9])" + pattern
    if kw[-1:].isalnum():
        endings = list(_KW_SUFFIXES)
        if kw[-1] in _KW_CONSONANTS:
            endings.append(re.escape(kw[-1]) + r"(?:ing|ed)")
        pattern += r"(?:" + "|".join(endings) + r")?(?![a-z0-9])"
    return re.compile(pattern)


def _kw_match(text: str, keywords: List[str]) -> bool:
    t = text.lower()
    return any(_kw_pattern(kw).search(t) for kw in keywords)


_MAX_KEYWORDS_PER_SUGGESTION = 12
_KEYWORDS = {
    keyword.lower()
    for task in TASKS.values()
    for issue in task["ground_truth_issues"]
    for keyword in issue["keywords"]
}


def _is_keyword_list(text: str) -> bool:
    """Measure the share of letters and digits covered by keywords."""
    hits = set()
    covered = set()
    for keyword in _KEYWORDS:
        for match in _kw_pattern(keyword).finditer(text):
            hits.add(keyword)
            # Padding can dilute the coverage of a long list.
            if len(hits) > _MAX_KEYWORDS_PER_SUGGESTION:
                return True
            # Overlapping matches such as "join" and "left join" share letters.
            covered.update(
                i for i in range(match.start(), match.end()) if text[i].isalnum()
            )
    letters = sum(map(str.isalnum, text))
    # A concise explanation of a correlated LIMIT 1 can reach 76% coverage.
    return not letters or len(covered) / letters > 0.77


def _match_issues(
    suggestions: List[Dict[str, Any]], issues: List[Dict[str, Any]]
) -> Dict[int, int]:
    """Assign each detected issue to a distinct suggestion."""
    candidates = {}
    seen = set()
    for i, suggestion in enumerate(suggestions):
        detail = f"{suggestion.get('description') or ''} {suggestion.get('fix') or ''}"
        detail = " ".join(detail.lower().split())
        if not detail or detail in seen or detail in _KEYWORDS:
            continue
        seen.add(detail)
        issue_type = " ".join(str(suggestion.get("issue_type") or "").lower().split())
        text = f"{issue_type} {detail}"
        if not _is_keyword_list(text):
            candidates[i] = [
                j
                for j, issue in enumerate(issues)
                if _kw_match(text, issue["keywords"])
            ]

    matched: Dict[int, int] = {}

    def assign(i: int, visited: set[int]) -> bool:
        # Move an earlier suggestion if it can cover a different issue.
        for j in candidates[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in matched or assign(matched[j], visited):
                matched[j] = i
                return True
        return False

    for i in candidates:
        assign(i, set())
    return matched


# ── Speedup → score mapping ───────────────────────────────────────────────


def _speedup_score(speedup: float, has_error: bool) -> float:
    """Map real speedup ratio to a score in [0.0, 0.35]."""
    if has_error:
        return 0.0
    if speedup >= 15.0:
        return 0.35
    if speedup >= 8.0:
        return 0.30
    if speedup >= 4.0:
        return 0.25
    if speedup >= 2.0:
        return 0.18
    if speedup >= 1.2:
        return 0.10
    if speedup >= 0.9:  # slightly slower — acceptable
        return 0.04
    return 0.0  # regression


# ── Main grader ───────────────────────────────────────────────────────────


def grade(
    task_data: Dict[str, Any],
    action: Action,
    *,
    mask: Optional[GradeMask] = None,
) -> Reward:
    original_query: str = task_data["sql_query"]
    optimized_query: str = (action.optimized_query or "").strip()
    ground_truth: List[Dict[str, Any]] = task_data["ground_truth_issues"]

    # ── 1. Real Execution (0.0–0.35) ─────────────────────────────────
    exec_info: Dict[str, Any] = {}
    speedup_sc = 0.0
    correctness_sc = 0.0
    exec_feedback: List[str] = []

    if optimized_query:
        try:
            ex = get_executor()
            exec_info = ex.compare(original_query, optimized_query)
            speedup = exec_info.get("speedup", 1.0)
            r_match = exec_info.get("results_match", False)
            opt_err = exec_info.get("optimized_error")

            # 1a. Speedup score — only credited when the rewrite is correct, so a
            # trivially fast but wrong query (e.g. `SELECT 1` against a heavy
            # original) earns nothing for speed.
            speedup_sc = _speedup_score(speedup, has_error=bool(opt_err) or not r_match)

            # 1b. Correctness score (0.0-0.20)
            if r_match and not opt_err:
                correctness_sc = 0.20

            # Feedback lines
            exec_feedback = [
                "\n[DuckDB Execution Results]",
                f"   Original  : {exec_info['original_ms']:.1f} ms "
                f"({exec_info['original_rows']} rows)",
                f"   Optimized : {exec_info['optimized_ms']:.1f} ms "
                f"({exec_info['optimized_rows']} rows)",
                f"   Speedup   : {speedup:.2f}x",
                f"   Correct?  : {'YES' if r_match else 'NO -- results differ'}",
                f"   Verdict   : {exec_info.get('verdict', '')}",
            ]
            if opt_err:
                exec_feedback.append(f"   SQL Error : {opt_err[:200]}")

        except Exception as exc:
            exec_feedback = [f"\n[WARN] Execution engine error: {exc}"]

    # ── 2. Issue Detection (0.0–0.25) ────────────────────────────────
    matched = _match_issues(action.suggestions, ground_truth)
    detection_fb: List[str] = ["\n[Issue Detection]"]
    for j, gt in enumerate(ground_truth):
        if j in matched:
            detection_fb.append(f"   [FOUND] {gt['type']} (line ~{gt['line']})")
        else:
            detection_fb.append(f"   [MISS ] {gt['type']} (line ~{gt['line']})")
    precision = len(matched) / len(action.suggestions) if action.suggestions else 0.0
    recall = len(matched) / len(ground_truth) if ground_truth else 0.0
    detection = precision * recall
    detection_sc = 0.25 * detection

    # ── 3. Approval Correctness (0.0–0.08) ───────────────────────────
    expected_approved = task_data.get("approved_expected", False)
    work = detection
    if correctness_sc or (expected_approved and action.approved and not ground_truth):
        work = 1.0
    approval_sc = 0.08 * work if action.approved == expected_approved else 0.0

    # ── 4. Summary Quality (0.0–0.07) ────────────────────────────────
    summary_sc = 0.0
    slen = len(action.summary)
    if slen > 50:
        summary_sc = 0.03 * work
    if slen > 120:
        summary_sc = 0.07 * work

    # ── 5. Severity Labels (0.0–0.05) ────────────────────────────────
    sev_kw = ["critical", "high", "medium", "low"]
    labeled = sum(
        str(action.suggestions[i].get("severity", "")).strip().lower() in sev_kw
        for i in matched.values()
    )
    severity_sc = 0.05 * detection * labeled / len(matched) if matched else 0.0

    breakdown = {
        "execution_speedup": round(speedup_sc, 4),
        "result_correctness": round(correctness_sc, 4),
        "issue_detection": round(detection_sc, 4),
        "approval_correctness": round(approval_sc, 4),
        "summary_quality": round(summary_sc, 4),
        "severity_labels": round(severity_sc, 4),
    }

    # ── Total (optional component mask for ablations) ─────────────────
    m = mask or GradeMask()
    contrib = {k: (v if getattr(m, k) else 0.0) for k, v in breakdown.items()}
    total = round(min(max(sum(contrib.values()), 0.0), 1.0), 4)
    if mask is None and total == 0.0 and action.suggestions:
        total = 0.02  # minimum signal for any submission (production only)

    feedback = "\n".join(
        exec_feedback
        + detection_fb
        + [
            f"\n   Suggestions submitted: {len(action.suggestions)} "
            f"(expected ~{len(ground_truth)})",
            f"   Approval: {'✅' if action.approved == expected_approved else '❌'} "
            f"(got {'approved' if action.approved else 'rejected'}, "
            f"expected {'approved' if expected_approved else 'rejected'})",
            f"\n🏆 Total score: {total:.4f}",
        ]
    )

    return Reward(
        score=total,
        breakdown=breakdown,
        feedback=feedback,
        execution=exec_info or None,
    )
