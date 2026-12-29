"""Compare both oracle runs with the original declaration (RFC 008, #11)."""

import time

from ...report import CheckResult
from ...types import CheckStatus, Level


class ResourceEnvelopeGrader:
    check_id = "semantic.resource_envelope"
    level = Level.SEMANTIC
    depends_on = ("runtime.episode_determinism", "semantic.oracle_max")
    requires_provider = frozenset()
    requires_capabilities = frozenset()

    def applies_to(self, manifest):
        return True

    def __init__(self, runs):
        self.runs = runs

    def run(self, subject) -> CheckResult:
        started = time.monotonic()
        declared = subject.manifest.resources
        limits = {
            "cpu": declared.cpu,
            "memory_bytes": declared.memory_mb * 1024**2,
            "disk_bytes": declared.disk_mb * 1024**2,
            "elapsed_s": declared.episode_timeout_s,
        }
        measured = {"limits": limits, "runs": self.runs}
        violations, errors, gaps = [], [], []
        headroom = {}
        for role in ("oracle", "oracle-replay"):
            run = self.runs.get(role) or {}
            if "error" in run:
                errors.append(f"{role}: sampling failed ({run['error']})")
            if "unsupported" in run:
                gaps.append(f"{role}: {run['unsupported']}")
            elif not limits.keys() <= run.keys() and "error" not in run:
                errors.append(f"{role}: incomplete resource measurements")
            if (
                run.get("cpu_limit", float("inf")) <= declared.cpu
                or run.get("memory_limit_bytes", float("inf")) <= limits["memory_bytes"]
            ):
                gaps.append(
                    f"{role}: cgroup limits leave no room above the declaration"
                )
            if run.get("agent_timeout_s") == limits["elapsed_s"]:
                gaps.append(f"{role}: policy caps oracle time at the declaration")
            headroom[role] = {}
            for field, limit in limits.items():
                if field not in run:
                    continue
                remaining = limit - run[field]
                headroom[role][field] = {
                    "remaining": remaining,
                    "fraction": remaining / limit,
                }
                if remaining <= 0:
                    violations.append(
                        f"{role}: {field} reached {run[field]} (declared {limit}, requires headroom)"
                    )
                elif field == "disk_bytes" and run.get("shmem_bytes", 0) >= remaining:
                    gaps.append(
                        f"{role}: cannot distinguish tmpfs from other shared memory"
                    )
        measured["headroom"] = headroom
        reasons = violations + errors + gaps
        if errors:
            status = CheckStatus.ERROR
        elif violations:
            status = CheckStatus.FAIL
        elif gaps:
            status = CheckStatus.SKIP
        else:
            status = CheckStatus.PASS
        return CheckResult(
            check_id=self.check_id,
            status=status,
            measured=measured,
            remediation="Increase the declared budgets or reduce oracle resource use."
            if status == CheckStatus.FAIL
            else None,
            evidence=reasons or ["both oracle runs stayed below the declared budgets"],
            duration_s=time.monotonic() - started,
        )
