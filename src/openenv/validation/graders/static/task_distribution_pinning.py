"""The `static.task_distribution_pinning` grader (#778 test #42)."""

import time

from ...manifest import NormalizedManifest
from ...report import CheckResult
from ...types import CheckStatus, Level, ProviderCapability

_FLOATING_REFS = frozenset(
    {
        "latest",
        "main",
        "master",
        "head",
        "canary",
        "nightly",
        "dev",
        "edge",
        "stable",
    }
)
_FLOATING_SUFFIXES = ("-latest", "-nightly", "-canary", "-edge")
_RANGE_PREFIXES = (">=", "<=", ">", "<", "^", "~")
_UNPINNED_URI_PREFIXES = ("hf://", "git+")


def _is_floating_token(token: str) -> bool:
    return (
        not token
        or token in _FLOATING_REFS
        or "*" in token
        or token.startswith(_RANGE_PREFIXES)
        or token.startswith(("head~", "head^", "refs/heads/", "origin/"))
        or token.endswith(_FLOATING_SUFFIXES)
    )


def _classify_revision(ref: str) -> bool:
    ref = ref.strip()
    if ref.startswith(("refs/heads/", "origin/")):
        return True
    if ref.startswith("refs/tags/"):
        ref = ref.removeprefix("refs/tags/")
    return _is_floating_token(ref.split("/", 1)[0].strip())


def _is_floating_ref(value: str) -> bool:
    lowered = value.lower()
    if "://" in lowered:
        has_unpinned_scheme = lowered.startswith(_UNPINNED_URI_PREFIXES)
        _, _, path = lowered.split("://", 1)[1].partition("/")
        path = path.split("#", 1)[0].split("?", 1)[0]
        # In `hf://datasets/<org>/<repo>@<rev>/...`, `@<rev>` belongs on the repo segment.
        rev_scope = (
            "/".join(path.split("/", 2)[:2]) if lowered.startswith("hf://") else path
        )
        if "@" in rev_scope:
            return _classify_revision(path.split("@", 1)[1])
        if has_unpinned_scheme:
            return True
        if ":" in path:
            return _classify_revision(path.rsplit(":", 1)[1])
        return False

    if "@" in lowered:
        return _classify_revision(lowered.split("@", 1)[1])
    if ":" in lowered:
        return _classify_revision(lowered.rsplit(":", 1)[1])
    return _is_floating_token(lowered) or (
        lowered.startswith("refs/tags/")
        and _is_floating_token(lowered.removeprefix("refs/tags/"))
    )


def _validate_pin_string(field_name: str, value: str) -> str | None:
    stripped = value.strip()
    if not stripped:
        return f"task_distribution.{field_name} is declared but blank"
    if _is_floating_ref(stripped):
        return (
            f"task_distribution.{field_name} uses an unpinned or floating "
            f"reference; pin an immutable version, digest, or release tag"
        )
    return None


class StaticTaskDistributionPinningGrader:
    """Checks that declared task distributions do not rely on blank or floating pins."""

    check_id = "static.task_distribution_pinning"
    level = Level.STATIC
    requires_capabilities: frozenset[str] = frozenset()
    requires_provider: frozenset[ProviderCapability] = frozenset()
    depends_on: tuple[str, ...] = ()

    def applies_to(self, manifest: NormalizedManifest) -> bool:
        return manifest.task_distribution is not None

    def run(self, subject) -> CheckResult:
        started = time.monotonic()
        pin = subject.manifest.task_distribution
        if pin is None:
            return CheckResult(
                check_id=self.check_id,
                status=CheckStatus.SKIP,
                evidence=["task_distribution is not declared"],
                duration_s=time.monotonic() - started,
            )

        problems = []
        if (
            pin.generator_seed is None
            and pin.dataset_version is None
            and pin.generator_model is None
        ):
            problems.append(
                "task_distribution declares no pin; set at least one of "
                "generator_seed, dataset_version, or generator_model"
            )
        for field_name, value in (
            ("dataset_version", pin.dataset_version),
            ("generator_model", pin.generator_model),
        ):
            if value is not None:
                err = _validate_pin_string(field_name, value)
                if err:
                    problems.append(err)

        return CheckResult(
            check_id=self.check_id,
            status=CheckStatus.FAIL if problems else CheckStatus.PASS,
            measured={
                "generator_seed": pin.generator_seed,
                "dataset_version_declared": pin.dataset_version is not None,
                "generator_model_declared": pin.generator_model is not None,
            },
            evidence=problems
            or ["task_distribution declares pins with no floating references detected"],
            remediation=(
                "pin task_distribution with a fixed generator_seed and/or immutable "
                "dataset_version or generator_model (replace or remove any blank or "
                "floating references)"
                if problems
                else None
            ),
            duration_s=time.monotonic() - started,
        )
