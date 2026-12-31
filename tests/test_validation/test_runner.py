import hashlib
import os
import shutil
from types import SimpleNamespace

import pytest
from conftest import FIXTURES
from openenv.validation import runner
from openenv.validation.policy import load_policy, PolicyEntry
from openenv.validation.report import CheckResult, ValidationReport
from openenv.validation.runner import run_validation, source_digest
from openenv.validation.signature import SignatureError
from openenv.validation.types import CheckStatus, Lane, Level, Severity, Verdict
from support.runtime import evidence, FakeRuntimeProvider


@pytest.mark.parametrize("level", list(Level))
def test_unknown_sandbox_is_rejected_before_validation(tmp_path, level):
    with pytest.raises(ValueError, match="unknown sandbox"):
        run_validation(tmp_path, sandbox="hf_sandbox", max_level=level)


@pytest.mark.parametrize(
    "mode", ["run", "skip-build", "source-change", "capability", "applies-to"]
)
def test_registered_runtime_graders_use_metadata_throughout_run(
    tmp_path, monkeypatch, mode
):
    package = tmp_path / "subject"
    shutil.copytree(FIXTURES / "runtime" / "served_probe", package)
    policy = load_policy("v2")
    registry = runner.default_grader_registry(policy)
    calls = []

    class Probe:
        level = Level.RUNTIME
        requires_provider = frozenset()
        requires_capabilities = (
            frozenset({"set_state"}) if mode == "capability" else frozenset()
        )

        def __init__(self, check_id, dependency):
            self.check_id = check_id
            self.depends_on = (dependency,)

        def applies_to(self, manifest):
            return mode != "applies-to"

        def run(self, subject):
            calls.append(self.check_id)
            return CheckResult(
                check_id=self.check_id, status=CheckStatus.PASS, duration_s=0
            )

    # Register test implementations against existing policy IDs. The runner must
    # discover them without adding their IDs to execution or dependency lists.
    probes = [
        Probe("runtime.resource_bounds", "runtime.startup"),
        Probe("runtime.host_containment", "runtime.resource_bounds"),
    ]
    for probe in probes:
        # Replace any shipped implementation of these IDs with the test probe.
        registry._graders.pop(probe.check_id, None)
        registry.register(probe)
    monkeypatch.setattr(runner, "default_grader_registry", lambda policy: registry)

    def collect(*args, **kwargs):
        if mode == "source-change":
            (package / "changed.txt").write_text("changed during collection")
        return evidence()

    monkeypatch.setattr(runner, "collect_runtime_evidence", collect)
    report = run_validation(
        package,
        max_level=Level.RUNTIME,
        provider=FakeRuntimeProvider(),
        skip_build=mode == "skip-build",
        policy=policy,
    )
    results = {result.check_id: result for result in report.results}
    if mode in {"capability", "applies-to"}:
        assert calls == []
        assert all(probe.check_id not in results for probe in probes)
        return
    assert calls == ([] if mode == "skip-build" else [p.check_id for p in probes])
    for probe in probes:
        result = results[probe.check_id]
        assert result.status is (
            CheckStatus.PASS if mode == "run" else CheckStatus.SKIP
        )
        if mode == "skip-build":
            assert result.evidence == ["unmet dependency: " + probe.depends_on[0]]
        elif mode == "source-change":
            assert result.evidence == [
                "unmet dependency: runtime.startup (package source changed during validation)"
            ]


@pytest.mark.parametrize("valid", [True, False])
def test_served_runtime_plugin_respects_static_dependencies(
    tmp_path, monkeypatch, valid
):
    package = tmp_path / "subject"
    shutil.copytree(FIXTURES / "runtime" / "served_probe", package)
    if not valid:
        path = package / "openenv.yaml"
        path.write_text(
            path.read_text().replace("floor_margin: 0.5", "floor_margin: 0.01")
        )

    class Plugin:
        check_id = "runtime.configured_check"
        level = Level.RUNTIME
        requires_capabilities = frozenset()
        requires_provider = frozenset()
        depends_on = ("static.manifest", "runtime.startup")

        def applies_to(self, manifest):
            return True

        def run(self, subject):
            return CheckResult(
                check_id=self.check_id, status=CheckStatus.PASS, duration_s=0
            )

    class StartupCollision(Plugin):
        check_id = "runtime.startup"
        depends_on = ()

    policy = load_policy("v2")
    policy.entries.append(
        PolicyEntry(
            check_id=Plugin.check_id,
            level=Plugin.level,
            lane=Lane.LOCAL,
            severity=Severity.FAIL,
        )
    )
    entries = [
        SimpleNamespace(name="configured", load=lambda: Plugin),
        SimpleNamespace(name="collision", load=lambda: StartupCollision),
    ]
    monkeypatch.setattr(
        "openenv.validation.graders.entry_points",
        lambda: {"openenv.validation.graders": entries},
    )
    monkeypatch.setattr(runner, "collect_runtime_evidence", lambda *a, **kw: evidence())
    report = run_validation(
        package,
        max_level=Level.RUNTIME,
        provider=FakeRuntimeProvider(),
        policy=policy,
        load_grader_entry_points=True,
    )
    # Only the runner can provide startup evidence.
    assert sum(r.check_id == "runtime.startup" for r in report.results) == 1
    results = {result.check_id: result for result in report.results}
    assert results["runtime.startup"].status is CheckStatus.PASS
    assert results["static.manifest"].status is (
        CheckStatus.PASS if valid else CheckStatus.FAIL
    )
    check = results[Plugin.check_id]
    assert check.status is (CheckStatus.PASS if valid else CheckStatus.SKIP)
    if not valid:
        assert check.evidence == ["unmet dependencies: static.manifest"]


def test_valid_package_names_unimplemented_static_checks():
    report = run_validation(
        FIXTURES / "served_min_pass", max_level=Level.STATIC, skip_build=True
    )
    # Passing implemented checks must not read as full static coverage.
    assert report.verdict is Verdict.WARN
    assert report.lane is Lane.LOCAL
    assert report.levels_run == [Level.STATIC]
    assert report.manifest is not None and report.manifest.name == "served-min-pass"
    by_id = {r.check_id: r for r in report.results}
    manifest_check = by_id.pop("static.manifest")
    assert manifest_check.status is CheckStatus.PASS
    resources = by_id.pop("static.resource_declaration")
    assert resources.status is CheckStatus.PASS
    assert resources.measured == {
        "cpu": 1.0,
        "memory_mb": 1024,
        "disk_mb": 512,
        "episode_timeout_s": 60.0,
    }
    assert by_id.pop("static.timeout_ceiling").status is CheckStatus.PASS
    assert len(by_id) == 7
    assert all(
        r.check_id.startswith("static.")
        and r.status is CheckStatus.SKIP
        and r.evidence == ["grader not implemented in this build"]
        for r in by_id.values()
    )


def test_report_round_trips_through_its_schema():
    report = run_validation(
        FIXTURES / "served_min_pass", max_level=Level.STATIC, skip_build=True
    )
    assert ValidationReport.model_validate_json(report.model_dump_json()) == report


def test_broken_manifest_fails_static_manifest_with_evidence():
    report = run_validation(
        FIXTURES / "broken_manifest", max_level=Level.STATIC, skip_build=True
    )
    assert report.verdict is Verdict.FAIL
    assert report.manifest is None
    result, *others = report.results
    assert result.check_id == "static.manifest"
    assert result.status is CheckStatus.FAIL
    assert result.evidence, "schema errors must surface as evidence"
    assert all(r.evidence == ["unmet dependency: valid manifest"] for r in others)


def test_out_of_bounds_declaration_fails_static_manifest(tmp_path):
    src = (FIXTURES / "served_min_pass" / "openenv.yaml").read_text()
    (tmp_path / "openenv.yaml").write_text(
        src.replace("floor_margin: 0.5", "floor_margin: 0.01")
    )
    report = run_validation(tmp_path, max_level=Level.STATIC, skip_build=True)
    assert report.verdict is Verdict.FAIL
    result = next(r for r in report.results if r.check_id == "static.manifest")
    assert result.status is CheckStatus.FAIL
    assert "floor_margin" in "\n".join(result.evidence)


@pytest.mark.parametrize(
    ("maximum", "timeout", "expected"),
    [
        (120.0, 120.0, CheckStatus.PASS),
        (120.0, 120.5, CheckStatus.FAIL),
        (3600.0, 3600.0001, CheckStatus.FAIL),
    ],
)
def test_timeout_ceiling_uses_the_selected_policy(tmp_path, maximum, timeout, expected):
    src = (FIXTURES / "served_min_pass" / "openenv.yaml").read_text()
    (tmp_path / "openenv.yaml").write_text(
        src.replace("episode_timeout_s: 60.0", f"episode_timeout_s: {timeout}")
    )
    policy = load_policy("v1")
    policy.bounds.max_episode_timeout_s = maximum
    report = run_validation(tmp_path, max_level=Level.STATIC, policy=policy)
    by_id = {r.check_id: r for r in report.results}
    assert by_id["static.manifest"].status is CheckStatus.PASS
    result = by_id["static.timeout_ceiling"]
    assert result.status is expected
    assert result.measured == {
        "episode_timeout_s": timeout,
        "max_episode_timeout_s": maximum,
    }
    if expected is CheckStatus.FAIL:
        assert result.evidence == [
            f"declared episode timeout {timeout}s exceeds the policy maximum {maximum}s"
        ]
    assert report.verdict is (
        Verdict.FAIL if expected is CheckStatus.FAIL else Verdict.WARN
    )


def test_missing_resource_is_reported_as_a_manifest_error(tmp_path):
    src = (FIXTURES / "served_min_pass" / "openenv.yaml").read_text()
    (tmp_path / "openenv.yaml").write_text(src.replace("    disk_mb: 512\n", ""))
    report = run_validation(tmp_path, max_level=Level.STATIC)
    by_id = {r.check_id: r for r in report.results}
    assert report.verdict is Verdict.FAIL
    assert by_id["static.manifest"].status is CheckStatus.FAIL
    assert any(
        "resources.disk_mb" in line for line in by_id["static.manifest"].evidence
    )
    assert by_id["static.resource_declaration"].status is CheckStatus.SKIP


@pytest.mark.parametrize(
    ("field", "value"), [("cpu", "1.0"), ("episode_timeout_s", "60.0")]
)
def test_infinite_resource_produces_valid_failure_report(tmp_path, field, value):
    src = (FIXTURES / "served_min_pass" / "openenv.yaml").read_text()
    (tmp_path / "openenv.yaml").write_text(
        src.replace(f"{field}: {value}", f"{field}: .inf")
    )

    report = run_validation(tmp_path, max_level=Level.STATIC)

    assert report.verdict is Verdict.FAIL
    assert ValidationReport.model_validate_json(report.model_dump_json()) == report
    result = next(r for r in report.results if r.check_id == "static.manifest")
    assert result.evidence == [f"resources.{field} must be finite"]


def test_ambiguous_package_raises_signature_error():
    with pytest.raises(SignatureError, match="ambiguous"):
        run_validation(FIXTURES / "ambiguous_package", max_level=Level.STATIC)


def test_report_embeds_the_pinned_policy_version():
    policy = load_policy("v1")
    report = run_validation(
        FIXTURES / "served_min_pass",
        max_level=Level.STATIC,
        skip_build=True,
        policy=policy,
    )
    assert report.policy_version == policy.policy_version


def test_source_digest_is_deterministic_and_content_sensitive(tmp_path):
    copy = tmp_path / "pkg"
    shutil.copytree(FIXTURES / "served_min_pass", copy)
    first = source_digest(copy)
    assert first == source_digest(copy)
    assert len(first) == 64
    (copy / "extra.txt").write_text("changed\n")
    assert source_digest(copy) != first


def test_source_digest_uses_portable_relative_paths(tmp_path):
    package_root = tmp_path / "pkg"
    nested = package_root / "nested"
    nested.mkdir(parents=True)
    (nested / "file.txt").write_bytes(b"contents")

    expected = hashlib.sha256(b"nested/file.txt\0contents\0").hexdigest()
    assert source_digest(package_root) == expected


@pytest.mark.parametrize("flag", ["O_NONBLOCK", "O_NOFOLLOW"])
def test_source_digest_does_not_require_platform_open_flags(
    tmp_path, monkeypatch, flag
):
    (tmp_path / "file.txt").write_bytes(b"contents")
    monkeypatch.delattr(os, flag, raising=False)

    assert len(source_digest(tmp_path)) == 64


@pytest.mark.parametrize("failure", [ValueError, OSError])
def test_initial_source_digest_failure_is_reported(monkeypatch, failure):
    def fail_digest(*args):
        raise failure("private-source-path")

    def fail_parse(*args):
        raise AssertionError("rejected source must not be parsed")

    monkeypatch.setattr("openenv.validation.runner.source_digest", fail_digest)
    monkeypatch.setattr(
        "openenv.validation.parsers.openenv_yaml.OpenEnvYamlParser.parse", fail_parse
    )
    report = run_validation(FIXTURES / "served_min_pass", max_level=Level.STATIC)

    result, *others = report.results
    assert result.check_id == "static.manifest"
    assert all(r.status is CheckStatus.SKIP for r in others)
    assert report.source_digest == ""
    assert result.status is CheckStatus.ERROR
    assert (
        result.evidence[-1] == "package source could not be verified before validation"
    )
    assert report.verdict is Verdict.FAIL
    assert "private-source-path" not in report.model_dump_json()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="platform has no named pipes")
def test_source_digest_rejects_named_pipes(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(ValueError, match="regular files"):
        source_digest(tmp_path)


def test_source_digest_rejects_swapped_file_without_nofollow(tmp_path, monkeypatch):
    package = tmp_path / "package"
    package.mkdir()
    source = package / "source.txt"
    source.write_text("public source")
    private = tmp_path / "private.txt"
    private.write_text("private content")
    original_open = os.open

    def swap_before_open(path, flags):
        source.unlink()
        source.symlink_to(private)
        return original_open(path, flags)

    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.setattr(os, "open", swap_before_open)
    with pytest.raises(ValueError, match="changed before"):
        source_digest(package)
