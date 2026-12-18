import json

import pytest
from conftest import FIXTURES
from openenv.validation import CheckStatus, Level, run_validation, Verdict
from openenv.validation.report import ValidationReportV2


def _write_manifest(tmp_path, extra_yaml="", *, task_api=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = (FIXTURES / "served_min_pass" / "openenv.yaml").read_text()
    if task_api:
        src = src.replace("set_state: true", "set_state: true\n    task_api: true")
    if extra_yaml:
        src = src.rstrip() + "\n" + extra_yaml.strip("\n") + "\n"
    (tmp_path / "openenv.yaml").write_text(src)
    return tmp_path


def _check(report):
    return next(
        r for r in report.results if r.check_id == "static.task_distribution_pinning"
    )


@pytest.mark.parametrize("task_api", [False, True])
def test_not_applicable_when_task_distribution_omitted(tmp_path, task_api):
    report = run_validation(
        _write_manifest(tmp_path, task_api=task_api),
        max_level=Level.STATIC,
        skip_build=True,
    )
    assert "static.task_distribution_pinning" not in {
        r.check_id for r in report.results
    }


def test_empty_task_distribution_block_fails(tmp_path):
    pkg = _write_manifest(tmp_path, "  task_distribution: {}", task_api=True)
    report = run_validation(pkg, max_level=Level.STATIC, skip_build=True)
    result = _check(report)
    assert result.status is CheckStatus.FAIL
    assert report.verdict is Verdict.FAIL
    assert "declares no pin" in result.evidence[0]
    assert result.remediation is not None


@pytest.mark.parametrize("bad_seed", ["true", "false", '"42"', "42.0"])
def test_non_integer_generator_seed_is_rejected(tmp_path, bad_seed):
    pkg = _write_manifest(
        tmp_path, f"  task_distribution:\n    generator_seed: {bad_seed}\n"
    )
    report = run_validation(pkg, max_level=Level.STATIC, skip_build=True)
    by_id = {r.check_id: r for r in report.results}
    assert by_id["static.manifest"].status is CheckStatus.FAIL
    assert by_id["static.task_distribution_pinning"].status is CheckStatus.SKIP
    assert report.verdict is Verdict.FAIL


@pytest.mark.parametrize(
    "field_name,bad_ref",
    [
        ("dataset_version", "latest"),
        ("dataset_version", "HEAD~1"),
        ("dataset_version", ">=1.0.0"),
        ("dataset_version", "1.*"),
        ("dataset_version", "hf/ds:nightly"),
        ("dataset_version", "hf://datasets/org/ds"),
        ("dataset_version", "hf://datasets/org/ds/train/file@v1.parquet"),
        ("dataset_version", "hf://datasets/org/ds@main/file@v1"),
        ("dataset_version", "git+ssh://git@github.com/org/repo.git"),
        ("dataset_version", "git+https://github.com/org/repo.git?contact=a@b.com"),
        ("dataset_version", "git+https://github.com/org/repo.git@main?foo=a:b"),
        (
            "dataset_version",
            "git+https://github.com/org/repo.git@refs/tags/latest#subdirectory=t",
        ),
        ("dataset_version", "org/ds@refs/heads/main"),
        ("dataset_version", "org/ds@refs/tags/nightly"),
        ("dataset_version", "org/ds@"),
        ("dataset_version", "   "),
        ("generator_model", "claude-3-5-sonnet-latest"),
    ],
)
def test_floating_or_blank_ref_fails(tmp_path, field_name, bad_ref):
    pkg = _write_manifest(
        tmp_path, f'  task_distribution:\n    {field_name}: "{bad_ref}"', task_api=True
    )
    report = run_validation(pkg, max_level=Level.STATIC, skip_build=True)
    result = _check(report)
    assert result.status is CheckStatus.FAIL
    assert report.verdict is Verdict.FAIL
    assert field_name in result.evidence[0]


def test_check_result_does_not_echo_raw_reference_value(tmp_path):
    pkg = _write_manifest(
        tmp_path,
        '  task_distribution:\n    dataset_version: "git+https://secret_tok@github.com/org/repo.git"\n',
    )
    result = _check(run_validation(pkg, max_level=Level.STATIC, skip_build=True))
    assert result.status is CheckStatus.FAIL
    assert "secret_tok" not in result.model_dump_json()


def test_valid_seed_does_not_mask_invalid_refs_and_reports_all_errors(tmp_path):
    pkg = _write_manifest(
        tmp_path,
        (
            "  task_distribution:\n"
            "    generator_seed: 42\n"
            '    dataset_version: "latest"\n'
            '    generator_model: "claude-3-5-sonnet-latest"\n'
        ),
    )
    report = run_validation(pkg, max_level=Level.STATIC, skip_build=True)
    result = _check(report)
    assert result.status is CheckStatus.FAIL
    assert len(result.evidence) == 2
    assert any("dataset_version" in item for item in result.evidence)
    assert any("generator_model" in item for item in result.evidence)


@pytest.mark.parametrize(
    "pin_yaml",
    [
        "  task_distribution:\n    generator_seed: 0\n",
        '  task_distribution:\n    dataset_version: "hf://datasets/org/ds@a1b2c3d/train/*.parquet"\n',
        '  task_distribution:\n    dataset_version: "org/ds@a1b2c3d/train/*.parquet"\n',
        '  task_distribution:\n    dataset_version: "hf://datasets/org/ds@a1b2c3d/eval-dev"\n',
        '  task_distribution:\n    dataset_version: "git+https://github.com/org/repo.git@v1.0#subdirectory=trainer-dev"\n',
        '  task_distribution:\n    dataset_version: "git+ssh://git@github.com/org/repo.git@a1b2c3d"\n',
        '  task_distribution:\n    dataset_version: "org/ds@refs/tags/v1.2.3-dev"\n',
        '  task_distribution:\n    generator_model: "black-forest-labs/FLUX.1-dev"\n',
    ],
)
def test_individual_pinned_fields_pass(tmp_path, pin_yaml):
    report = run_validation(
        _write_manifest(tmp_path, pin_yaml), max_level=Level.STATIC, skip_build=True
    )
    result = _check(report)
    assert result.status is CheckStatus.PASS
    assert result.remediation is None


def test_all_immutable_pins_pass_and_record_measured_values(tmp_path):
    pkg = _write_manifest(
        tmp_path,
        (
            "  task_distribution:\n"
            "    generator_seed: 42\n"
            '    dataset_version: "2026.12.01-sha256:9f86d081"\n'
            '    generator_model: "claude-sonnet-4-5-20250929"\n'
        ),
        task_api=True,
    )
    report = run_validation(pkg, max_level=Level.STATIC, skip_build=True)
    result = _check(report)
    assert result.status is CheckStatus.PASS
    assert result.measured == {
        "generator_seed": 42,
        "dataset_version_declared": True,
        "generator_model_declared": True,
    }


def test_out_of_bounds_static_manifest_does_not_suppress_pinning_check(tmp_path):
    src = (FIXTURES / "served_min_pass" / "openenv.yaml").read_text()
    src = src.replace("floor_margin: 0.5", "floor_margin: 0.01")
    src = src.rstrip() + '\n  task_distribution:\n    dataset_version: "latest"\n'
    (tmp_path / "openenv.yaml").write_text(src)
    report = run_validation(tmp_path, max_level=Level.STATIC, skip_build=True)
    by_id = {r.check_id: r for r in report.results}
    assert by_id["static.manifest"].status is CheckStatus.FAIL
    assert by_id["static.task_distribution_pinning"].status is CheckStatus.FAIL


def test_runtime_v2_report_and_coverage_record_pinning_check(tmp_path):
    pkg = _write_manifest(
        tmp_path / "pkg",
        '  task_distribution:\n    dataset_version: "v2026.12.01"\n',
        task_api=True,
    )
    artifacts = tmp_path / "artifacts"
    report = run_validation(
        pkg, max_level=Level.RUNTIME, skip_build=True, artifacts_dir=artifacts
    )
    assert ValidationReportV2.model_validate_json(report.model_dump_json()) == report
    assert _check(report).status is CheckStatus.PASS
    coverage = json.loads((artifacts / "coverage.json").read_text())
    assert "static.task_distribution_pinning" in coverage["executed"]
    assert "static.task_distribution_pinning" not in coverage["incomplete"]
