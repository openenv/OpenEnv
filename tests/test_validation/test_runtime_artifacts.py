import hashlib
import json
from dataclasses import replace

import pytest
from conftest import load_fixture_manifest
from openenv.validation.graders import Subject
from openenv.validation.graders.runtime import (
    ObservationSchemaGrader,
    RewardWellFormedGrader,
    StateContractGrader,
)
from openenv.validation.manifest import NormalizedManifest
from openenv.validation.report import CheckResult, ValidationReportV2
from openenv.validation.runtime.artifacts import write_runtime_bundle
from openenv.validation.runtime.contracts import (
    HttpProbe,
    IsolationEvidence,
    ReplayEvidence,
    RuntimeEvidence,
    WireExchange,
)
from openenv.validation.runtime.json_values import dumps, loads
from openenv.validation.types import CheckStatus, Lane, Level, SignatureKind, Verdict
from support.runtime import evidence, exchange


def report():
    return ValidationReportV2(
        report_schema_version="2",
        target="subject",
        source_digest="0" * 64,
        signature=SignatureKind.OPENENV_SERVED,
        manifest=NormalizedManifest.model_validate(
            load_fixture_manifest("served_min_pass")
        ),
        policy_version="v2",
        lane=Lane.LOCAL,
        levels_run=[Level.STATIC, Level.RUNTIME],
        results=[],
        verdict=Verdict.WARN,
    )


def measured():
    return evidence(
        exchange(
            "reset",
            {"type": "reset", "data": {"episode_id": "recorded", "seed": 42}},
            {
                "type": "observation",
                "data": {"observation": {"counter": 0}, "done": False, "reward": None},
            },
        ),
        exchange(
            "state",
            {"type": "state"},
            {"type": "state", "data": {"episode_id": "recorded", "step_count": 0}},
        ),
        exchange(
            "step",
            {"type": "step", "data": {"increment": 1}},
            {
                "type": "observation",
                "data": {"observation": {"counter": 1}, "done": False, "reward": 0.5},
            },
        ),
        exchange(
            "state",
            {"type": "state"},
            {"type": "state", "data": {"episode_id": "recorded", "step_count": 1}},
        ),
        observation_schema={
            "type": "object",
            "properties": {"counter": {"type": "integer"}},
            "required": ["counter"],
        },
    )


def rebuild(directory, session="collector"):
    metadata = loads((directory / f"{session}-evidence.json").read_text())
    trace = loads((directory / metadata["trace_file"]).read_text())
    return RuntimeEvidence(
        exchanges=tuple(
            WireExchange(
                row["operation"],
                dumps(row["request_json"]),
                dumps(row["response_json"]),
            )
            for row in trace
        ),
        observation_schema_json=(
            dumps(metadata["observation_schema"])
            if metadata["schema_available"]
            else None
        ),
        reset_observation_schema_json=(
            dumps(metadata["reset_observation_schema"])
            if metadata["reset_schema_available"]
            else None
        ),
        schema_response_json=(
            dumps(metadata["schema_response"])
            if metadata["schema_response_available"]
            else None
        ),
        failure_phase=metadata["failure_phase"],
        failure_reason=metadata["failure_reason"],
    )


def test_saved_collector_evidence_replays_all_basic_graders(tmp_path):
    original = measured()
    validation_report = report()
    write_runtime_bundle(tmp_path, validation_report, evidence=original)
    replay = rebuild(tmp_path)
    subject = Subject(
        tmp_path, validation_report.manifest, None, None, tmp_path, original
    )
    for grader in (
        RewardWellFormedGrader(),
        ObservationSchemaGrader(),
        StateContractGrader(),
    ):
        assert (
            grader.run(subject).status
            == grader.run(replace(subject, runtime_evidence=replay)).status
        )
    assert json.loads(replay.observation_schema_json) == json.loads(
        original.observation_schema_json
    )
    metadata = json.loads((tmp_path / "collector-evidence.json").read_text())
    assert metadata["evidence_schema_version"] == "1"
    assert metadata["complete"] is True
    assert metadata["redacted"] is False
    sums = (tmp_path / "SHA256SUMS").read_text()
    assert (
        hashlib.sha256((tmp_path / "collector-evidence.json").read_bytes()).hexdigest()
        in sums
    )


def test_saved_schema_reproduces_observation_schema_failure(tmp_path):
    original = replace(
        measured(), observation_schema_json='{"required":["missing-field"]}'
    )
    validation_report = report()
    write_runtime_bundle(tmp_path, validation_report, evidence=original)
    subject = Subject(
        tmp_path, validation_report.manifest, None, None, tmp_path, original
    )
    original_result = ObservationSchemaGrader().run(subject)
    replayed_result = ObservationSchemaGrader().run(
        replace(subject, runtime_evidence=rebuild(tmp_path))
    )
    assert original_result.status.value == "fail"
    assert original_result.status == replayed_result.status
    assert original_result.evidence == replayed_result.evidence


def test_bundle_keeps_each_isolation_session_and_its_completion(tmp_path):
    original = measured()
    interrupted = replace(
        original,
        exchanges=original.exchanges[:2],
        failure_phase="step",
        failure_reason="step failed (KeyboardInterrupt)",
    )
    write_runtime_bundle(
        tmp_path,
        report(),
        evidence=original,
        isolation=IsolationEvidence(sequential=interrupted, fresh=original),
    )
    sequential = json.loads(
        (tmp_path / "isolation-sequential-evidence.json").read_text()
    )
    fresh = json.loads((tmp_path / "isolation-fresh-evidence.json").read_text())
    assert sequential["session"] != fresh["session"]
    assert sequential["complete"] is False
    assert sequential["failure_reason"] == interrupted.failure_reason
    assert fresh["complete"] is True
    assert len(json.loads((tmp_path / sequential["trace_file"]).read_text())) == 2
    assert len(json.loads((tmp_path / fresh["trace_file"]).read_text())) == 4
    sums = (tmp_path / "SHA256SUMS").read_text()
    assert "isolation-sequential-trace.json" in sums
    assert "isolation-fresh-trace.json" in sums


def test_bundle_redacts_oracle_body_and_records_original_digest(tmp_path):
    body = b'{"api_key":"opaque-credential","answer":"canary"}'
    write_runtime_bundle(
        tmp_path,
        report(),
        oracle_http=(HttpProbe(path="oracle/solve.sh", status=403, body=body),),
    )
    probe = json.loads((tmp_path / "oracle-http.json").read_text())[0]
    assert probe["status"] == 403
    assert probe["body"] == {"api_key": "[REDACTED]", "answer": "canary"}
    assert probe["body_sha256"] == hashlib.sha256(body).hexdigest()
    assert probe["retained_bytes"] == len(body)
    assert probe["redacted"] is True
    assert "opaque-credential" not in (tmp_path / "oracle-http.json").read_text()
    assert "oracle-http.json" in (tmp_path / "SHA256SUMS").read_text()


@pytest.mark.parametrize("depth", [60, 61, 62, 63, 64, 65])
def test_http_truncation_flags_describe_the_final_serialized_body(tmp_path, depth):
    original = "canary"
    for _ in range(depth):
        original = [original]
    body = json.dumps(original).encode()
    write_runtime_bundle(
        tmp_path,
        report(),
        oracle_http=(HttpProbe("/oracle", 200, body, redirect_bodies=(body,)),),
    )
    probe = json.loads((tmp_path / "oracle-http.json").read_text())[0]
    for retained in (probe, *probe["redirect_bodies"]):
        if retained["body"] != original:
            assert retained["redacted"] is True
        assert retained["body_sha256"] == hashlib.sha256(body).hexdigest()


@pytest.mark.parametrize(
    "body",
    [
        b'{"api_key":"opaque-credential", BROKEN}',
        b'{"api_\\u006bey":"opaque-credential", BROKEN}',
        b"#!/bin/sh\nexport API_KEY=opaque-credential\n",
        b"export PASSWORD=opaque-credential\n",
        b'{"stdout":"export API_KEY=opaque-credential","answer":"canary"}',
        b'["canary", {"stdout":"export PASSWORD=opaque-credential"}]',
        b'\xef\xbb\xbf{"api_\\u006bey":"opaque-credential", BROKEN}',
    ],
)
def test_unsafe_unstructured_http_bodies_are_omitted_in_every_hop(tmp_path, body):
    write_runtime_bundle(
        tmp_path,
        report(),
        oracle_http=(HttpProbe("/oracle", 200, body, redirect_bodies=(body,)),),
    )
    text = (tmp_path / "oracle-http.json").read_text()
    assert "opaque-credential" not in text
    probe = json.loads(text)[0]
    for retained in (probe, *probe["redirect_bodies"]):
        assert retained["body_omitted"] is True
        assert retained["redacted"] is True
        assert retained["body_sha256"] == hashlib.sha256(body).hexdigest()
        assert retained["retained_bytes"] == len(body)


def test_bundle_keeps_separate_redacted_redirect_documents_and_failure(tmp_path):
    redirect = b'{"api_key":"opaque-credential","answer":"redirect-canary"}'
    write_runtime_bundle(
        tmp_path,
        report(),
        oracle_http=(
            HttpProbe(
                path="oracle/solve.sh",
                status=302,
                body=b"final prefix",
                failure="TimeoutError",
                redirect_bodies=(redirect,),
            ),
        ),
    )
    probe = json.loads((tmp_path / "oracle-http.json").read_text())[0]
    assert probe["failure"] == "TimeoutError"
    assert probe["body"] == "final prefix"
    hop = probe["redirect_bodies"][0]
    assert hop["body"] == {"api_key": "[REDACTED]", "answer": "redirect-canary"}
    assert hop["body_sha256"] == hashlib.sha256(redirect).hexdigest()
    assert hop["redacted"] is probe["redacted"] is True


@pytest.mark.parametrize("prefix", [b"", b"\xef\xbb\xbf"])
def test_nested_harmless_http_strings_survive_every_hop(tmp_path, prefix):
    body = prefix + b'{"output":["completed-probe-prefix", {"answer":"canary"}]}'
    write_runtime_bundle(
        tmp_path,
        report(),
        oracle_http=(HttpProbe("/oracle", 200, body, redirect_bodies=(body,)),),
    )
    probe = json.loads((tmp_path / "oracle-http.json").read_text())[0]
    for hop in (probe, *probe["redirect_bodies"]):
        assert hop["body"] == json.loads(body)
        assert hop["body_omitted"] is hop["redacted"] is False


@pytest.mark.parametrize("prefix", ["", "\ufeff"])
def test_bundle_preserves_exact_numbers_and_types_in_all_json_surfaces(
    tmp_path, prefix
):
    from decimal import Decimal

    raw = (
        prefix
        + '{"number":1.0000000000000001,"float":1e0,"huge":1e400,"integer":1,"text":"1.0000000000000001","api_key":"opaque-credential"}'
    )
    original = RuntimeEvidence(
        exchanges=(WireExchange("step", raw, raw),),
        observation_schema_json=raw,
        reset_observation_schema_json=raw,
        schema_response_json=raw,
    )
    body = raw.encode()
    write_runtime_bundle(
        tmp_path,
        report(),
        evidence=original,
        oracle_http=(HttpProbe("/oracle", 200, body, redirect_bodies=(body,)),),
    )
    trace = json.loads(
        (tmp_path / "collector-trace.json").read_text(), parse_float=Decimal
    )
    metadata = json.loads(
        (tmp_path / "collector-evidence.json").read_text(), parse_float=Decimal
    )
    probe = json.loads(
        (tmp_path / "oracle-http.json").read_text(), parse_float=Decimal
    )[0]
    for value in (
        trace[0]["request_json"],
        trace[0]["response_json"],
        metadata["observation_schema"],
        metadata["reset_observation_schema"],
        metadata["schema_response"],
        probe["body"],
        probe["redirect_bodies"][0]["body"],
    ):
        assert value["number"] == Decimal("1.0000000000000001")
        assert value["huge"] == Decimal("1e400")
        assert type(value["float"]) is Decimal
        assert type(value["integer"]) is int
        assert value["text"] == "1.0000000000000001"
        assert value["api_key"] == "[REDACTED]"
    assert metadata["redacted"] is probe["redacted"] is True
    for hop in (probe, *probe["redirect_bodies"]):
        assert hop["body_sha256"] == hashlib.sha256(body).hexdigest()
        assert hop["retained_bytes"] == len(body)
    manifest = json.loads((tmp_path / "run-manifest.json").read_text())
    assert (
        manifest["json_numbers"]
        == "exact integer and decimal tokens; decode with Decimal"
    )
    assert "opaque-credential" not in "".join(
        path.read_text() for path in tmp_path.iterdir()
    )
    replay = rebuild(tmp_path)
    assert loads(replay.exchanges[0].response_json)["number"] == Decimal(
        "1.0000000000000001"
    )
    for schema in (
        replay.observation_schema_json,
        replay.reset_observation_schema_json,
        replay.schema_response_json,
    ):
        assert loads(schema)["number"] == Decimal("1.0000000000000001")


def test_json_bom_handling_matches_bytes_without_stripping_other_prefixes():
    from decimal import Decimal

    raw = '\ufeff{"number":1.0000000000000001,"text":"\ufeffvalue"}'
    expected = {"number": Decimal("1.0000000000000001"), "text": "\ufeffvalue"}
    for document in (raw, raw.encode(), bytearray(raw.encode())):
        assert loads(document) == expected
    for prefix in ("\ufeff\ufeff", " \ufeff"):
        with pytest.raises(ValueError):
            loads(prefix + "{}")


def test_unsupported_decimal_range_is_visibly_omitted(tmp_path):
    raw = '{"answer":1e9999999999999999999}'
    original = RuntimeEvidence(
        exchanges=(WireExchange("step", raw, raw),),
        observation_schema_json=raw,
        reset_observation_schema_json=raw,
        schema_response_json=raw,
    )
    write_runtime_bundle(
        tmp_path,
        report(),
        evidence=original,
        oracle_http=(HttpProbe("/oracle", 200, raw.encode()),),
    )
    metadata = json.loads((tmp_path / "collector-evidence.json").read_text())
    assert metadata["redacted"] is True
    assert metadata["schema_parse_failed"] is True
    assert metadata["reset_schema_parse_failed"] is True
    assert metadata["schema_response_parse_failed"] is True
    assert len(metadata["omitted_trace_fields"]) == 2
    probe = json.loads((tmp_path / "oracle-http.json").read_text())[0]
    assert probe["redacted"] is probe["body_omitted"] is True


@pytest.mark.parametrize("prefix", ["", "\ufeff"])
@pytest.mark.parametrize(
    "raw",
    [
        '{"value":"earlier-oracle-canary","value":"harmless"}',
        '{"nested":[{"value":"earlier-oracle-canary","val\\u0075e":"harmless"}]}',
        '{"api_key":"opaque-credential","api_key":"harmless"}',
    ],
)
def test_duplicate_members_are_visibly_omitted_from_every_artifact_surface(
    tmp_path, prefix, raw
):
    raw = prefix + raw
    original = RuntimeEvidence(
        exchanges=(WireExchange("step", raw, raw),),
        observation_schema_json=raw,
        reset_observation_schema_json=raw,
        schema_response_json=raw,
    )
    body = raw.encode()
    write_runtime_bundle(
        tmp_path,
        report(),
        evidence=original,
        isolation=IsolationEvidence(original, original),
        oracle_http=(HttpProbe("/oracle", 200, body, redirect_bodies=(body,)),),
    )
    for session in ("collector", "isolation-sequential", "isolation-fresh"):
        metadata = loads((tmp_path / f"{session}-evidence.json").read_text())
        assert metadata["redacted"] is True
        assert metadata["omitted_trace_fields"] == [
            {"exchange_index": 0, "field": "request_json"},
            {"exchange_index": 0, "field": "response_json"},
        ]
        for schema in ("schema", "reset_schema", "schema_response"):
            assert metadata[f"{schema}_available"] is True
            assert metadata[f"{schema}_parse_failed"] is True
    probe = loads((tmp_path / "oracle-http.json").read_text())[0]
    for hop in (probe, *probe["redirect_bodies"]):
        assert hop["body_omitted"] is hop["redacted"] is True
        assert hop["body_sha256"] == hashlib.sha256(body).hexdigest()
        assert hop["retained_bytes"] == len(body)
    assert "opaque-credential" not in "".join(
        path.read_text() for path in tmp_path.iterdir()
    )


@pytest.mark.parametrize("schema", [None, '{"action":{"default":"canary"}}'])
def test_bundle_replays_the_complete_schema_response(tmp_path, schema):
    original = replace(measured(), schema_response_json=schema)
    write_runtime_bundle(tmp_path, report(), evidence=original)
    replay = rebuild(tmp_path)
    assert json.loads(replay.schema_response_json or "null") == json.loads(
        schema or "null"
    )


def test_full_schema_redaction_and_parse_failure_are_visible(tmp_path):
    for schema in ('{"api_key":"opaque-credential"}', "not JSON"):
        directory = tmp_path / ("malformed" if schema == "not JSON" else "secret")
        write_runtime_bundle(
            directory,
            report(),
            evidence=replace(measured(), schema_response_json=schema),
        )
        text = (directory / "collector-evidence.json").read_text()
        metadata = json.loads(text)
        assert metadata["schema_response_available"] is True
        assert metadata["schema_response_parse_failed"] is (schema == "not JSON")
        assert metadata["redacted"] is True
        assert "opaque-credential" not in text


def test_truncated_trace_metadata_preserves_the_collection_failure(tmp_path):
    original = replace(
        measured(), failure_phase="step", failure_reason="step failed (TimeoutError)"
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    metadata = json.loads((tmp_path / "collector-evidence.json").read_text())
    assert metadata["complete"] is False
    replayed = rebuild(tmp_path)
    assert replayed.failure_phase == original.failure_phase
    assert replayed.failure_reason == original.failure_reason


def test_schema_and_trace_redaction_marks_evidence_as_modified(tmp_path):
    original = replace(
        measured(),
        observation_schema_json=json.dumps({"description": "hf_notarealtoken12345"}),
        failure_reason="Authorization: Bearer not-a-real-secret",
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    metadata = json.loads((tmp_path / "collector-evidence.json").read_text())
    assert metadata["redacted"] is True
    assert metadata["observation_schema"]["description"] == "[REDACTED]"
    assert "not-a-real-secret" not in (tmp_path / "collector-evidence.json").read_text()


def test_deep_subject_json_is_bounded_in_artifacts(tmp_path):
    nested = '"leaf"'
    for _ in range(600):
        nested = '{"child":' + nested + "}"
    original = RuntimeEvidence(
        exchanges=(WireExchange("step", "{}", nested),),
        observation_schema_json=nested,
        failure_phase="step",
        failure_reason="step failed (ValueError)",
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    metadata = json.loads((tmp_path / "collector-evidence.json").read_text())
    assert metadata["redacted"] is True
    assert (
        "artifact nesting limit exceeded"
        in (tmp_path / "collector-trace.json").read_text()
    )
    assert (tmp_path / "collector-trace.json").stat().st_size < 20_000


def test_nonfinite_wire_values_remain_valid_artifact_json(tmp_path):
    original = RuntimeEvidence(
        exchanges=(WireExchange("step", "{}", '{"reward":NaN}'),),
        observation_schema_json="{}",
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)

    def reject_constant(value):
        raise ValueError(value)

    trace = json.loads(
        (tmp_path / "collector-trace.json").read_text(), parse_constant=reject_constant
    )
    assert trace[0]["response_json"]["reward"] == {"invalid_number": "nan"}


def test_missing_schema_is_distinct_from_an_advertised_null_schema(tmp_path):
    for schema in (None, "null"):
        directory = tmp_path / ("missing" if schema is None else "null")
        original = replace(measured(), observation_schema_json=schema)
        write_runtime_bundle(directory, report(), evidence=original)
        assert rebuild(directory).observation_schema_json == schema


def test_malformed_wire_omission_is_visible_in_metadata(tmp_path):
    original = RuntimeEvidence(
        exchanges=(WireExchange("step", "{}", "not JSON"),),
        failure_phase="step",
        failure_reason="step failed (JSONDecodeError)",
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    metadata = json.loads((tmp_path / "collector-evidence.json").read_text())
    assert metadata["redacted"] is True
    assert metadata["omitted_trace_fields"] == [
        {"exchange_index": 0, "field": "response_json"}
    ]


@pytest.mark.parametrize(
    "telemetry",
    [
        '{"rubric":[{"config":{"api_key":"private-value"}}]}',
        "{broken",
        '{"rubric":[],"rubric":[]}',
    ],
)
def test_telemetry_redaction_or_omission_marks_bundle_modified(tmp_path, telemetry):
    original = replace(measured(), telemetry_json=telemetry)
    write_runtime_bundle(tmp_path, report(), evidence=original)
    metadata = json.loads((tmp_path / "collector-evidence.json").read_text())
    assert metadata["redacted"] is True
    assert "private-value" not in "".join(
        path.read_text() for path in tmp_path.iterdir()
    )


def test_replay_artifact_retains_transcript_telemetry_identity_and_cleanup(tmp_path):
    sample = replace(
        measured(),
        telemetry_json='{"schema_version":1,"seed":{"value":42}}',
        reset_observation_schema_json='{"type":"object"}',
    )
    original = replace(
        measured(),
        replays=(
            ReplayEvidence("session", sample),
            ReplayEvidence(
                "container",
                sample,
                '{"container_id":"second","image_id":"sha256:abc"}',
                True,
            ),
        ),
        replay_failure_reason="judged replay sampling exceeded total budget",
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    artifact = json.loads((tmp_path / "replays.json").read_text())
    assert artifact["failure_reason"] == original.replay_failure_reason
    assert [row["scope"] for row in artifact["samples"]] == ["session", "container"]
    for row in artifact["samples"]:
        assert row["trace"] == [
            {
                "operation": exchange.operation,
                "request_json": json.loads(exchange.request_json),
                "response_json": json.loads(exchange.response_json),
            }
            for exchange in sample.exchanges
        ]
        assert row["schema"] == json.loads(sample.observation_schema_json)
        assert row["reset_schema"] == json.loads(sample.reset_observation_schema_json)
        assert row["telemetry"] == json.loads(sample.telemetry_json)
        assert row["redacted"] is False
    container = artifact["samples"][1]
    assert container["cleanup_complete"] is True
    assert container["provider"] == {"container_id": "second", "image_id": "sha256:abc"}
    sums = (tmp_path / "SHA256SUMS").read_text()
    digest = hashlib.sha256((tmp_path / "replays.json").read_bytes()).hexdigest()
    assert f"{digest}  replays.json" in sums


def test_replay_artifact_redacts_each_independent_evidence_source(tmp_path):
    sample = RuntimeEvidence(
        exchanges=(
            exchange(
                "step", {"token": "private-request"}, {"value": "hf_notarealtoken12345"}
            ),
        ),
        observation_schema_json='{"description":"Bearer private-schema"}',
        reset_observation_schema_json='{"description":"Bearer private-reset-schema"}',
        telemetry_json='{"rubric":{"api_key":"private-telemetry"}}',
        failure_reason="Authorization: Bearer private-failure",
    )
    original = replace(
        measured(),
        replays=(
            ReplayEvidence("container", sample, '{"secret":"private-provider"}', False),
        ),
        replay_failure_reason="Bearer private-schedule",
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    text = (tmp_path / "replays.json").read_text()
    assert "private-" not in text
    assert "hf_notarealtoken" not in text
    row = json.loads(text)["samples"][0]
    assert row["redacted"] is True
    assert row["cleanup_complete"] is False
    assert row["provider"]["secret"] == "[REDACTED]"


@pytest.mark.parametrize(
    "malformed", ["not-json-private-value", '{"value":"private-first","value":"safe"}']
)
def test_malformed_replay_omissions_are_explicit_and_do_not_leak_raw_data(
    tmp_path, malformed
):
    sample = RuntimeEvidence(
        exchanges=(WireExchange("step", malformed, malformed),),
        observation_schema_json=malformed,
        reset_observation_schema_json=malformed,
        telemetry_json=malformed,
    )
    original = replace(
        measured(), replays=(ReplayEvidence("container", sample, malformed, True),)
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    text = (tmp_path / "replays.json").read_text()
    assert malformed not in text
    row = json.loads(text)["samples"][0]
    assert row["redacted"] is True
    assert row["omitted_trace_fields"] == [
        {"exchange_index": 0, "field": "request_json"},
        {"exchange_index": 0, "field": "response_json"},
    ]
    assert row["omitted_evidence_fields"] == [
        "telemetry",
        "schema",
        "reset_schema",
        "provider",
    ]


def test_replay_artifact_distinguishes_absent_fields_from_json_null(tmp_path):
    samples = tuple(
        ReplayEvidence(
            "session",
            RuntimeEvidence(
                observation_schema_json=value,
                reset_observation_schema_json=value,
                telemetry_json=value,
            ),
            value,
        )
        for value in (None, "null")
    )
    write_runtime_bundle(
        tmp_path, report(), evidence=replace(measured(), replays=samples)
    )
    rows = json.loads((tmp_path / "replays.json").read_text())["samples"]
    for key in ("schema", "reset_schema", "telemetry", "provider"):
        assert rows[0][key] is rows[1][key] is None
        assert rows[0][f"{key}_available"] is False
        assert rows[1][f"{key}_available"] is True


def test_rewriting_bundle_removes_stale_optional_evidence(tmp_path):
    original = replace(
        measured(),
        telemetry_json="{}",
        replays=(ReplayEvidence("session", measured()),),
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    assert (tmp_path / "replays.json").exists()
    assert (tmp_path / "session-telemetry.json").exists()
    write_runtime_bundle(tmp_path, report(), evidence=measured())
    assert not (tmp_path / "replays.json").exists()
    assert not (tmp_path / "session-telemetry.json").exists()
    assert "replays.json" not in (tmp_path / "SHA256SUMS").read_text()


@pytest.mark.parametrize("keep_isolation", [False, True])
def test_rewriting_bundle_removes_stale_isolation_artifacts(tmp_path, keep_isolation):
    original = replace(measured(), telemetry_json='{"schema_version": 1}')
    isolation = IsolationEvidence(sequential=original, fresh=original)
    write_runtime_bundle(tmp_path, report(), isolation=isolation)
    sessions = ("isolation-sequential", "isolation-fresh")
    telemetry_names = {f"{session}-telemetry.json" for session in sessions}
    session_names = {
        f"{session}-{kind}.json"
        for session in sessions
        for kind in ("trace", "evidence")
    }
    assert all((tmp_path / name).is_file() for name in telemetry_names | session_names)
    note = tmp_path / "user-note.txt"
    note.write_text("keep this")

    subsequent = IsolationEvidence(sequential=measured(), fresh=measured())
    write_runtime_bundle(
        tmp_path, report(), isolation=subsequent if keep_isolation else None
    )

    current = {path.name for path in tmp_path.iterdir()}
    assert telemetry_names.isdisjoint(current)
    assert session_names & current == (session_names if keep_isolation else set())
    names_in_checksums = {
        line.split("  ", 1)[1]
        for line in (tmp_path / "SHA256SUMS").read_text().splitlines()
    }
    assert names_in_checksums == current - {"SHA256SUMS", note.name}
    assert note.read_text() == "keep this"


def test_discovery_artifact_retains_true_counts_bounded_previews_and_digest(tmp_path):
    tools = {"tools": []}
    tasks = {
        "splits": [{"name": "train"}],
        "counts": {"train": 100},
        "previews": {"train": ["task-0", "task-1"]},
    }
    original = replace(
        measured(), tools_json=json.dumps(tools), tasks_json=json.dumps(tasks)
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    path = tmp_path / "discovery.json"
    artifact = json.loads(path.read_text())
    assert artifact["tools"] == tools and artifact["tasks"] == tasks
    assert artifact["tools_available"] is artifact["tasks_available"] is True
    assert artifact["tools_error"] is artifact["tasks_error"] is None
    assert artifact["redacted"] is False
    assert (
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  discovery.json"
        in (tmp_path / "SHA256SUMS").read_text()
    )


def test_discovery_artifact_redacts_tool_task_and_error_credentials(tmp_path):
    original = replace(
        measured(),
        tools_json='{"tools":[{"api_key":"private-tool"}]}',
        tasks_json='{"previews":{"train":[{"password":"private-task"}]}}',
        tools_error="Authorization: Bearer private-error",
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    text = (tmp_path / "discovery.json").read_text()
    assert "private-" not in text
    assert json.loads(text)["redacted"] is True


def test_token_redaction_preserves_task_check_identifiers(tmp_path):
    validation_report = report()
    validation_report.results = [
        CheckResult(
            check_id="runtime.task_declaration_accuracy",
            status=CheckStatus.PASS,
            duration_s=0,
        )
    ]
    original = replace(
        measured(),
        tools_json='{"tools":[{"name":"task_declaration_accuracy","description":"sk_thisisafaketoken123"}]}',
    )
    write_runtime_bundle(tmp_path, validation_report, evidence=original)
    assert json.loads(
        (tmp_path / "report.json").read_text()
    ) == validation_report.model_dump(mode="json")
    artifact = json.loads((tmp_path / "discovery.json").read_text())
    assert artifact["tools"]["tools"][0] == {
        "name": "task_declaration_accuracy",
        "description": "[REDACTED]",
    }


@pytest.mark.parametrize(
    "raw",
    ["invalid-private-evidence", '{"value":"invalid-private-first","value":"safe"}'],
)
def test_malformed_discovery_omissions_preserve_collection_failures(tmp_path, raw):
    original = replace(
        measured(),
        tools_json=raw,
        tasks_json=raw,
        tools_error="tool discovery failed (ValueError)",
        tasks_error="task discovery failed (ValueError)",
    )
    write_runtime_bundle(tmp_path, report(), evidence=original)
    text = (tmp_path / "discovery.json").read_text()
    assert "invalid-private" not in text
    artifact = json.loads(text)
    assert artifact["redacted"] is True
    assert artifact["omitted_fields"] == ["tools", "tasks"]
    assert artifact["tools_error"] == original.tools_error
    assert artifact["tasks_error"] == original.tasks_error


def test_discovery_distinguishes_missing_from_null_and_removes_stale_artifact(tmp_path):
    original = replace(measured(), tasks_json="null")
    write_runtime_bundle(tmp_path, report(), evidence=original)
    artifact = json.loads((tmp_path / "discovery.json").read_text())
    assert artifact["tools"] is artifact["tasks"] is None
    assert artifact["tools_available"] is False and artifact["tasks_available"] is True
    write_runtime_bundle(tmp_path, report())
    assert not (tmp_path / "discovery.json").exists()
    assert "discovery.json" not in (tmp_path / "SHA256SUMS").read_text()


def test_redaction_preserves_token_metadata_and_filters_secret_keys():
    from openenv.validation.runtime.artifacts import _redact

    secret = "hf_abcdefghijk123456789"
    source = {
        "task_distribution": "task_distribution",
        "max_tokens": 100,
        "prompt_token_ids": [1, 2, 3],
        "access_token": "opaque-credential",
        secret: {"description": "public"},
        "nested": {"key": secret},
    }
    filtered = _redact(source)
    assert filtered["task_distribution"] == "task_distribution"
    assert filtered["max_tokens"] == 100
    assert filtered["prompt_token_ids"] == [1, 2, 3]
    assert filtered["access_token"] == "[REDACTED]"
    assert secret not in json.dumps(filtered)


@pytest.mark.parametrize(
    "reset_schema", [None, "null", '{"required":["missing-reset-field"]}']
)
def test_reset_schema_bundle_preserves_selection_and_grader_result(
    tmp_path, reset_schema
):
    original = replace(measured(), reset_observation_schema_json=reset_schema)
    validation_report = report()
    write_runtime_bundle(tmp_path, validation_report, evidence=original)
    replay = rebuild(tmp_path)
    if reset_schema is None:
        assert replay.reset_observation_schema_json is None
    else:
        assert json.loads(replay.reset_observation_schema_json) == json.loads(
            reset_schema
        )
    subject = Subject(
        tmp_path, validation_report.manifest, None, None, tmp_path, original
    )
    expected = ObservationSchemaGrader().run(subject)
    actual = ObservationSchemaGrader().run(replace(subject, runtime_evidence=replay))
    assert actual.status == expected.status
    assert actual.evidence == expected.evidence


@pytest.mark.parametrize(
    "schema,parse_failed",
    [("not JSON", True), ('{"description":"hf_abcdefghijk123456789"}', False)],
)
def test_reset_schema_omission_or_redaction_is_visible(tmp_path, schema, parse_failed):
    write_runtime_bundle(
        tmp_path,
        report(),
        evidence=replace(measured(), reset_observation_schema_json=schema),
    )
    text = (tmp_path / "collector-evidence.json").read_text()
    metadata = json.loads(text)
    assert metadata["reset_schema_available"] is True
    assert metadata["reset_schema_parse_failed"] is parse_failed
    assert metadata["redacted"] is True
    assert "hf_abcdefghijk123456789" not in text
