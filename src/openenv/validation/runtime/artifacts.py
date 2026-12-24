"""Small, bounded reproduction bundles; reports remain the public result contract."""

import hashlib
import math
import platform
import re
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

from .json_values import dumps, loads

_SECRET_KEY = re.compile(r"(?i)(password|secret|token|authorization|api[_-]?key)")
_TOKEN_METADATA_KEYS = {"max_tokens", "prompt_token_ids"}
_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])(?:hf_[A-Za-z0-9]{8,}|(?:sk|ghp|github_pat)[-_][A-Za-z0-9_-]{8,}|(?i:bearer)\s+\S+)"
)
_MAX_ARTIFACT_DEPTH = 64


def _unique_object(pairs):
    # A dict cannot retain earlier duplicate values for redaction or replay.
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate JSON object members")
    return value


def _redact(value, *, depth=0):
    if depth >= _MAX_ARTIFACT_DEPTH and isinstance(value, (dict, list)):
        return {"omitted": "artifact nesting limit exceeded"}
    if isinstance(value, dict):
        return {
            _TOKEN.sub("[REDACTED]", key): "[REDACTED]"
            if _SECRET_KEY.search(key) and key not in _TOKEN_METADATA_KEYS
            else _redact(child, depth=depth + 1)
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_redact(child, depth=depth + 1) for child in value]
    if isinstance(value, str):
        return _TOKEN.sub("[REDACTED]", value)
    if isinstance(value, float) and not math.isfinite(value):
        return {"invalid_number": str(value)}
    if isinstance(value, Decimal) and not value.is_finite():
        return {"invalid_number": str(value).lower()}
    return value


def _recording(evidence, trace_file):
    """Use the same redaction and completion metadata for every session."""
    trace = []
    collector_metadata = None
    if evidence:
        omitted_fields = []
        for index, exchange in enumerate(evidence.exchanges):
            row = asdict(exchange)
            for key in ("request_json", "response_json"):
                try:
                    row[key] = loads(row[key], object_pairs_hook=_unique_object)
                except (ValueError, ArithmeticError, RecursionError):
                    row[key] = "[malformed or unsupported response omitted]"
                    omitted_fields.append({"exchange_index": index, "field": key})
            trace.append(row)
        schema = None
        schema_parse_failed = False
        if evidence.observation_schema_json is not None:
            try:
                schema = loads(
                    evidence.observation_schema_json, object_pairs_hook=_unique_object
                )
            except (ValueError, ArithmeticError, RecursionError):
                schema_parse_failed = True
        reset_schema = None
        reset_schema_parse_failed = False
        if evidence.reset_observation_schema_json is not None:
            try:
                reset_schema = loads(
                    evidence.reset_observation_schema_json,
                    object_pairs_hook=_unique_object,
                )
            except (ValueError, ArithmeticError, RecursionError):
                reset_schema_parse_failed = True
        schema_response = None
        schema_response_parse_failed = False
        if evidence.schema_response_json is not None:
            try:
                schema_response = loads(
                    evidence.schema_response_json, object_pairs_hook=_unique_object
                )
            except (ValueError, ArithmeticError, RecursionError):
                schema_response_parse_failed = True
        collector_metadata = {
            "evidence_schema_version": "1",
            "trace_file": trace_file,
            "observation_schema": schema,
            "schema_available": evidence.observation_schema_json is not None,
            "schema_parse_failed": schema_parse_failed,
            "reset_observation_schema": reset_schema,
            "reset_schema_available": evidence.reset_observation_schema_json
            is not None,
            "reset_schema_parse_failed": reset_schema_parse_failed,
            "schema_response": schema_response,
            "schema_response_available": evidence.schema_response_json is not None,
            "schema_response_parse_failed": schema_response_parse_failed,
            "omitted_trace_fields": omitted_fields,
            "failure_phase": evidence.failure_phase,
            "failure_reason": evidence.failure_reason,
            "telemetry_error": evidence.telemetry_error,
            "telemetry_unavailable": evidence.telemetry_unavailable,
            "complete": evidence.failure_phase is None
            and evidence.failure_reason is None,
        }
        collector_metadata["redacted"] = (
            bool(omitted_fields)
            or schema_parse_failed
            or reset_schema_parse_failed
            or schema_response_parse_failed
            or _redact(trace) != trace
            or _redact(collector_metadata) != collector_metadata
        )
    return trace, collector_metadata


def _http_body(body):
    text = body.decode("utf-8", errors="replace")
    omitted = False
    try:
        value = loads(text.lstrip("\ufeff"), object_pairs_hook=_unique_object)
    except (ValueError, ArithmeticError, RecursionError):
        value = text
        # Unparseable JSON loses the key context used by the structured redactor.
        omitted = text.lstrip("\ufeff \t\r\n").startswith(("{", "[", '"'))
    pending = [value]
    while pending and not omitted:
        child = pending.pop()
        if isinstance(child, dict):
            pending.extend(child.values())
        elif isinstance(child, list):
            pending.extend(child)
        elif isinstance(child, str) and _SECRET_KEY.search(child):
            omitted = True
    if omitted:
        value = "[unstructured body omitted]"
    return {
        "body": value,
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "retained_bytes": len(body),
        "body_omitted": omitted,
        "redacted": omitted or _redact(value) != value or text.encode("utf-8") != body,
    }


def write_runtime_bundle(
    directory: Path,
    report,
    *,
    plan=None,
    evidence=None,
    provider=None,
    cleanup=None,
    isolation=None,
    oracle_http=(),
):
    """Write a credential-filtered trace, source/policy/plan provenance and coverage."""
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    coverage = {
        "requested_runtime_checks": [
            r.check_id for r in report.results if r.check_id.startswith("runtime.")
        ],
        "executed": [r.check_id for r in report.results if r.status.value != "skip"],
        "incomplete": [r.check_id for r in report.results if r.status.value == "skip"],
    }
    files["coverage.json"] = coverage
    files["report.json"] = report.model_dump(mode="json")
    files["cleanup.json"] = cleanup or {"required": False}
    if plan:
        files["runtime-plan.json"] = plan.model_dump(mode="json")
    files["run-manifest.json"] = {
        "bundle_schema_version": "1",
        "json_numbers": "exact integer and decimal tokens; decode with Decimal",
        "source_digest": report.source_digest,
        "policy_version": report.policy_version,
        "manifest_schema_version": report.manifest.manifest_schema_version
        if report.manifest
        else None,
        "plan_digest": hashlib.sha256(plan.model_dump_json().encode()).hexdigest()
        if plan
        else None,
        "plan_redacted": bool(
            plan
            and _redact(plan.model_dump(mode="json")) != plan.model_dump(mode="json")
        ),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "provider": provider or {},
    }
    recordings = [("collector", evidence)]
    if isolation is not None:
        recordings.extend(
            [
                ("isolation-sequential", isolation.sequential),
                ("isolation-fresh", isolation.fresh),
            ]
        )
    for session, recording in recordings:
        trace_file = f"{session}-trace.json"
        trace, metadata = _recording(recording, trace_file)
        if metadata is not None:
            metadata["session"] = session
            if recording.telemetry_json is not None:
                try:
                    telemetry = loads(
                        recording.telemetry_json, object_pairs_hook=_unique_object
                    )
                    telemetry_file = (
                        "session-telemetry.json"
                        if session == "collector"
                        else f"{session}-telemetry.json"
                    )
                    files[telemetry_file] = telemetry
                    metadata["redacted"] |= _redact(telemetry) != telemetry
                except (ValueError, ArithmeticError, RecursionError):
                    metadata["telemetry_error"] = "malformed telemetry omitted"
                    metadata["redacted"] = True
        files[trace_file] = trace
        files[f"{session}-evidence.json"] = metadata
    probes = []
    for probe in oracle_http:
        row = asdict(probe)
        row.update(_http_body(row.pop("body")))
        row["redirect_bodies"] = [_http_body(body) for body in row["redirect_bodies"]]
        row["redacted"] |= any(body["redacted"] for body in row["redirect_bodies"])
        probes.append(row)
    retained_probes = _redact(probes)
    # Evaluate modification flags at their actual depth in the saved document.
    for original, retained in zip(probes, retained_probes):
        retained["redacted"] |= original["body"] != retained["body"]
        for before, after in zip(
            original["redirect_bodies"], retained["redirect_bodies"]
        ):
            after["redacted"] |= before["body"] != after["body"]
            retained["redacted"] |= after["redacted"]
    files["oracle-http.json"] = retained_probes
    if evidence:
        discovery = {}
        omitted = []
        for name in ("tools", "tasks"):
            raw = getattr(evidence, name + "_json")
            discovery[name + "_available"] = raw is not None
            discovery[name + "_error"] = getattr(evidence, name + "_error")
            if name == "tools":
                discovery["tools_unavailable"] = evidence.tools_unavailable
            try:
                discovery[name] = (
                    loads(raw, object_pairs_hook=_unique_object)
                    if raw is not None
                    else None
                )
            except (ValueError, ArithmeticError, RecursionError):
                discovery[name] = "[malformed evidence omitted]"
                omitted.append(name)
        discovery["omitted_fields"] = omitted
        discovery["redacted"] = bool(omitted) or _redact(discovery) != discovery
        files["discovery.json"] = discovery
    if evidence and (evidence.replays or evidence.replay_failure_reason):
        samples = []
        for replay in evidence.replays:
            sample = replay.evidence
            row = {
                "scope": replay.scope,
                "cleanup_complete": replay.cleanup_complete,
                "failure_phase": sample.failure_phase,
                "failure_reason": sample.failure_reason,
                "telemetry_error": sample.telemetry_error,
                "telemetry_unavailable": sample.telemetry_unavailable,
                "trace": [],
                "omitted_trace_fields": [],
                "omitted_evidence_fields": [],
            }
            for index, exchange in enumerate(sample.exchanges):
                item = {"operation": exchange.operation}
                for key in ("request_json", "response_json"):
                    try:
                        item[key] = loads(
                            getattr(exchange, key), object_pairs_hook=_unique_object
                        )
                    except (ValueError, ArithmeticError, RecursionError):
                        item[key] = "[malformed response omitted]"
                        row["omitted_trace_fields"].append(
                            {"exchange_index": index, "field": key}
                        )
                row["trace"].append(item)
            for key, raw in (
                ("telemetry", sample.telemetry_json),
                ("schema", sample.observation_schema_json),
                ("reset_schema", sample.reset_observation_schema_json),
                ("provider", replay.provider_json),
            ):
                row[f"{key}_available"] = raw is not None
                try:
                    row[key] = (
                        loads(raw, object_pairs_hook=_unique_object)
                        if raw is not None
                        else None
                    )
                except (ValueError, ArithmeticError, RecursionError):
                    row[key] = "[malformed evidence omitted]"
                    row["omitted_evidence_fields"].append(key)
            row["redacted"] = (
                bool(row["omitted_trace_fields"])
                or bool(row["omitted_evidence_fields"])
                or _redact(row) != row
            )
            samples.append(row)
        files["replays.json"] = {
            "schema_version": "1",
            "failure_reason": evidence.replay_failure_reason,
            "samples": samples,
        }
    for name in (
        "runtime-plan.json",
        "session-telemetry.json",
        "isolation-sequential-trace.json",
        "isolation-sequential-evidence.json",
        "isolation-sequential-telemetry.json",
        "isolation-fresh-trace.json",
        "isolation-fresh-evidence.json",
        "isolation-fresh-telemetry.json",
        "replays.json",
        "discovery.json",
    ):
        if name not in files:
            (directory / name).unlink(missing_ok=True)
    digests = []
    for name, value in files.items():
        payload = (dumps(_redact(value)) + "\n").encode()
        (directory / name).write_bytes(payload)
        digests.append(f"{hashlib.sha256(payload).hexdigest()}  {name}\n")
    (directory / "SHA256SUMS").write_text("".join(digests))
