"""Observability: PII redaction, structured JSON logging and tracing."""

import io
import json
import logging
import sys
from types import SimpleNamespace

import pytest
import structlog
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import StatusCode

from lab_ops_triage_agent.config import Settings
from lab_ops_triage_agent.observability import tracing
from lab_ops_triage_agent.observability.redaction import (
    SENSITIVE_VALUE_PLACEHOLDER,
    DlpRedactor,
    PiiRedactor,
    build_redactor,
    find_pii,
    redact_text,
    redact_value,
)
from lab_ops_triage_agent.observability.structured_logging import configure_logging, pseudonymize
from lab_ops_triage_agent.observability.tracing import (
    clean_attributes,
    configure_tracing,
    span_ids,
    start_span,
    traced_span,
)

# Synthetic values only. Credential-shaped strings are assembled at runtime so
# that no scanner mistakes this test file for a leaked secret.
EMAIL = "jane.doe@example.com"
PHONE = "+1 415-555-0134"
SSN = "078-05-1120"
CARD = "4111 1111 1111 1111"
IP = "203.0.113.42"
FAKE_API_KEY = "AI" + "za" + "B" * 35
FAKE_OAUTH = "ya" + "29." + "c" * 30
FAKE_BEARER = "Bearer " + "d" * 32
FAKE_PRIVATE_KEY = "-----BEGIN " + "PRIVATE KEY-----\nabc123\n-----END " + "PRIVATE KEY-----"


# ---------------------------------------------------------------- redaction


@pytest.mark.parametrize(
    ("raw", "marker"),
    [
        (EMAIL, "[REDACTED_EMAIL]"),
        (PHONE, "[REDACTED_PHONE]"),
        ("(415) 555-0134", "[REDACTED_PHONE]"),
        (SSN, "[REDACTED_SSN]"),
        (CARD, "[REDACTED_CREDIT_CARD]"),
        ("4111111111111111", "[REDACTED_CREDIT_CARD]"),
        (IP, "[REDACTED_IP_ADDRESS]"),
        (FAKE_API_KEY, "[REDACTED_API_KEY]"),
        (FAKE_OAUTH, "[REDACTED_OAUTH_TOKEN]"),
        (FAKE_BEARER, "[REDACTED_BEARER_TOKEN]"),
        (FAKE_PRIVATE_KEY, "[REDACTED_PRIVATE_KEY]"),
    ],
)
def test_each_pii_and_credential_type_is_redacted(raw, marker):
    redacted = redact_text(f"Customer wrote: {raw} and asked for help.")
    assert marker in redacted
    assert raw not in redacted
    assert redacted.startswith("Customer wrote: ") and redacted.endswith(" and asked for help.")


@pytest.mark.parametrize(
    "text",
    [
        "Incident INC-1001 affects checkout-api; see runbook RB-101.",
        "Order ORD-20001 on account ACC-3001 was 1200.00 USD.",
        "Opened at 2026-01-15T08:12:00Z, page PG-7001, refund RF-9001, case CASE-5001.",
        "Masked contact a***@example.com for Avery L.",
        "Error rate 7 percent, p95 2.8 seconds, 4111111111111112 is not a valid card.",
        "trace 4bf92f3577b34da6a3ce929d0e0e4736 span 00f067aa0ba902b7",
    ],
)
def test_business_identifiers_are_not_redacted(text):
    assert redact_text(text) == text


def test_find_pii_reports_types_without_values():
    findings = find_pii(f"Reach {EMAIL} or {PHONE}; card {CARD}.")
    assert findings == ["CREDIT_CARD", "EMAIL", "PHONE"]
    assert find_pii("Incident INC-1001 is investigating.") == []
    assert find_pii("4111111111111112") == [], "a number failing the Luhn check is not a card"


def test_redact_value_walks_nested_containers_and_masks_credential_keys():
    payload = {
        "customer": {"email": EMAIL, "notes": [f"call {PHONE}", ("tuple", IP)]},
        "password": "hunter2",
        "api_key": "abc",
        "auth_token": None,
        "amount_usd": 180.0,
        "eligible": True,
    }
    assert redact_value(payload) == {
        "customer": {
            "email": "[REDACTED_EMAIL]",
            "notes": ["call [REDACTED_PHONE]", ("tuple", "[REDACTED_IP_ADDRESS]")],
        },
        "password": SENSITIVE_VALUE_PLACEHOLDER,
        "api_key": SENSITIVE_VALUE_PLACEHOLDER,
        "auth_token": None,
        "amount_usd": 180.0,
        "eligible": True,
    }
    assert payload["customer"]["email"] == EMAIL, "the input must not be mutated"


class FakeDlpClient:
    def __init__(self, *, fail: bool = False):
        self.requests: list[dict] = []
        self._fail = fail

    def deidentify_content(self, request):
        self.requests.append(request)
        if self._fail:
            raise RuntimeError("dlp unavailable")
        value = request["item"]["value"].replace("Jane Doe", "[PERSON_NAME]")
        return SimpleNamespace(item=SimpleNamespace(value=value))


async def test_deep_redaction_runs_regex_first_then_dlp():
    client = FakeDlpClient()
    redactor = PiiRedactor(DlpRedactor("demo-project", client=client))
    assert redactor.dlp_enabled
    result = await redactor.redact_text_deep(f"Jane Doe at {EMAIL}")
    assert result == "[PERSON_NAME] at [REDACTED_EMAIL]"
    request = client.requests[0]
    assert request["parent"] == "projects/demo-project/locations/global"
    assert EMAIL not in request["item"]["value"], "regex must run before text leaves the process"
    assert {"name": "PERSON_NAME"} in request["inspect_config"]["info_types"]


async def test_dlp_failure_falls_back_to_the_regex_result_never_to_raw_text(log_events):
    redactor = PiiRedactor(DlpRedactor("demo-project", client=FakeDlpClient(fail=True)))
    result = await redactor.redact_text_deep(f"Jane Doe at {EMAIL}")
    assert result == "Jane Doe at [REDACTED_EMAIL]"
    assert [event["event"] for event in log_events] == ["dlp_redaction_failed"]


async def test_deep_redaction_without_dlp_is_regex_only():
    redactor = PiiRedactor()
    assert not redactor.dlp_enabled
    assert await redactor.redact_text_deep(EMAIL) == "[REDACTED_EMAIL]"


def test_dlp_is_only_enabled_with_both_the_flag_and_a_project():
    assert not build_redactor(Settings()).dlp_enabled
    assert not build_redactor(Settings(dlp_enabled=True)).dlp_enabled
    assert not build_redactor(Settings(google_cloud_project="demo-project")).dlp_enabled
    assert build_redactor(
        Settings(dlp_enabled=True, google_cloud_project="demo-project")
    ).dlp_enabled


# ------------------------------------------------------------------ logging


@pytest.fixture
def json_logs():
    """Route logging to an in-memory stream, restoring the default afterwards."""
    stream = io.StringIO()

    def lines() -> list[dict]:
        return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]

    configure_logging(Settings(google_cloud_project="demo-project"), stream=stream)
    yield lines
    configure_logging(Settings(), stream=sys.stdout)


def test_logs_are_json_with_trace_ids_and_redacted_values(json_logs):
    with traced_span("test.logging") as span:
        structlog.get_logger("lab_ops.test").info(
            "order_lookup", customer_email=EMAIL, order_id="ORD-20001", amount_usd=180.0
        )
    context = span.get_span_context()
    (entry,) = json_logs()

    assert entry["event"] == "order_lookup"
    assert entry["level"] == "info"
    assert entry["severity"] == "INFO"
    assert entry["logger"] == "lab_ops.test"
    assert entry["timestamp"].endswith("Z")
    assert entry["trace_id"] == format(context.trace_id, "032x")
    assert entry["span_id"] == format(context.span_id, "016x")
    assert entry["logging.googleapis.com/trace"] == (
        f"projects/demo-project/traces/{entry['trace_id']}"
    )
    assert entry["customer_email"] == "[REDACTED_EMAIL]"
    assert entry["order_id"] == "ORD-20001"
    assert entry["amount_usd"] == 180.0


def test_standard_library_logs_use_the_same_json_pipeline(json_logs):
    with traced_span("test.stdlib"):
        logging.getLogger("third.party").warning("contact %s about INC-1001", EMAIL)
    (entry,) = json_logs()
    assert entry["event"] == "contact [REDACTED_EMAIL] about INC-1001"
    assert entry["level"] == "warning"
    assert len(entry["trace_id"]) == 32


def test_logs_outside_a_span_have_no_trace_fields(json_logs):
    structlog.get_logger("lab_ops.test").info("no_span")
    (entry,) = json_logs()
    assert "trace_id" not in entry and "span_id" not in entry


def test_exceptions_in_logs_are_redacted(json_logs):
    try:
        raise ValueError(f"lookup failed for {EMAIL}")
    except ValueError:
        structlog.get_logger("lab_ops.test").exception("lookup_failed")
    (entry,) = json_logs()
    assert "ValueError" in entry["exception"]
    assert EMAIL not in json.dumps(entry)


def test_log_level_is_respected(json_logs):
    structlog.get_logger("lab_ops.test").debug("too_quiet")
    assert json_logs() == []


def test_pseudonymize_is_stable_and_hides_the_identifier():
    reference = pseudonymize("jane.doe")
    assert reference == pseudonymize("jane.doe")
    assert reference != pseudonymize("john.doe")
    assert reference.startswith("u_") and "jane" not in reference
    assert pseudonymize(None) is None


# ------------------------------------------------------------------ tracing


def test_a_real_sdk_provider_is_installed_and_reused():
    provider = trace.get_tracer_provider()
    assert isinstance(provider, TracerProvider)
    assert configure_tracing() is provider


def test_traced_span_exports_redacted_attributes(span_exporter):
    with traced_span("lab_ops.test.span", {"note": f"mail {EMAIL}", "count": 3, "skip": None}):
        pass
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "lab_ops.test.span"
    assert dict(span.attributes) == {"note": "mail [REDACTED_EMAIL]", "count": 3}


def test_traced_span_records_exceptions(span_exporter):
    with pytest.raises(RuntimeError), traced_span("lab_ops.test.failure"):
        raise RuntimeError("boom")
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert [event.name for event in span.events] == ["exception"]


def test_start_span_is_a_child_of_the_current_span(span_exporter):
    with traced_span("parent") as parent:
        child = start_span("child", {"lab_ops.tool.name": "lookup_incident_by_id"})
        child.end()
    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    assert spans["child"].parent.span_id == parent.get_span_context().span_id
    assert spans["child"].context.trace_id == parent.get_span_context().trace_id


def test_span_ids_and_attribute_cleaning():
    assert span_ids(None) == {}
    with traced_span("ids") as span:
        ids = span_ids(span)
    assert len(ids["trace_id"]) == 32 and len(ids["span_id"]) == 16
    assert clean_attributes({"a": True, "b": 1.5, "c": ["x"], "d": None}) == {
        "a": True,
        "b": 1.5,
        "c": "['x']",
    }
    assert clean_attributes(None) == {}


def test_exporter_selection(monkeypatch):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    assert tracing._build_exporter(Settings()) is None
    assert isinstance(tracing._build_exporter(Settings(trace_exporter="otlp")), OTLPSpanExporter)
    # Without the optional gcp extra, Cloud Trace degrades to no exporter.
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.cloud_trace", None)
    assert tracing._build_exporter(Settings(trace_exporter="cloud_trace")) is None
