"""Structured JSON logging with trace ID injection and PII redaction.

Both structlog loggers and standard-library loggers (including ADK's own)
are rendered through the same processor chain, so every log line is JSON,
carries the active OpenTelemetry trace and span IDs, and has been redacted.
"""

import hashlib
import logging
import sys
from collections.abc import MutableMapping
from typing import Any, TextIO

import structlog
from opentelemetry import trace

from lab_ops_triage_agent.config import Settings, get_settings
from lab_ops_triage_agent.observability.redaction import redact_value

EventDict = MutableMapping[str, Any]

# Keys whose values are identifiers or metadata that must stay intact for
# correlation. Everything else is passed through the redactor.
_UNREDACTED_KEYS = frozenset(
    {"timestamp", "level", "severity", "logger", "trace_id", "span_id", "event"}
)


def pseudonymize(identifier: str | None) -> str | None:
    """Return a stable, non-reversible reference for a user identifier.

    Args:
        identifier: Raw identifier such as a user ID. May be ``None``.

    Returns:
        A short SHA-256 based reference, or ``None`` when no identifier is given.
    """
    if not identifier:
        return None
    return "u_" + hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:12]


def add_trace_context(_logger: Any, _method: str, event_dict: EventDict) -> EventDict:
    """Inject the active OpenTelemetry trace and span IDs into a log event.

    IDs that the caller bound explicitly are kept.

    Args:
        _logger: Unused structlog logger argument.
        _method: Unused structlog method name argument.
        event_dict: The log event being built.

    Returns:
        The event with ``trace_id`` and ``span_id`` set when a span is active.
    """
    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        event_dict.setdefault("trace_id", format(context.trace_id, "032x"))
        event_dict.setdefault("span_id", format(context.span_id, "016x"))
    return event_dict


def add_cloud_logging_fields(project_id: str | None) -> structlog.typing.Processor:
    """Build a processor that adds Google Cloud Logging correlation fields.

    Args:
        project_id: Google Cloud project ID, or ``None`` outside Google Cloud.

    Returns:
        A processor that sets ``severity`` and, when a project and trace ID are
        known, the ``logging.googleapis.com/trace`` field used by Cloud Logging
        to link log entries to Cloud Trace.
    """

    def processor(_logger: Any, _method: str, event_dict: EventDict) -> EventDict:
        level = event_dict.get("level")
        if isinstance(level, str):
            event_dict["severity"] = level.upper()
        trace_id = event_dict.get("trace_id")
        if project_id and trace_id:
            event_dict["logging.googleapis.com/trace"] = f"projects/{project_id}/traces/{trace_id}"
        return event_dict

    return processor


def redact_event(_logger: Any, _method: str, event_dict: EventDict) -> EventDict:
    """Redact PII and credentials from every value in a log event.

    Args:
        _logger: Unused structlog logger argument.
        _method: Unused structlog method name argument.
        event_dict: The log event being built.

    Returns:
        The event with all non-metadata values redacted.
    """
    for key in list(event_dict):
        if key in _UNREDACTED_KEYS or key.startswith("_"):
            continue
        event_dict[key] = redact_value({key: event_dict[key]})[key]
    event = event_dict.get("event")
    if isinstance(event, str):
        event_dict["event"] = redact_value(event)
    return event_dict


def configure_logging(settings: Settings | None = None, *, stream: TextIO | None = None) -> None:
    """Configure structlog and the standard library root logger.

    Safe to call more than once: the root handler is replaced, not stacked.

    Args:
        settings: Settings to use. Defaults to the process-wide settings.
        stream: Output stream. Defaults to ``sys.stdout``.
    """
    resolved = settings or get_settings()
    level = logging.getLevelNamesMapping().get(resolved.log_level.upper(), logging.INFO)

    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        add_trace_context,
        add_cloud_logging_fields(resolved.google_cloud_project),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        redact_event,
    ]
    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer(sort_keys=True)
        if resolved.log_json
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared_processors,
            processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, renderer],
        )
    )
    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level)
