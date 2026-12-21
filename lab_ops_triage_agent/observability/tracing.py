"""OpenTelemetry tracing setup and span helpers.

An SDK tracer provider is always installed, even with no exporter, so that
spans created by ADK and by this package carry valid trace IDs for log
correlation. Spans are only exported when ``LAB_OPS_TRACE_EXPORTER`` is set
to ``otlp`` or ``cloud_trace``.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span

from lab_ops_triage_agent import __version__
from lab_ops_triage_agent.config import APP_NAME, Settings, get_settings
from lab_ops_triage_agent.observability.redaction import redact_text

logger = structlog.get_logger(__name__)

TRACER_NAME = "lab_ops_triage_agent"

_exporter_attached = False


def _build_exporter(settings: Settings) -> SpanExporter | None:
    if settings.trace_exporter == "otlp":
        # Endpoint and headers come from the standard OTEL_EXPORTER_OTLP_* variables.
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        return OTLPSpanExporter()
    if settings.trace_exporter == "cloud_trace":
        try:
            from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
        except ImportError:
            logger.warning(
                "cloud_trace_exporter_unavailable",
                hint="Install the optional 'gcp' extra to export spans to Cloud Trace.",
            )
            return None
        return CloudTraceSpanExporter(project_id=settings.google_cloud_project)
    return None


def configure_tracing(
    settings: Settings | None = None,
    *,
    span_exporter: SpanExporter | None = None,
    batch: bool = True,
) -> TracerProvider:
    """Install an SDK tracer provider and attach the configured exporter.

    If the hosting runtime (for example ``adk web --otel_to_cloud``) already
    installed an SDK provider, it is reused rather than replaced. The exporter
    is attached at most once per process.

    Args:
        settings: Settings to use. Defaults to the process-wide settings.
        span_exporter: Exporter to attach instead of the one named in settings.
        batch: Use a batching span processor. Tests pass ``False`` to export
            spans synchronously.

    Returns:
        The active SDK tracer provider.
    """
    global _exporter_attached
    resolved = settings or get_settings()

    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": APP_NAME,
                    "service.version": __version__,
                    "deployment.environment": resolved.environment,
                }
            )
        )
        trace.set_tracer_provider(provider)

    if not _exporter_attached:
        exporter = span_exporter or _build_exporter(resolved)
        if exporter is not None:
            processor = BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
            provider.add_span_processor(processor)
            _exporter_attached = True
            logger.info("tracing_exporter_attached", exporter=type(exporter).__name__)
    return provider


def get_tracer() -> trace.Tracer:
    """Return this package's tracer.

    Returns:
        A tracer bound to the globally configured provider.
    """
    return trace.get_tracer(TRACER_NAME, __version__)


def clean_attributes(attributes: Mapping[str, Any] | None) -> dict[str, str | bool | int | float]:
    """Convert arbitrary values into redacted, OpenTelemetry-safe attributes.

    Args:
        attributes: Raw attribute values. ``None`` values are dropped.

    Returns:
        Attributes limited to primitive types, with strings redacted.
    """
    cleaned: dict[str, str | bool | int | float] = {}
    for key, value in (attributes or {}).items():
        if value is None:
            continue
        if isinstance(value, bool | int | float):
            cleaned[key] = value
        else:
            cleaned[key] = redact_text(str(value))
    return cleaned


def start_span(name: str, attributes: Mapping[str, Any] | None = None) -> Span:
    """Start a span that the caller ends explicitly.

    Used by plugins, whose "before" and "after" callbacks are separate calls.
    The span becomes a child of whatever span is current, but is not itself
    made current.

    Args:
        name: Span name.
        attributes: Span attributes. Strings are redacted.

    Returns:
        The started span. The caller must call ``end()`` on it.
    """
    return get_tracer().start_span(name, attributes=clean_attributes(attributes))


@contextmanager
def traced_span(name: str, attributes: Mapping[str, Any] | None = None) -> Iterator[Span]:
    """Run a block inside a current span, recording any exception on it.

    Args:
        name: Span name.
        attributes: Span attributes. Strings are redacted.

    Yields:
        The active span.
    """
    with get_tracer().start_as_current_span(name, attributes=clean_attributes(attributes)) as span:
        yield span


def span_ids(span: Span | None) -> dict[str, str]:
    """Return the trace and span IDs of a span as log-friendly hex strings.

    Args:
        span: A span, or ``None``.

    Returns:
        A dict with ``trace_id`` and ``span_id``, or an empty dict when the
        span is missing or not recording a valid context.
    """
    if span is None:
        return {}
    context = span.get_span_context()
    if not context.is_valid:
        return {}
    return {
        "trace_id": format(context.trace_id, "032x"),
        "span_id": format(context.span_id, "016x"),
    }
