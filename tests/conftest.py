"""Shared pytest fixtures."""

from collections.abc import Iterator

import pytest
import structlog
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

# Importing the agent module runs the one-time logging and tracing bootstrap
# here, at collection time, rather than in the middle of a test.
from lab_ops_triage_agent import agent as _agent  # noqa: F401
from lab_ops_triage_agent.config import get_settings
from lab_ops_triage_agent.observability.redaction import get_redactor
from lab_ops_triage_agent.observability.tracing import configure_tracing
from lab_ops_triage_agent.tools.store import get_store

_SPAN_EXPORTER = InMemorySpanExporter()
configure_tracing(span_exporter=_SPAN_EXPORTER, batch=False)


@pytest.fixture(autouse=True)
def _isolate_state() -> Iterator[None]:
    """Reset the fixture store and cached settings around every test."""
    get_store().reset()
    get_settings.cache_clear()
    get_redactor.cache_clear()
    structlog.contextvars.clear_contextvars()
    yield
    get_store().reset()
    get_settings.cache_clear()
    get_redactor.cache_clear()


@pytest.fixture
def span_exporter() -> Iterator[InMemorySpanExporter]:
    """In-memory span exporter, cleared before each test that uses it."""
    _SPAN_EXPORTER.clear()
    yield _SPAN_EXPORTER
    _SPAN_EXPORTER.clear()


@pytest.fixture
def log_events() -> Iterator[list[dict]]:
    """Capture structlog events emitted during a test."""
    with structlog.testing.capture_logs() as events:
        yield events
