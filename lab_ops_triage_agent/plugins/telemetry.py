"""Telemetry plugin: one span and one pair of log events per conversational turn."""

import time
from dataclasses import dataclass

import structlog
from google.adk.agents.invocation_context import InvocationContext
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types
from opentelemetry.trace import Span, Status, StatusCode

from lab_ops_triage_agent.observability.structured_logging import pseudonymize
from lab_ops_triage_agent.observability.tracing import span_ids, start_span

logger = structlog.get_logger(__name__)

_CONTEXT_KEYS = ("invocation_id", "session_id", "user_ref")


@dataclass
class _Turn:
    span: Span
    started: float


class TelemetryPlugin(BasePlugin):
    """Traces each turn and binds its identifiers to all log lines within it."""

    def __init__(self) -> None:
        super().__init__(name="lab_ops_telemetry")
        self._turns: dict[str, _Turn] = {}

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        """Open the turn span and bind turn identifiers to the logging context.

        Args:
            invocation_context: Context for the starting invocation.

        Returns:
            Always ``None``; the run proceeds normally.
        """
        session = invocation_context.session
        user_ref = pseudonymize(session.user_id)
        structlog.contextvars.bind_contextvars(
            invocation_id=invocation_context.invocation_id,
            session_id=session.id,
            user_ref=user_ref,
        )
        span = start_span(
            "lab_ops.turn",
            {
                "lab_ops.app_name": session.app_name,
                "lab_ops.invocation_id": invocation_context.invocation_id,
                "lab_ops.session_id": session.id,
                "lab_ops.user_ref": user_ref,
            },
        )
        self._turns[invocation_context.invocation_id] = _Turn(span, time.perf_counter())
        logger.info("turn_started", app=session.app_name, **span_ids(span))
        return None

    def _end_turn(self, invocation_id: str, error: Exception | None) -> None:
        turn = self._turns.pop(invocation_id, None)
        if turn is None:
            return
        duration_ms = round((time.perf_counter() - turn.started) * 1000, 2)
        if error is not None:
            turn.span.record_exception(error)
            turn.span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            logger.error(
                "turn_failed",
                error_type=type(error).__name__,
                duration_ms=duration_ms,
                **span_ids(turn.span),
            )
        else:
            logger.info("turn_completed", duration_ms=duration_ms, **span_ids(turn.span))
        turn.span.end()
        structlog.contextvars.unbind_contextvars(*_CONTEXT_KEYS)

    async def on_run_error_callback(
        self, *, invocation_context: InvocationContext, error: Exception
    ) -> None:
        """Close the turn span with an error status.

        Args:
            invocation_context: Context for the failed invocation.
            error: The exception that ended the run.
        """
        self._end_turn(invocation_context.invocation_id, error)

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        """Close the turn span and clear the logging context.

        Args:
            invocation_context: Context for the finished invocation.
        """
        self._end_turn(invocation_context.invocation_id, None)
