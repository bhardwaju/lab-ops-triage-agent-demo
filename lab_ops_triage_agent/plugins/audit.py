"""Audit plugin: logs what each tool call intended and what actually happened.

Three events are emitted per tool call, correlated by ``function_call_id``:

* ``tool_intent`` before the tool runs: who is calling what, with which
  (redacted) arguments.
* ``tool_outcome`` after it returns: success, error, pending approval or
  rejected, with the error code and duration.
* ``tool_error`` if it raises: the exception type, converted into a guided
  error payload so the model still receives a structured result.

Tool results are also redacted here before they reach the model.
"""

import time
from dataclasses import dataclass
from typing import Any

import structlog
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from opentelemetry.trace import Span, Status, StatusCode

from lab_ops_triage_agent.observability.redaction import PiiRedactor, get_redactor
from lab_ops_triage_agent.observability.structured_logging import pseudonymize
from lab_ops_triage_agent.observability.tracing import span_ids, start_span
from lab_ops_triage_agent.tools.errors import error_payload

logger = structlog.get_logger(__name__)

OUTCOME_SUCCESS = "success"
OUTCOME_ERROR = "error"
OUTCOME_PENDING = "pending_approval"
OUTCOME_REJECTED = "rejected"


@dataclass
class _InFlightCall:
    span: Span
    started: float


def classify_outcome(result: Any, *, approval_pending: bool) -> tuple[str, str | None]:
    """Classify a tool result into an audit outcome.

    Args:
        result: The value the tool returned.
        approval_pending: Whether the call paused for human approval.

    Returns:
        A pair of ``(outcome, error_code)``. ``outcome`` is one of
        ``success``, ``error``, ``pending_approval`` or ``rejected``.
        ``error_code`` is set only for errors that carry one.
    """
    if approval_pending:
        return OUTCOME_PENDING, None
    if not isinstance(result, dict):
        return OUTCOME_SUCCESS, None
    if result.get("status") == "error":
        return OUTCOME_ERROR, result.get("error_code")
    if "error" in result and "status" not in result:
        message = str(result["error"]).lower()
        if "rejected" in message:
            return OUTCOME_REJECTED, None
        return OUTCOME_ERROR, None
    return OUTCOME_SUCCESS, None


def _call_key(tool: BaseTool, tool_context: ToolContext) -> str:
    return tool_context.function_call_id or f"{tool_context.invocation_id}:{tool.name}"


def _approval_state(tool_context: ToolContext) -> str | None:
    confirmation = tool_context.tool_confirmation
    if confirmation is None:
        return None
    return "approved" if confirmation.confirmed else "rejected"


class AuditPlugin(BasePlugin):
    """Records intent versus outcome for every tool call and redacts results."""

    def __init__(self, *, redactor: PiiRedactor | None = None) -> None:
        """Create the plugin.

        Args:
            redactor: Redactor for arguments and results. Defaults to the shared one.
        """
        super().__init__(name="lab_ops_audit")
        self._redactor = redactor or get_redactor()
        self._in_flight: dict[str, _InFlightCall] = {}

    def _common_fields(self, tool: BaseTool, tool_context: ToolContext) -> dict[str, Any]:
        return {
            "tool": tool.name,
            "agent": tool_context.agent_name,
            "invocation_id": tool_context.invocation_id,
            "session_id": tool_context.session.id,
            "user_ref": pseudonymize(tool_context.user_id),
            "function_call_id": tool_context.function_call_id,
        }

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> dict | None:
        """Log the intent of a tool call and open its span.

        Args:
            tool: The tool about to run.
            tool_args: Arguments supplied by the model.
            tool_context: Context for the tool call.

        Returns:
            Always ``None``; the call proceeds unchanged.
        """
        fields = self._common_fields(tool, tool_context)
        span = start_span(
            f"lab_ops.tool.{tool.name}",
            {
                "lab_ops.tool.name": tool.name,
                "lab_ops.agent.name": fields["agent"],
                "lab_ops.invocation_id": fields["invocation_id"],
                "lab_ops.session_id": fields["session_id"],
            },
        )
        self._in_flight[_call_key(tool, tool_context)] = _InFlightCall(span, time.perf_counter())
        logger.info(
            "tool_intent",
            **fields,
            arguments=self._redactor.redact_value(tool_args),
            approval=_approval_state(tool_context),
            **span_ids(span),
        )
        return None

    def _finish(self, tool: BaseTool, tool_context: ToolContext) -> tuple[Span | None, float]:
        call = self._in_flight.pop(_call_key(tool, tool_context), None)
        if call is None:
            return None, 0.0
        return call.span, round((time.perf_counter() - call.started) * 1000, 2)

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict,
    ) -> dict | None:
        """Log the outcome of a tool call, close its span and redact the result.

        Args:
            tool: The tool that ran.
            tool_args: Arguments it ran with.
            tool_context: Context for the tool call.
            result: The tool's result.

        Returns:
            A redacted copy of the result when redaction changed it, otherwise
            ``None`` to keep the original.
        """
        pending = bool(tool_context.actions.requested_tool_confirmations)
        outcome, error_code = classify_outcome(result, approval_pending=pending)
        span, duration_ms = self._finish(tool, tool_context)
        if span is not None:
            span.set_attribute("lab_ops.tool.outcome", outcome)
            if error_code:
                span.set_attribute("lab_ops.tool.error_code", error_code)
            if outcome == OUTCOME_ERROR:
                span.set_status(Status(StatusCode.ERROR, error_code or "tool_error"))
            span.end()

        log = logger.warning if outcome in (OUTCOME_ERROR, OUTCOME_REJECTED) else logger.info
        log(
            "tool_outcome",
            **self._common_fields(tool, tool_context),
            outcome=outcome,
            intent_fulfilled=outcome == OUTCOME_SUCCESS,
            error_code=error_code,
            duration_ms=duration_ms,
            **span_ids(span),
        )

        if not isinstance(result, dict):
            return None
        redacted = self._redactor.redact_value(result)
        return redacted if redacted != result else None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict | None:
        """Log an exception raised by a tool and return a guided error instead.

        Args:
            tool: The tool that raised.
            tool_args: Arguments it ran with.
            tool_context: Context for the tool call.
            error: The exception that was raised.

        Returns:
            A guided error payload, so the model receives a structured result
            rather than the run failing.
        """
        span, duration_ms = self._finish(tool, tool_context)
        if span is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            span.set_attribute("lab_ops.tool.outcome", OUTCOME_ERROR)
            span.end()
        logger.error(
            "tool_error",
            **self._common_fields(tool, tool_context),
            outcome=OUTCOME_ERROR,
            intent_fulfilled=False,
            error_type=type(error).__name__,
            error_message=self._redactor.redact_text(str(error)),
            duration_ms=duration_ms,
            **span_ids(span),
        )
        return error_payload(
            error_code="INTERNAL_TOOL_ERROR",
            message=f"{tool.name} failed unexpectedly. No change was confirmed.",
            recovery_hint=(
                "Do not retry automatically. Tell the user the action could not be completed "
                "and offer to hand off to a human operator."
            ),
        )
