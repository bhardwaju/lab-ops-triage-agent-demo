"""Long-term memory: service factory and non-blocking consolidation.

After each turn the session is handed to the memory service in a background
``asyncio`` task, so the user never waits on memory writes. The coordinator
reads memory back through ADK's ``load_memory`` tool.
"""

import asyncio
from typing import Any

import structlog
from google.adk.agents.invocation_context import InvocationContext
from google.adk.memory import BaseMemoryService, InMemoryMemoryService, VertexAiMemoryBankService
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.sessions import Session

from lab_ops_triage_agent.config import Settings, get_settings
from lab_ops_triage_agent.observability.redaction import (
    SENSITIVE_VALUE_PLACEHOLDER,
    PiiRedactor,
    get_redactor,
)
from lab_ops_triage_agent.observability.tracing import traced_span

logger = structlog.get_logger(__name__)


class MemoryConfigurationError(ValueError):
    """Raised when the selected memory backend is missing required settings."""


def build_memory_service(settings: Settings | None = None) -> BaseMemoryService:
    """Build the memory service selected by ``LAB_OPS_MEMORY_BACKEND``.

    Args:
        settings: Settings to use. Defaults to the process-wide settings.

    Returns:
        ``InMemoryMemoryService`` for ``in_memory`` (the default, lost on
        restart) or ``VertexAiMemoryBankService`` for ``vertex``.

    Raises:
        MemoryConfigurationError: If the Vertex backend's settings are missing.
    """
    resolved = settings or get_settings()
    if resolved.memory_backend == "in_memory":
        logger.info("memory_service_selected", backend="in_memory", persistent=False)
        return InMemoryMemoryService()
    if not (resolved.google_cloud_project and resolved.agent_engine_id):
        raise MemoryConfigurationError(
            "GOOGLE_CLOUD_PROJECT and LAB_OPS_AGENT_ENGINE_ID must be set when "
            "LAB_OPS_MEMORY_BACKEND=vertex."
        )
    logger.info("memory_service_selected", backend="vertex", persistent=True)
    return VertexAiMemoryBankService(
        project=resolved.google_cloud_project,
        location=resolved.google_cloud_location,
        agent_engine_id=resolved.agent_engine_id,
    )


async def redact_session_for_memory(session: Session, redactor: PiiRedactor) -> Session:
    """Return a deep copy of a session with PII removed from its events and state.

    The live session is never modified. Event text and top-level text values
    in session state (such as the pipeline's ``triage_report``) get the full
    redaction pass (regex plus Cloud DLP when configured). Function call
    arguments, function responses and nested state values get the regex pass,
    and state values stored under credential-like keys are replaced entirely.

    Args:
        session: The session to copy.
        redactor: Redactor to apply.

    Returns:
        A redacted copy that is safe to hand to a memory service.
    """
    snapshot = session.model_copy(deep=True)
    for event in snapshot.events:
        if event.content is None or not event.content.parts:
            continue
        for part in event.content.parts:
            if part.text:
                part.text = await redactor.redact_text_deep(part.text)
            if part.function_call is not None and part.function_call.args:
                part.function_call.args = redactor.redact_value(part.function_call.args)
            if part.function_response is not None and part.function_response.response:
                part.function_response.response = redactor.redact_value(
                    part.function_response.response
                )

    if snapshot.state:
        state = redactor.redact_value(dict(snapshot.state))
        for key, value in state.items():
            if isinstance(value, str) and value != SENSITIVE_VALUE_PLACEHOLDER:
                state[key] = await redactor.redact_text_deep(value)
        snapshot.state = state
    return snapshot


async def consolidate_session_memory(
    memory_service: BaseMemoryService,
    session: Session,
    redactor: PiiRedactor,
) -> bool:
    """Redact a session and add it to long-term memory.

    Failures are logged and swallowed: a memory write must never break a
    conversation that has already been answered.

    Args:
        memory_service: Destination memory service.
        session: Snapshot of the session to consolidate.
        redactor: Redactor applied before anything is stored.

    Returns:
        ``True`` when the session was stored, ``False`` when it failed.
    """
    with traced_span(
        "lab_ops.memory.consolidate",
        {
            "lab_ops.session_id": session.id,
            "lab_ops.memory.event_count": len(session.events),
            "lab_ops.memory.service": type(memory_service).__name__,
        },
    ) as span:
        try:
            redacted = await redact_session_for_memory(session, redactor)
            await memory_service.add_session_to_memory(redacted)
        except Exception as exc:  # Deliberately broad: background work must not raise.
            span.record_exception(exc)
            span.set_attribute("lab_ops.memory.stored", False)
            logger.error(
                "memory_consolidation_failed",
                session_id=session.id,
                error_type=type(exc).__name__,
            )
            return False
        span.set_attribute("lab_ops.memory.stored", True)
        logger.info(
            "memory_consolidated",
            session_id=session.id,
            event_count=len(session.events),
            service=type(memory_service).__name__,
        )
        return True


class MemoryConsolidationPlugin(BasePlugin):
    """Schedules memory consolidation after every turn without blocking it."""

    def __init__(self, *, redactor: PiiRedactor | None = None) -> None:
        """Create the plugin.

        Args:
            redactor: Redactor applied before storing. Defaults to the shared one.
        """
        super().__init__(name="lab_ops_memory_consolidation")
        self._redactor = redactor or get_redactor()
        self._tasks: set[asyncio.Task[Any]] = set()

    @property
    def pending_tasks(self) -> int:
        """Number of consolidation tasks that have not finished yet."""
        return len(self._tasks)

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        """Schedule consolidation of the finished turn and return immediately.

        A snapshot of the session is taken synchronously, so later turns
        cannot race with the background task. The task reference is held
        until it completes, which stops it being garbage collected mid-run.

        Args:
            invocation_context: Context for the finished invocation.
        """
        memory_service = invocation_context.memory_service
        session = invocation_context.session
        if memory_service is None or not session.events:
            return
        snapshot = session.model_copy(deep=True)
        task = asyncio.create_task(
            consolidate_session_memory(memory_service, snapshot, self._redactor),
            name=f"lab-ops-memory-{session.id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        logger.debug("memory_consolidation_scheduled", session_id=session.id)

    async def drain(self) -> None:
        """Wait for all scheduled consolidation tasks to finish."""
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def close(self) -> None:
        """Flush outstanding memory writes when the runner shuts down."""
        await self.drain()
