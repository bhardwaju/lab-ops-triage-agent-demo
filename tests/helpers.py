"""Test helpers: a scripted offline model and lightweight fake contexts."""

from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import Field


class ScriptedLlm(BaseLlm):
    """A model that replays a fixed list of responses and records its requests.

    It makes no network calls, so full agent runs can be tested offline. If
    the agent asks for more responses than were scripted, the test fails
    loudly instead of hanging or inventing output.
    """

    responses: list[LlmResponse] = Field(default_factory=list)
    requests: list[LlmRequest] = Field(default_factory=list)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.requests.append(llm_request)
        if not self.responses:
            raise AssertionError(
                f"ScriptedLlm({self.model}) was called more times than it has responses"
            )
        yield self.responses.pop(0)


def call(name: str, **args: Any) -> LlmResponse:
    """A scripted model response that calls one tool."""
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))],
        )
    )


def say(text: str) -> LlmResponse:
    """A scripted model response that is plain text."""
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def user_message(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])


def system_instruction_text(request: LlmRequest) -> str:
    """Return the system instruction of a recorded request as plain text."""
    instruction = request.config.system_instruction if request.config else None
    if instruction is None:
        return ""
    if isinstance(instruction, str):
        return instruction
    parts = getattr(instruction, "parts", None) or []
    return "\n".join(part.text for part in parts if getattr(part, "text", None))


def fake_tool(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def fake_tool_context(
    *,
    agent_name: str = "refund_specialist",
    invocation_id: str = "inv-1",
    function_call_id: str | None = "call-1",
    session_id: str = "session-1",
    user_id: str = "user-1",
    confirmed: bool | None = None,
    approval_pending: bool = False,
) -> SimpleNamespace:
    """A stand-in for ADK's tool context with only the attributes plugins read."""
    confirmation = None if confirmed is None else SimpleNamespace(confirmed=confirmed)
    return SimpleNamespace(
        agent_name=agent_name,
        invocation_id=invocation_id,
        function_call_id=function_call_id,
        session=SimpleNamespace(id=session_id),
        user_id=user_id,
        tool_confirmation=confirmation,
        actions=SimpleNamespace(
            requested_tool_confirmations={function_call_id: object()} if approval_pending else {}
        ),
    )


def fake_callback_context(
    *,
    agent_name: str = "lab_ops_coordinator",
    invocation_id: str = "inv-1",
    user_text: str | None = None,
) -> SimpleNamespace:
    """A stand-in for ADK's callback context."""
    return SimpleNamespace(
        agent_name=agent_name,
        invocation_id=invocation_id,
        user_content=user_message(user_text) if user_text is not None else None,
    )
