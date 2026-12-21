"""Guided error payloads and the decorator that enforces tool contracts.

A decorated tool never raises to the model. Bad arguments, business-rule
failures and unexpected exceptions all come back as a structured payload::

    {
        "status": "error",
        "error_code": "INCIDENT_NOT_FOUND",
        "message": "...",
        "recovery_hint": "...",
        "valid_examples": [{"incident_id": "INC-1001"}],
    }

so the model can correct itself instead of guessing.
"""

import functools
import inspect
from collections.abc import Callable, Sequence
from typing import Any

import structlog
from pydantic import BaseModel, ValidationError

from lab_ops_triage_agent.tools.schemas import ToolError

logger = structlog.get_logger(__name__)

CONTEXT_PARAM = "tool_context"
"""Name of the optional parameter ADK injects with the tool context."""

Examples = Sequence[dict[str, Any]]


def error_payload(
    *,
    error_code: str,
    message: str,
    recovery_hint: str,
    valid_examples: Examples = (),
) -> dict[str, Any]:
    """Build a guided error payload.

    Args:
        error_code: Stable upper-snake-case code, for example ``ORDER_NOT_FOUND``.
        message: What went wrong.
        recovery_hint: The concrete next step that would fix the call.
        valid_examples: Example argument sets known to be valid.

    Returns:
        A JSON-serialisable dict matching :class:`ToolError`.
    """
    return ToolError(
        error_code=error_code,
        message=message,
        recovery_hint=recovery_hint,
        valid_examples=[dict(example) for example in valid_examples],
    ).model_dump(mode="json")


class ToolFailure(Exception):
    """Raised inside a tool body to return a guided error for a business rule."""

    def __init__(
        self,
        error_code: str,
        message: str,
        recovery_hint: str,
        valid_examples: Examples | None = None,
    ) -> None:
        """Create a tool failure.

        Args:
            error_code: Stable upper-snake-case code.
            message: What went wrong.
            recovery_hint: The concrete next step that would fix the call.
            valid_examples: Example argument sets. When omitted, the tool's
                default examples are used.
        """
        # Passing every argument to Exception keeps the failure picklable and copyable.
        super().__init__(error_code, message, recovery_hint, valid_examples)
        self.error_code = error_code
        self.message = message
        self.recovery_hint = recovery_hint
        self.valid_examples = valid_examples

    def to_payload(self, default_examples: Examples = ()) -> dict[str, Any]:
        """Convert the failure into a guided error payload.

        Args:
            default_examples: Examples used when the failure carries none.

        Returns:
            A JSON-serialisable dict matching :class:`ToolError`.
        """
        examples = self.valid_examples if self.valid_examples is not None else default_examples
        return error_payload(
            error_code=self.error_code,
            message=self.message,
            recovery_hint=self.recovery_hint,
            valid_examples=examples,
        )


def _describe_validation_error(error: ValidationError) -> str:
    """Summarise field errors without echoing the rejected input values."""
    problems = []
    for item in error.errors(include_input=False, include_url=False):
        location = ".".join(str(part) for part in item["loc"]) or "arguments"
        problems.append(f"{location}: {item['msg']}")
    return "; ".join(problems)


def guided_tool(
    *,
    input_model: type[BaseModel],
    output_model: type[BaseModel],
    examples: Examples,
) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
    """Wrap a tool so its contract is enforced and it never raises.

    The wrapper validates arguments against ``input_model``, converts
    :class:`ToolFailure` and unexpected exceptions into guided error payloads,
    and validates successful results against ``output_model``.

    ``functools.wraps`` preserves the wrapped function's name, docstring,
    annotations and signature, so ADK's ``FunctionTool`` still derives the
    full JSON schema and description from the original definition.

    Args:
        input_model: Strict Pydantic model whose fields mirror the tool's
            parameters (excluding the injected ``tool_context``).
        output_model: Strict Pydantic model for a successful result.
        examples: Valid example argument sets returned with argument errors.

    Returns:
        A decorator for tool functions.

    Raises:
        TypeError: At decoration time, if the function's parameters do not
            match the fields of ``input_model``.
    """

    def decorator(func: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        signature = inspect.signature(func)
        tool_name = func.__name__
        accepts_context = CONTEXT_PARAM in signature.parameters
        parameter_names = {name for name in signature.parameters if name != CONTEXT_PARAM}
        field_names = set(input_model.model_fields)
        if parameter_names != field_names:
            raise TypeError(
                f"{tool_name}: parameters {sorted(parameter_names)} do not match "
                f"{input_model.__name__} fields {sorted(field_names)}"
            )

        def invalid_arguments(detail: str) -> dict[str, Any]:
            return error_payload(
                error_code="INVALID_ARGUMENTS",
                message=f"{tool_name} was called with invalid arguments. {detail}",
                recovery_hint=(
                    f"Correct the listed fields and call {tool_name} again. "
                    "See valid_examples for the expected shape."
                ),
                valid_examples=examples,
            )

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
            try:
                raw_arguments = dict(signature.bind_partial(*args, **kwargs).arguments)
            except TypeError as exc:
                return invalid_arguments(str(exc))
            context = raw_arguments.pop(CONTEXT_PARAM, None)

            try:
                validated = input_model.model_validate(raw_arguments)
            except ValidationError as exc:
                return invalid_arguments(_describe_validation_error(exc))

            call_arguments = {name: getattr(validated, name) for name in field_names}
            if accepts_context:
                call_arguments[CONTEXT_PARAM] = context

            try:
                result = func(**call_arguments)
            except ToolFailure as failure:
                return failure.to_payload(default_examples=examples)
            except Exception:  # Deliberately broad: a tool must never raise to the model.
                logger.exception("tool_internal_error", tool=tool_name)
                return error_payload(
                    error_code="INTERNAL_TOOL_ERROR",
                    message=f"{tool_name} failed unexpectedly. No change was made.",
                    recovery_hint=(
                        "Do not retry automatically. Tell the user the action could not be "
                        "completed and offer to hand off to a human operator."
                    ),
                    valid_examples=examples,
                )

            try:
                return output_model.model_validate(result).model_dump(mode="json")
            except ValidationError as exc:
                logger.error(
                    "tool_output_contract_violation",
                    tool=tool_name,
                    detail=_describe_validation_error(exc),
                )
                return error_payload(
                    error_code="INTERNAL_TOOL_ERROR",
                    message=f"{tool_name} produced a result that failed its output contract.",
                    recovery_hint=(
                        "Do not retry automatically. Tell the user the result could not be "
                        "verified and offer to hand off to a human operator."
                    ),
                    valid_examples=examples,
                )

        wrapper.input_model = input_model  # type: ignore[attr-defined]
        wrapper.output_model = output_model  # type: ignore[attr-defined]
        wrapper.examples = tuple(examples)  # type: ignore[attr-defined]
        return wrapper

    return decorator
