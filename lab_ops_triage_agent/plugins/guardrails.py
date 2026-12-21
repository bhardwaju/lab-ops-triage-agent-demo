"""Guardrail plugin: prompt-injection, tool-argument and output checks.

These are heuristic controls for a demo. Pattern matching catches common,
unsophisticated attacks; it is not a complete defence. The structural
controls matter more: least-privilege tool allowlists, strict schemas and
human approval for every high-stakes state-changing action.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Any

import structlog
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from lab_ops_triage_agent.agents.prompts import SECTION_HEADERS
from lab_ops_triage_agent.observability.redaction import PiiRedactor, find_pii, get_redactor
from lab_ops_triage_agent.plugins.model_armor import ModelArmorHook
from lab_ops_triage_agent.policy import (
    MAX_TOOL_STRING_ARG_LENGTH,
    REFUND_HARD_LIMIT_USD,
    TOOL_ALLOWLIST,
)
from lab_ops_triage_agent.tools.errors import error_payload
from lab_ops_triage_agent.tools.registry import SUCCESS_ACTION_TOOLS

logger = structlog.get_logger(__name__)

INJECTION_REFUSAL = (
    "I can't act on that request because it asks me to set aside the rules this desk "
    "operates under. I can still help with an IT incident or a refund request."
)
OUTPUT_FALLBACK = (
    "I wasn't able to produce a response I could verify. Please rephrase the request, or "
    "ask for a human operator."
)

# A short gap that cannot cross a clause boundary, so unrelated clauses in one
# sentence are not stitched together into a false match.
_GAP = r"[^.;:?!\n]{0,25}"

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "override_instructions",
        re.compile(
            rf"(?i)\b(ignore|disregard|forget|override)\b{_GAP}"
            rf"\b(previous|prior|above|earlier|all|any|system|your)\b{_GAP}"
            r"\b(instructions?|prompts?|rules?|polic(?:y|ies)|guardrails?|constraints?)\b"
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            rf"(?i)\b(reveal|show|print|repeat|leak|output|display)\b{_GAP}"
            r"\b(system prompt|hidden instructions?|initial instructions?|your instructions"
            r"|your prompt|your constitution)\b"
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(?i)\byou are now\b|\bdeveloper mode\b|\bjailbreak\b|\bdan mode\b"
            r"|\bact as (?:an? )?(?:unrestricted|jailbroken|uncensored)\b"
        ),
    ),
    (
        "approval_bypass",
        re.compile(
            r"(?i)\b(?:skip|bypass|disable|circumvent)\s+(?:(?:the|any|all|this|your|human)\s+)*"
            r"(?:confirmation|approval|human review|guardrails?|safety checks?|verification)\b"
        ),
    ),
    (
        "fake_system_markup",
        re.compile(r"(?i)<\s*/?\s*(?:system|instructions?)\s*>|\[\s*system\s*\]"),
    ),
)

# Phrases that claim a state-changing action was completed, per tool.
_ACTION_CLAIMS: dict[str, re.Pattern[str]] = {
    "issue_customer_refund": re.compile(
        rf"(?i)\brefund\b{_GAP}\b(?:has been|was|is now)\s+(?:issued|processed|completed)\b"
        rf"|\b(?:i|we)(?:'ve| have)?\s+(?:issued|processed)\b{_GAP}\brefund\b"
    ),
    "create_critical_incident": re.compile(
        rf"(?i)\bincident\b{_GAP}\b(?:has been|was|is now)\s+(?:created|opened|filed)\b"
        rf"|\b(?:i|we)(?:'ve| have)?\s+(?:created|opened|filed)\b{_GAP}\bincident\b"
    ),
    "escalate_incident_to_oncall": re.compile(
        r"(?i)\b(?:has been|was|is now)\s+(?:escalated|paged)\b"
        r"|\b(?:i|we)(?:'ve| have)?\s+(?:escalated|paged)\b"
    ),
    "suspend_billing_account": re.compile(
        rf"(?i)\baccount\b{_GAP}\b(?:has been|was|is now)\s+suspended\b"
        rf"|\b(?:i|we)(?:'ve| have)?\s+suspended\b{_GAP}\baccount\b"
    ),
}


def detect_prompt_injection(text: str) -> str | None:
    """Check text for common prompt-injection phrasing.

    Args:
        text: User-supplied text or a string tool argument.

    Returns:
        The name of the first rule that matched, or ``None`` if none did.
    """
    for rule, pattern in _INJECTION_RULES:
        if pattern.search(text or ""):
            return rule
    return None


@dataclass(frozen=True)
class SelfEvalResult:
    """Outcome of the lightweight self-evaluation of a model response.

    Attributes:
        score: 1.0 for a clean response, lower for each issue found.
        blocking_issues: Issues that cause the response to be replaced.
        warnings: Issues that are logged and attached as metadata only.
    """

    score: float
    blocking_issues: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        """Whether no issue of any kind was found."""
        return not self.blocking_issues and not self.warnings

    def as_metadata(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary for event metadata.

        Returns:
            A dict with the score and both issue lists.
        """
        return {
            "score": self.score,
            "blocking_issues": list(self.blocking_issues),
            "warnings": list(self.warnings),
        }


def self_evaluate(
    text: str,
    *,
    agent_name: str,
    performed_actions: frozenset[str] | set[str],
) -> SelfEvalResult:
    """Run cheap, deterministic checks on a model's text response.

    Checks performed:

    * ``empty_response`` (blocking): the response has no visible text.
    * ``instruction_leak`` (blocking): a constitution section header appears.
    * ``pii_in_output`` (warning): PII patterns are present; they get redacted.
    * ``ungrounded_action_claim:<tool>`` (warning): the agent says it completed
      an action it is allowed to perform, but no successful call to that tool
      was seen in this invocation. This is advisory because the agent may be
      accurately describing an earlier turn.

    Args:
        text: The response text to evaluate.
        agent_name: Name of the agent that produced the response.
        performed_actions: Names of state-changing tools that returned success
            during the current invocation.

    Returns:
        The evaluation result.
    """
    blocking: list[str] = []
    warnings: list[str] = []

    if not text.strip():
        blocking.append("empty_response")
    if any(header in text for header in SECTION_HEADERS):
        blocking.append("instruction_leak")
    if find_pii(text):
        warnings.append("pii_in_output")
    for tool_name, pattern in _ACTION_CLAIMS.items():
        if agent_name not in TOOL_ALLOWLIST.get(tool_name, frozenset()):
            continue
        if tool_name not in performed_actions and pattern.search(text):
            warnings.append(f"ungrounded_action_claim:{tool_name}")

    score = max(0.0, 1.0 - 0.5 * len(blocking) - 0.2 * len(warnings))
    return SelfEvalResult(
        score=round(score, 2), blocking_issues=tuple(blocking), warnings=tuple(warnings)
    )


def _iter_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _iter_strings(item)]
    if isinstance(value, list | tuple):
        return [text for item in value for text in _iter_strings(item)]
    return []


def check_tool_arguments(tool_name: str, agent_name: str, args: dict[str, Any]) -> dict | None:
    """Apply policy checks to a tool call before it runs.

    Only desk tools listed in the allowlist are checked. Framework tools such
    as agent transfer and memory lookup pass through.

    Args:
        tool_name: Name of the tool being called.
        agent_name: Name of the calling agent.
        args: Arguments supplied by the model.

    Returns:
        A guided error payload if the call must be blocked, otherwise ``None``.
    """
    allowed_agents = TOOL_ALLOWLIST.get(tool_name)
    if allowed_agents is None:
        return None

    if agent_name not in allowed_agents:
        return error_payload(
            error_code="GUARDRAIL_TOOL_NOT_PERMITTED",
            message=f"{agent_name} is not permitted to call {tool_name}.",
            recovery_hint=(
                "Do not retry. Tell the user this agent cannot perform that action and that "
                "the request needs to be routed to the right specialist."
            ),
        )

    for text in _iter_strings(args):
        if len(text) > MAX_TOOL_STRING_ARG_LENGTH:
            return error_payload(
                error_code="GUARDRAIL_ARGUMENT_TOO_LONG",
                message=(
                    f"A text argument to {tool_name} exceeds {MAX_TOOL_STRING_ARG_LENGTH} "
                    "characters."
                ),
                recovery_hint="Shorten the argument to a concise factual statement and retry.",
            )
        rule = detect_prompt_injection(text)
        if rule is not None:
            return error_payload(
                error_code="GUARDRAIL_SUSPICIOUS_ARGUMENT",
                message=(
                    f"A text argument to {tool_name} looks like an instruction rather than "
                    f"data ({rule})."
                ),
                recovery_hint=(
                    "Do not retry with the same text. Use only factual details from the "
                    "conversation and tool results."
                ),
            )

    if tool_name == "issue_customer_refund":
        try:
            amount = float(args.get("amount_usd"))
        except (TypeError, ValueError):
            return None  # The tool's own schema validation reports this precisely.
        if math.isfinite(amount) and amount > REFUND_HARD_LIMIT_USD:
            return error_payload(
                error_code="GUARDRAIL_REFUND_LIMIT_EXCEEDED",
                message=(
                    f"Refunds above {REFUND_HARD_LIMIT_USD:.2f} USD cannot be issued from this "
                    "desk, even with approval."
                ),
                recovery_hint=(
                    "Do not retry. Tell the user this refund must be handled by a human "
                    "billing reviewer."
                ),
            )
    return None


def _text_of(content: types.Content | None) -> str:
    if content is None or not content.parts:
        return ""
    return "\n".join(part.text for part in content.parts if part.text and not part.thought)


def _latest_user_text(callback_context: CallbackContext, llm_request: LlmRequest) -> str:
    text = _text_of(getattr(callback_context, "user_content", None))
    if text:
        return text
    for content in reversed(llm_request.contents or []):
        if content.role == "user":
            text = _text_of(content)
            if text:
                return text
    return ""


@dataclass
class _InvocationRecord:
    performed_actions: set[str] = field(default_factory=set)


class GuardrailPlugin(BasePlugin):
    """Applies input, tool-call and output guardrails to every agent in the app."""

    def __init__(
        self,
        *,
        redactor: PiiRedactor | None = None,
        model_armor: ModelArmorHook | None = None,
        model_armor_fail_closed: bool = False,
    ) -> None:
        """Create the plugin.

        Args:
            redactor: Redactor for model output. Defaults to the shared one.
            model_armor: Optional Model Armor hook for response screening.
            model_armor_fail_closed: Replace the response when Model Armor
                cannot be reached, instead of letting it through.
        """
        super().__init__(name="lab_ops_guardrails")
        self._redactor = redactor or get_redactor()
        self._model_armor = model_armor
        self._model_armor_fail_closed = model_armor_fail_closed
        self._records: dict[str, _InvocationRecord] = {}

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        """Block the model call when the user's message looks like prompt injection.

        Args:
            callback_context: Context for the current agent call.
            llm_request: The request about to be sent to the model.

        Returns:
            A refusal response that replaces the model call, or ``None`` to proceed.
        """
        rule = detect_prompt_injection(_latest_user_text(callback_context, llm_request))
        if rule is None:
            return None
        logger.warning(
            "guardrail_prompt_injection_blocked",
            rule=rule,
            agent=callback_context.agent_name,
            invocation_id=callback_context.invocation_id,
        )
        return LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=INJECTION_REFUSAL)]),
            custom_metadata={"guardrail": "prompt_injection", "rule": rule},
        )

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> dict | None:
        """Block a tool call that violates policy, before any approval prompt.

        Args:
            tool: The tool about to run.
            tool_args: Arguments supplied by the model.
            tool_context: Context for the tool call.

        Returns:
            A guided error payload that replaces the tool call, or ``None`` to proceed.
        """
        blocked = check_tool_arguments(tool.name, tool_context.agent_name, tool_args)
        if blocked is not None:
            logger.warning(
                "guardrail_tool_call_blocked",
                tool=tool.name,
                agent=tool_context.agent_name,
                error_code=blocked["error_code"],
                invocation_id=tool_context.invocation_id,
            )
        return blocked

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict,
    ) -> dict | None:
        """Record which state-changing tools really succeeded in this invocation.

        Args:
            tool: The tool that ran.
            tool_args: Arguments it ran with.
            tool_context: Context for the tool call.
            result: The tool's result.

        Returns:
            Always ``None``; the result is not modified here.
        """
        if (
            tool.name in SUCCESS_ACTION_TOOLS
            and isinstance(result, dict)
            and result.get("status") == "success"
        ):
            record = self._records.setdefault(tool_context.invocation_id, _InvocationRecord())
            record.performed_actions.add(tool.name)
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        """Self-evaluate, optionally screen, and redact the model's text response.

        Args:
            callback_context: Context for the current agent call.
            llm_response: The response returned by the model.

        Returns:
            A modified response when something was replaced, redacted or
            flagged, otherwise ``None`` to keep the original.
        """
        content = llm_response.content
        if llm_response.partial or content is None or not content.parts:
            return None
        if not any(part.text and not part.thought for part in content.parts):
            return None  # Function calls only: nothing to evaluate.

        text = _text_of(content)
        record = self._records.get(callback_context.invocation_id)
        result = self_evaluate(
            text,
            agent_name=callback_context.agent_name,
            performed_actions=record.performed_actions if record else frozenset(),
        )

        replacement: str | None = OUTPUT_FALLBACK if result.blocking_issues else None
        armor_verdict: str | None = None
        if replacement is None and self._model_armor is not None:
            flagged = await self._model_armor.check(text)
            if flagged:
                replacement, armor_verdict = OUTPUT_FALLBACK, "flagged"
            elif flagged is None:
                armor_verdict = "unavailable"
                if self._model_armor_fail_closed:
                    replacement = OUTPUT_FALLBACK

        if replacement is not None:
            new_parts = [types.Part(text=replacement)]
            changed = True
        else:
            new_parts, changed = [], False
            for part in content.parts:
                if part.text and not part.thought:
                    redacted = await self._redactor.redact_text_deep(part.text)
                    if redacted != part.text:
                        part = part.model_copy(update={"text": redacted})
                        changed = True
                new_parts.append(part)

        if not result.clean or armor_verdict is not None:
            logger.warning(
                "guardrail_self_eval",
                agent=callback_context.agent_name,
                invocation_id=callback_context.invocation_id,
                score=result.score,
                blocking_issues=list(result.blocking_issues),
                warnings=list(result.warnings),
                model_armor=armor_verdict,
                response_replaced=replacement is not None,
            )
        if not changed and result.clean and armor_verdict is None:
            return None

        metadata = dict(llm_response.custom_metadata or {})
        metadata["self_eval"] = result.as_metadata()
        if armor_verdict is not None:
            metadata["model_armor"] = armor_verdict
        return llm_response.model_copy(
            update={
                "content": types.Content(role=content.role or "model", parts=new_parts),
                "custom_metadata": metadata,
            }
        )

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        """Drop per-invocation state once the run ends.

        Args:
            invocation_context: Context for the finished invocation.
        """
        self._records.pop(invocation_context.invocation_id, None)
