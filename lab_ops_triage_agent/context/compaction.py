"""Token-window compaction helper and the ADK compaction and cache configs.

Three layers keep the context small:

1. ``EventsCompactionConfig`` (ADK): summarises older session events, either
   every few invocations or once the prompt passes a token threshold.
2. ``ContextCacheConfig`` (ADK): caches the stable request prefix (system
   instruction and tools) so repeated turns are cheaper.
3. :func:`compact_contents_to_token_window` (this module): a last-resort
   safety net applied just before each model call. It drops the oldest whole
   turns if the request is still over budget. It rarely fires, because the
   first layer normally keeps the history well under the budget.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

import structlog
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from lab_ops_triage_agent.config import Settings

logger = structlog.get_logger(__name__)

CHARS_PER_TOKEN = 4
NON_TEXT_PART_TOKENS = 258
TRIM_NOTICE = "[Earlier turns of this conversation were trimmed to fit the context window.]"


def estimate_tokens(text: str) -> int:
    """Estimate the token count of a string.

    This is a deliberate approximation (about four characters per token) so
    that it needs no network call. It is used for budgeting, not billing.

    Args:
        text: The text to measure.

    Returns:
        The estimated number of tokens. Empty text counts as zero.
    """
    return math.ceil(len(text) / CHARS_PER_TOKEN) if text else 0


def estimate_content_tokens(content: types.Content) -> int:
    """Estimate the token count of one content item.

    Args:
        content: A user or model content item.

    Returns:
        The estimated tokens across its text, function call and function
        response parts. Other part types are counted at a flat rate.
    """
    total = 0
    for part in content.parts or []:
        if part.text:
            total += estimate_tokens(part.text)
        elif part.function_call is not None:
            payload = json.dumps(part.function_call.args or {}, default=str)
            total += estimate_tokens((part.function_call.name or "") + payload)
        elif part.function_response is not None:
            payload = json.dumps(part.function_response.response or {}, default=str)
            total += estimate_tokens((part.function_response.name or "") + payload)
        else:
            total += NON_TEXT_PART_TOKENS
    return total


def _starts_turn(content: types.Content) -> bool:
    """Whether a content item is a user message that begins a new turn."""
    if content.role != "user" or not content.parts:
        return False
    has_text = any(part.text for part in content.parts)
    has_function_response = any(part.function_response is not None for part in content.parts)
    return has_text and not has_function_response


def _group_turns(contents: Sequence[types.Content]) -> list[list[types.Content]]:
    groups: list[list[types.Content]] = []
    for content in contents:
        if not groups or _starts_turn(content):
            groups.append([content])
        else:
            groups[-1].append(content)
    return groups


@dataclass(frozen=True)
class CompactionResult:
    """Result of fitting contents into a token window.

    Attributes:
        contents: The contents to send, possibly trimmed.
        dropped_turns: Number of whole turns removed from the start.
        tokens_before: Estimated tokens before trimming.
        tokens_after: Estimated tokens after trimming.
    """

    contents: list[types.Content]
    dropped_turns: int
    tokens_before: int
    tokens_after: int

    @property
    def trimmed(self) -> bool:
        """Whether any turn was dropped."""
        return self.dropped_turns > 0


def compact_contents_to_token_window(
    contents: Sequence[types.Content], *, max_tokens: int
) -> CompactionResult:
    """Drop the oldest whole turns until the contents fit a token budget.

    A turn is a user message plus everything up to the next user message, so
    a function call is never separated from its function response. The most
    recent turn is always kept, even if it alone exceeds the budget. When
    turns are dropped, a short notice is added so the model knows history is
    missing.

    Args:
        contents: Conversation contents in chronological order.
        max_tokens: Estimated token budget for the contents.

    Returns:
        The compaction result. ``contents`` is a new list; the input items
        themselves are not mutated.
    """
    original = list(contents)
    tokens_before = sum(estimate_content_tokens(item) for item in original)
    if tokens_before <= max_tokens:
        return CompactionResult(original, 0, tokens_before, tokens_before)

    groups = _group_turns(original)
    kept: list[list[types.Content]] = []
    running = 0
    for group in reversed(groups):
        cost = sum(estimate_content_tokens(item) for item in group)
        if kept and running + cost > max_tokens:
            break
        kept.append(group)
        running += cost
    kept.reverse()

    dropped = len(groups) - len(kept)
    if dropped == 0:
        return CompactionResult(original, 0, tokens_before, tokens_before)

    result = [item for group in kept for item in group]
    first = result[0]
    notice = types.Part(text=TRIM_NOTICE)
    if _starts_turn(first):
        result[0] = types.Content(role="user", parts=[notice, *(first.parts or [])])
    else:
        result.insert(0, types.Content(role="user", parts=[notice]))
    tokens_after = sum(estimate_content_tokens(item) for item in result)
    return CompactionResult(result, dropped, tokens_before, tokens_after)


class ContextWindowPlugin(BasePlugin):
    """Applies the token-window helper to every model request."""

    def __init__(self, *, max_tokens: int) -> None:
        """Create the plugin.

        Args:
            max_tokens: Estimated token budget for request contents.
        """
        super().__init__(name="lab_ops_context_window")
        self._max_tokens = max_tokens

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        """Trim the request contents in place when they exceed the budget.

        Args:
            callback_context: Context for the current agent call.
            llm_request: The request about to be sent to the model.

        Returns:
            Always ``None``; the (possibly trimmed) request proceeds.
        """
        result = compact_contents_to_token_window(
            llm_request.contents or [], max_tokens=self._max_tokens
        )
        if result.trimmed:
            llm_request.contents = result.contents
            logger.info(
                "context_window_trimmed",
                agent=callback_context.agent_name,
                invocation_id=callback_context.invocation_id,
                dropped_turns=result.dropped_turns,
                tokens_before=result.tokens_before,
                tokens_after=result.tokens_after,
                max_tokens=self._max_tokens,
            )
        return None


def build_events_compaction_config(
    settings: Settings, summarizer_llm: BaseLlm
) -> EventsCompactionConfig:
    """Build ADK's session event compaction config.

    Args:
        settings: Settings holding the compaction thresholds.
        summarizer_llm: Model used to summarise compacted events.

    Returns:
        A config with both the sliding-window and token-threshold triggers.
    """
    return EventsCompactionConfig(
        summarizer=LlmEventSummarizer(llm=summarizer_llm),
        compaction_interval=settings.compaction_interval,
        overlap_size=settings.compaction_overlap,
        token_threshold=settings.compaction_token_threshold,
        event_retention_size=settings.compaction_event_retention,
    )


def build_context_cache_config(settings: Settings) -> ContextCacheConfig:
    """Build ADK's context cache config.

    Args:
        settings: Settings holding the cache thresholds.

    Returns:
        A config that caches request prefixes above the minimum token size.
    """
    return ContextCacheConfig(
        min_tokens=settings.cache_min_tokens,
        ttl_seconds=settings.cache_ttl_seconds,
        cache_intervals=settings.cache_intervals,
    )
