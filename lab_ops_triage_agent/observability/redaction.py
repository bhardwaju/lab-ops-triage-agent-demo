"""Active PII and credential redaction.

Regex redaction always runs and needs no network access. An optional Google
Cloud DLP pass can be layered on top for the asynchronous surfaces (model
output and long-term memory), where its latency is acceptable.

Surfaces and what they use:

* Logs: regex (synchronous structlog processor).
* Tool results: regex (``AuditPlugin.after_tool_callback``).
* Model output: regex plus optional DLP (``GuardrailPlugin.after_model_callback``).
* Long-term memory: regex plus optional DLP (``consolidate_session_memory``).
"""

import asyncio
import re
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

import structlog

from lab_ops_triage_agent.config import Settings, get_settings

logger = structlog.get_logger(__name__)

SENSITIVE_VALUE_PLACEHOLDER = "[REDACTED_SENSITIVE_VALUE]"

_SENSITIVE_KEY = re.compile(
    r"(?i)(pass(word|wd)?|secret|token|api[_-]?key|authorization|credential|private[_-]?key)"
)

DEFAULT_DLP_INFO_TYPES: tuple[str, ...] = (
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD_NUMBER",
    "PERSON_NAME",
    "STREET_ADDRESS",
    "US_SOCIAL_SECURITY_NUMBER",
    "IP_ADDRESS",
)


def _luhn_valid(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _redact_card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if 13 <= len(digits) <= 19 and _luhn_valid(digits):
        return "[REDACTED_CREDIT_CARD]"
    return match.group(0)


_Replacement = str | Callable[[re.Match[str]], str]

# Order matters: credentials first, then the most specific numeric patterns.
_PATTERNS: tuple[tuple[str, re.Pattern[str], _Replacement], ...] = (
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "API_KEY",
        re.compile(r"\bAIza[0-9A-Za-z_\-]{35}(?![0-9A-Za-z_\-])"),
        "[REDACTED_API_KEY]",
    ),
    (
        "OAUTH_TOKEN",
        re.compile(r"\bya29\.[0-9A-Za-z_\-]{20,}"),
        "[REDACTED_OAUTH_TOKEN]",
    ),
    (
        "BEARER_TOKEN",
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{20,}=*"),
        "[REDACTED_BEARER_TOKEN]",
    ),
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "SSN",
        re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])"),
        "[REDACTED_SSN]",
    ),
    (
        "CREDIT_CARD",
        re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])"),
        _redact_card,
    ),
    (
        "PHONE",
        re.compile(
            r"(?<![\w.])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w-])"
        ),
        "[REDACTED_PHONE]",
    ),
    (
        "IP_ADDRESS",
        re.compile(
            r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\w.])"
        ),
        "[REDACTED_IP_ADDRESS]",
    ),
)


def redact_text(text: str) -> str:
    """Replace PII and credential patterns in a string with typed placeholders.

    Args:
        text: Text that may contain emails, phone numbers, card numbers, US
            social security numbers, IP addresses, API keys or tokens.

    Returns:
        The text with each finding replaced by a ``[REDACTED_<TYPE>]`` marker.
    """
    if not text:
        return text
    for _label, pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def find_pii(text: str) -> list[str]:
    """List the PII and credential types detected in a string.

    Args:
        text: Text to inspect.

    Returns:
        Sorted, de-duplicated finding labels, for example ``["EMAIL", "PHONE"]``.
        The matched values themselves are never returned.
    """
    findings: set[str] = set()
    for label, pattern, replacement in _PATTERNS:
        for match in pattern.finditer(text or ""):
            if callable(replacement) and replacement(match) == match.group(0):
                continue
            findings.add(label)
            break
    return sorted(findings)


def redact_value(value: Any) -> Any:
    """Recursively redact strings inside nested containers.

    Mapping keys are preserved. A value whose key looks like a credential
    (``password``, ``token``, ``api_key`` and similar) is replaced entirely.

    Args:
        value: A string, mapping, sequence, or any other JSON-like value.

    Returns:
        A redacted copy. Non-string scalars are returned unchanged.
    """
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Mapping):
        redacted: dict[Any, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and _SENSITIVE_KEY.search(key) and item is not None:
                redacted[key] = SENSITIVE_VALUE_PLACEHOLDER
            else:
                redacted[key] = redact_value(item)
        return redacted
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        return [redact_value(item) for item in value]
    return value


class DlpRedactor:
    """Google Cloud DLP de-identification, used as an optional second pass.

    The client library is imported lazily on first use, so constructing this
    class does not require the optional ``gcp`` extra.
    """

    def __init__(
        self,
        project_id: str,
        *,
        location: str = "global",
        client: Any | None = None,
        info_types: Sequence[str] = DEFAULT_DLP_INFO_TYPES,
    ) -> None:
        """Create a DLP redactor.

        Args:
            project_id: Google Cloud project billed for DLP requests.
            location: DLP processing location.
            client: Pre-built ``DlpServiceClient``, mainly for tests.
            info_types: DLP infoType names to de-identify.
        """
        self._parent = f"projects/{project_id}/locations/{location}"
        self._client = client
        self._info_types = [{"name": name} for name in info_types]

    def _get_client(self) -> Any:
        if self._client is None:
            from google.cloud import dlp_v2

            self._client = dlp_v2.DlpServiceClient()
        return self._client

    def redact(self, text: str) -> str:
        """De-identify a string with Cloud DLP (blocking network call).

        Args:
            text: Text to de-identify.

        Returns:
            The text with each finding replaced by its infoType name.

        Raises:
            ImportError: If ``google-cloud-dlp`` is not installed.
            google.api_core.exceptions.GoogleAPIError: If the request fails.
        """
        if not text.strip():
            return text
        response = self._get_client().deidentify_content(
            request={
                "parent": self._parent,
                "inspect_config": {"info_types": self._info_types},
                "deidentify_config": {
                    "info_type_transformations": {
                        "transformations": [
                            {"primitive_transformation": {"replace_with_info_type_config": {}}}
                        ]
                    }
                },
                "item": {"value": text},
            }
        )
        return response.item.value


class PiiRedactor:
    """Regex redaction with an optional Cloud DLP second pass."""

    def __init__(self, dlp: DlpRedactor | None = None) -> None:
        """Create a redactor.

        Args:
            dlp: Optional DLP redactor used by :meth:`redact_text_deep`.
        """
        self._dlp = dlp

    @property
    def dlp_enabled(self) -> bool:
        """Whether a Cloud DLP pass is configured."""
        return self._dlp is not None

    def redact_text(self, text: str) -> str:
        """Redact a string with the regex patterns only.

        Args:
            text: Text to redact.

        Returns:
            The redacted text.
        """
        return redact_text(text)

    def redact_value(self, value: Any) -> Any:
        """Recursively redact a nested value with the regex patterns only.

        Args:
            value: A JSON-like value.

        Returns:
            A redacted copy.
        """
        return redact_value(value)

    async def redact_text_deep(self, text: str) -> str:
        """Redact with regex, then with Cloud DLP when it is configured.

        Regex runs first so known patterns are already masked before any text
        leaves the process. A DLP failure is logged and the regex-redacted
        text is returned, so redaction never fails open to raw text.

        Args:
            text: Text to redact.

        Returns:
            The redacted text.
        """
        redacted = redact_text(text)
        if self._dlp is None or not redacted.strip():
            return redacted
        try:
            return await asyncio.to_thread(self._dlp.redact, redacted)
        except Exception as exc:  # Deliberately broad: keep the regex result.
            logger.warning("dlp_redaction_failed", error_type=type(exc).__name__)
            return redacted


def build_redactor(settings: Settings | None = None) -> PiiRedactor:
    """Build a redactor from settings.

    Args:
        settings: Settings to use. Defaults to the process-wide settings.

    Returns:
        A redactor with DLP enabled only when ``dlp_enabled`` is true and a
        Google Cloud project is configured.
    """
    resolved = settings or get_settings()
    if resolved.dlp_enabled and resolved.google_cloud_project:
        return PiiRedactor(DlpRedactor(resolved.google_cloud_project))
    return PiiRedactor()


@lru_cache(maxsize=1)
def get_redactor() -> PiiRedactor:
    """Return the process-wide redactor built from the cached settings.

    Returns:
        The shared redactor instance.
    """
    return build_redactor()
