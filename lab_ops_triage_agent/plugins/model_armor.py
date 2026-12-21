"""Optional Google Cloud Model Armor screening of model responses.

Enabled only when ``LAB_OPS_MODEL_ARMOR_TEMPLATE`` is set. The client library
is imported lazily, so this module works without the optional ``gcp`` extra.
"""

import asyncio
import re
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_TEMPLATE_PATTERN = re.compile(r"^projects/[^/]+/locations/(?P<location>[^/]+)/templates/[^/]+$")


class ModelArmorHook:
    """Screens model output against a Model Armor template."""

    def __init__(self, template: str, *, client: Any | None = None) -> None:
        """Create a hook.

        Args:
            template: Full template resource name, in the form
                ``projects/<project>/locations/<location>/templates/<template>``.
            client: Pre-built ``ModelArmorClient``, mainly for tests.

        Raises:
            ValueError: If ``template`` is not a full template resource name.
        """
        match = _TEMPLATE_PATTERN.match(template)
        if match is None:
            raise ValueError(
                "Model Armor template must look like "
                "projects/<project>/locations/<location>/templates/<template>"
            )
        self._template = template
        self._location = match.group("location")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            from google.cloud import modelarmor_v1

            self._client = modelarmor_v1.ModelArmorClient(
                client_options={"api_endpoint": f"modelarmor.{self._location}.rep.googleapis.com"}
            )
        return self._client

    def is_flagged(self, text: str) -> bool:
        """Screen text with Model Armor (blocking network call).

        Args:
            text: Model response text to screen.

        Returns:
            ``True`` when any configured filter matched.

        Raises:
            ImportError: If ``google-cloud-modelarmor`` is not installed.
            google.api_core.exceptions.GoogleAPIError: If the request fails.
        """
        response = self._get_client().sanitize_model_response(
            request={"name": self._template, "model_response_data": {"text": text}}
        )
        state = response.sanitization_result.filter_match_state
        return getattr(state, "name", str(state)) == "MATCH_FOUND"

    async def check(self, text: str) -> bool | None:
        """Screen text without blocking the event loop.

        Args:
            text: Model response text to screen.

        Returns:
            ``True`` if flagged, ``False`` if clean, or ``None`` if Model Armor
            could not be reached. The caller decides whether ``None`` fails
            open or closed.
        """
        try:
            return await asyncio.to_thread(self.is_flagged, text)
        except Exception as exc:  # Deliberately broad: surfaced to the caller as None.
            logger.warning("model_armor_unavailable", error_type=type(exc).__name__)
            return None
