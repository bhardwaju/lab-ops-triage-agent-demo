"""Secret resolution: Google Cloud Secret Manager first, local environment as fallback.

Secret values are never logged. Only the secret's name and the source it was
resolved from are recorded.
"""

import os
from collections.abc import Callable, Iterable, Mapping, MutableMapping

import structlog

from lab_ops_triage_agent.config import Settings, get_settings

logger = structlog.get_logger(__name__)

SecretFetcher = Callable[[str, str], str]
"""Callable taking ``(project_id, secret_id)`` and returning the secret value."""

SECRET_ID_PREFIX = "lab-ops-"  # noqa: S105 - a resource name prefix, not a credential


def secret_id_for(env_name: str) -> str:
    """Map an environment variable name to its Secret Manager secret ID.

    Args:
        env_name: Environment variable name, for example ``GOOGLE_API_KEY``.

    Returns:
        The secret ID, for example ``lab-ops-google-api-key``. This matches the
        naming used by the Terraform configuration in ``terraform/``.
    """
    return SECRET_ID_PREFIX + env_name.strip().lower().replace("_", "-")


def fetch_from_secret_manager(project_id: str, secret_id: str) -> str:
    """Read the latest version of a secret from Google Cloud Secret Manager.

    The client library is imported lazily so the package works without the
    optional ``gcp`` extra installed.

    Args:
        project_id: Google Cloud project that owns the secret.
        secret_id: Secret ID within the project.

    Returns:
        The decoded secret payload.

    Raises:
        ImportError: If ``google-cloud-secret-manager`` is not installed.
        google.api_core.exceptions.GoogleAPIError: If the secret cannot be read.
    """
    from google.cloud import secretmanager

    client = secretmanager.SecretManagerServiceClient()
    name = f"projects/{project_id}/secrets/{secret_id}/versions/latest"
    response = client.access_secret_version(request={"name": name})
    return response.payload.data.decode("utf-8")


def get_secret(
    env_name: str,
    *,
    secret_id: str | None = None,
    settings: Settings | None = None,
    fetcher: SecretFetcher | None = None,
    environ: Mapping[str, str] | None = None,
    default: str | None = None,
) -> str | None:
    """Resolve a secret, preferring Secret Manager and falling back to the environment.

    Resolution order:

    1. Secret Manager, when ``settings.use_secret_manager`` is true and a
       project is configured.
    2. The environment variable ``env_name``.
    3. ``default``.

    A Secret Manager failure is logged (without the value) and resolution
    continues with the environment, so local development never needs cloud
    access.

    Args:
        env_name: Environment variable name that also identifies the secret.
        secret_id: Secret Manager secret ID. Defaults to :func:`secret_id_for`.
        settings: Settings to use. Defaults to the process-wide settings.
        fetcher: Secret Manager reader. Defaults to :func:`fetch_from_secret_manager`.
        environ: Environment mapping. Defaults to ``os.environ``.
        default: Value returned when the secret is not found anywhere.

    Returns:
        The secret value, or ``default`` when it is not configured.
    """
    resolved_settings = settings or get_settings()
    env = os.environ if environ is None else environ
    resolved_secret_id = secret_id or secret_id_for(env_name)

    if resolved_settings.use_secret_manager and resolved_settings.google_cloud_project:
        read = fetcher or fetch_from_secret_manager
        try:
            value = read(resolved_settings.google_cloud_project, resolved_secret_id)
        except Exception as exc:  # Deliberately broad: any failure falls back to env.
            logger.warning(
                "secret_manager_unavailable",
                secret_name=env_name,
                secret_id=resolved_secret_id,
                error_type=type(exc).__name__,
            )
        else:
            if value:
                logger.info("secret_resolved", secret_name=env_name, source="secret_manager")
                return value

    value = env.get(env_name)
    if value:
        logger.debug("secret_resolved", secret_name=env_name, source="environment")
        return value

    logger.debug("secret_not_configured", secret_name=env_name)
    return default


def hydrate_environment(
    env_names: Iterable[str],
    *,
    settings: Settings | None = None,
    fetcher: SecretFetcher | None = None,
    environ: MutableMapping[str, str] | None = None,
) -> list[str]:
    """Copy secrets from Secret Manager into the environment when they are missing.

    Libraries such as the Google GenAI SDK read ``GOOGLE_API_KEY`` straight
    from the environment. This lets a deployed agent keep the key in Secret
    Manager while local runs keep using a ``.env`` file. Variables that are
    already set are left untouched.

    Args:
        env_names: Environment variable names to hydrate.
        settings: Settings to use. Defaults to the process-wide settings.
        fetcher: Secret Manager reader, mainly for tests.
        environ: Mapping to update. Defaults to ``os.environ``.

    Returns:
        The names that were newly set from Secret Manager.
    """
    env = os.environ if environ is None else environ
    hydrated: list[str] = []
    for name in env_names:
        if env.get(name):
            continue
        value = get_secret(name, settings=settings, fetcher=fetcher, environ=env)
        if value:
            env[name] = value
            hydrated.append(name)
    return hydrated
