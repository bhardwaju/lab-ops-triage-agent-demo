"""Session service factory: SQLite by default, Cloud SQL Postgres or Vertex AI optionally.

This factory is used by the project's own runner (``main.py``). When the agent
is served by ``adk web``, ``adk api_server`` or Agent Engine, the hosting
runtime chooses the session service instead; see the README for the
equivalent ``--session_service_uri`` values.
"""

from pathlib import Path

import structlog
from google.adk.sessions import (
    BaseSessionService,
    DatabaseSessionService,
    InMemorySessionService,
    VertexAiSessionService,
)
from sqlalchemy.engine import URL, make_url

from lab_ops_triage_agent.config import Settings, get_settings
from lab_ops_triage_agent.secrets import get_secret

logger = structlog.get_logger(__name__)

DB_PASSWORD_ENV = "LAB_OPS_DB_PASSWORD"  # noqa: S105 - an environment variable name
DB_PASSWORD_SECRET_ID = "lab-ops-db-password"  # noqa: S105 - a Secret Manager secret ID


class SessionConfigurationError(ValueError):
    """Raised when the selected session backend is missing required settings."""


def _ensure_sqlite_directory(db_url: str) -> None:
    database = make_url(db_url).database
    if database and database != ":memory:":
        Path(database).expanduser().parent.mkdir(parents=True, exist_ok=True)


def build_postgres_url(settings: Settings, password: str) -> str:
    """Build the async SQLAlchemy URL for a Cloud SQL Postgres instance.

    Args:
        settings: Settings holding host, port, database and user.
        password: Database password, resolved from Secret Manager or the environment.

    Returns:
        A ``postgresql+asyncpg://`` URL with the password safely URL-encoded.

    Raises:
        SessionConfigurationError: If no database host is configured.
    """
    if not settings.db_host:
        raise SessionConfigurationError(
            "LAB_OPS_DB_HOST must be set when LAB_OPS_SESSION_BACKEND=postgres. Use the Cloud "
            "SQL private IP, or 127.0.0.1 when running the Cloud SQL Auth Proxy."
        )
    return URL.create(
        "postgresql+asyncpg",
        username=settings.db_user,
        password=password,
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name,
    ).render_as_string(hide_password=False)


def build_session_service(settings: Settings | None = None) -> BaseSessionService:
    """Build the session service selected by ``LAB_OPS_SESSION_BACKEND``.

    Args:
        settings: Settings to use. Defaults to the process-wide settings.

    Returns:
        ``DatabaseSessionService`` for ``sqlite`` (the default) and
        ``postgres``, ``VertexAiSessionService`` for ``vertex``, or
        ``InMemorySessionService`` for ``memory``.

    Raises:
        SessionConfigurationError: If the backend's required settings are missing.
    """
    resolved = settings or get_settings()
    backend = resolved.session_backend

    if backend == "memory":
        logger.info("session_service_selected", backend=backend, persistent=False)
        return InMemorySessionService()

    if backend == "sqlite":
        _ensure_sqlite_directory(resolved.session_db_url)
        logger.info("session_service_selected", backend=backend, persistent=True)
        return DatabaseSessionService(db_url=resolved.session_db_url)

    if backend == "postgres":
        password = get_secret(DB_PASSWORD_ENV, secret_id=DB_PASSWORD_SECRET_ID, settings=resolved)
        if not password:
            raise SessionConfigurationError(
                f"No database password found. Set {DB_PASSWORD_ENV}, or store it in Secret "
                f"Manager as {DB_PASSWORD_SECRET_ID} and set LAB_OPS_USE_SECRET_MANAGER=true."
            )
        logger.info("session_service_selected", backend=backend, persistent=True)
        return DatabaseSessionService(db_url=build_postgres_url(resolved, password))

    if not (resolved.google_cloud_project and resolved.agent_engine_id):
        raise SessionConfigurationError(
            "GOOGLE_CLOUD_PROJECT and LAB_OPS_AGENT_ENGINE_ID must be set when "
            "LAB_OPS_SESSION_BACKEND=vertex."
        )
    logger.info("session_service_selected", backend=backend, persistent=True)
    return VertexAiSessionService(
        project=resolved.google_cloud_project,
        location=resolved.google_cloud_location,
        agent_engine_id=resolved.agent_engine_id,
    )
