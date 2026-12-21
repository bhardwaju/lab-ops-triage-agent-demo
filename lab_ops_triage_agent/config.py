"""Typed runtime settings resolved from environment variables.

No secret values live here. Credentials such as ``GOOGLE_API_KEY`` are read
by the Google GenAI SDK directly from the environment, optionally hydrated
from Secret Manager by :mod:`lab_ops_triage_agent.secrets`.
"""

import os
from collections.abc import Mapping
from functools import lru_cache
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field

APP_NAME = "lab_ops_triage_agent"

SessionBackend = Literal["memory", "sqlite", "postgres", "vertex"]
MemoryBackend = Literal["in_memory", "vertex"]
TraceExporter = Literal["none", "otlp", "cloud_trace"]

_TRUTHY = frozenset({"1", "true", "yes", "on"})


class Settings(BaseModel):
    """Immutable application settings.

    Attributes:
        environment: Deployment environment label used in logs and traces.
        fast_model: Model for routing, triage, execution and refunds.
        reasoning_model: Model for root-cause planning.
        refund_confirmation_threshold_usd: Refunds above this need human approval.
        session_backend: Which session service to build for the local runner.
        session_db_url: SQLAlchemy async URL for the SQLite backend.
        db_host: Cloud SQL host (private IP or Auth Proxy address) for Postgres.
        db_port: Postgres port.
        db_name: Postgres database name.
        db_user: Postgres user name. The password is resolved as a secret.
        memory_backend: Which long-term memory service to build.
        google_cloud_project: Google Cloud project ID for optional integrations.
        google_cloud_location: Google Cloud region for optional integrations.
        agent_engine_id: Agent Engine resource ID for Vertex AI sessions and memory.
        use_secret_manager: Resolve secrets from Secret Manager before the environment.
        log_level: Minimum log level name.
        log_json: Emit JSON logs when true, key-value console logs when false.
        trace_exporter: Where OpenTelemetry spans are exported.
        dlp_enabled: Add a Cloud DLP pass on top of regex PII redaction.
        model_armor_template: Full Model Armor template resource name, if used.
        model_armor_fail_closed: Block the response when Model Armor is unreachable.
        context_token_budget: Token budget enforced by the token-window helper.
        compaction_interval: Invocations between sliding-window compactions.
        compaction_overlap: Invocations of overlap kept between compactions.
        compaction_token_threshold: Prompt token count that triggers compaction.
        compaction_event_retention: Raw events kept after token-based compaction.
        cache_min_tokens: Minimum request size before context caching is used.
        cache_ttl_seconds: Lifetime of a context cache entry.
        cache_intervals: Invocations a context cache entry is reused for.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    environment: str = "local"
    fast_model: str = "gemini-2.5-flash"
    reasoning_model: str = "gemini-2.5-pro"
    refund_confirmation_threshold_usd: float = Field(default=250.0, gt=0)

    session_backend: SessionBackend = "sqlite"
    session_db_url: str = "sqlite+aiosqlite:///./.data/sessions.db"
    db_host: str | None = None
    db_port: int = Field(default=5432, gt=0, lt=65536)
    db_name: str = "lab_ops_sessions"
    db_user: str = "lab_ops_agent"
    memory_backend: MemoryBackend = "in_memory"

    google_cloud_project: str | None = None
    google_cloud_location: str = "us-central1"
    agent_engine_id: str | None = None
    use_secret_manager: bool = False

    log_level: str = "INFO"
    log_json: bool = True
    trace_exporter: TraceExporter = "none"

    dlp_enabled: bool = False
    model_armor_template: str | None = None
    model_armor_fail_closed: bool = False

    context_token_budget: int = Field(default=120_000, gt=0)
    compaction_interval: int = Field(default=5, gt=0)
    compaction_overlap: int = Field(default=1, ge=0)
    compaction_token_threshold: int = Field(default=60_000, gt=0)
    compaction_event_retention: int = Field(default=12, ge=0)
    cache_min_tokens: int = Field(default=4096, ge=0)
    cache_ttl_seconds: int = Field(default=1800, gt=0)
    cache_intervals: int = Field(default=10, gt=0)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Self:
        """Build settings from environment variables.

        Args:
            environ: Mapping to read from. Defaults to ``os.environ``.

        Returns:
            A validated settings object. Unset variables keep their defaults.

        Raises:
            pydantic.ValidationError: If a variable holds an invalid value.
        """
        env = os.environ if environ is None else environ
        values: dict[str, object] = {}

        def text(field: str, name: str) -> None:
            raw = env.get(name, "").strip()
            if raw:
                values[field] = raw

        def flag(field: str, name: str) -> None:
            raw = env.get(name, "").strip().lower()
            if raw:
                values[field] = raw in _TRUTHY

        text("environment", "LAB_OPS_ENVIRONMENT")
        text("fast_model", "LAB_OPS_FAST_MODEL")
        text("reasoning_model", "LAB_OPS_REASONING_MODEL")
        text("refund_confirmation_threshold_usd", "LAB_OPS_REFUND_CONFIRMATION_THRESHOLD_USD")
        text("session_backend", "LAB_OPS_SESSION_BACKEND")
        text("session_db_url", "LAB_OPS_SESSION_DB_URL")
        text("db_host", "LAB_OPS_DB_HOST")
        text("db_port", "LAB_OPS_DB_PORT")
        text("db_name", "LAB_OPS_DB_NAME")
        text("db_user", "LAB_OPS_DB_USER")
        text("memory_backend", "LAB_OPS_MEMORY_BACKEND")
        text("google_cloud_project", "GOOGLE_CLOUD_PROJECT")
        text("google_cloud_location", "GOOGLE_CLOUD_LOCATION")
        text("agent_engine_id", "LAB_OPS_AGENT_ENGINE_ID")
        flag("use_secret_manager", "LAB_OPS_USE_SECRET_MANAGER")
        text("log_level", "LAB_OPS_LOG_LEVEL")
        flag("log_json", "LAB_OPS_LOG_JSON")
        text("trace_exporter", "LAB_OPS_TRACE_EXPORTER")
        flag("dlp_enabled", "LAB_OPS_DLP_ENABLED")
        text("model_armor_template", "LAB_OPS_MODEL_ARMOR_TEMPLATE")
        flag("model_armor_fail_closed", "LAB_OPS_MODEL_ARMOR_FAIL_CLOSED")
        text("context_token_budget", "LAB_OPS_CONTEXT_TOKEN_BUDGET")
        return cls.model_validate(values)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, read from the environment once.

    Returns:
        The cached settings. Call ``get_settings.cache_clear()`` to re-read.
    """
    return Settings.from_env()
