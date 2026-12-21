"""ADK entry module: exposes ``root_agent`` and ``app``.

``adk web``, ``adk run``, ``adk eval`` and ``adk deploy agent_engine`` all
load this module. The ``app`` object carries the plugins and the compaction,
caching and resumability configs, so they apply however the agent is served.
"""

from google.adk.apps.app import App, ResumabilityConfig
from google.adk.models.base_llm import BaseLlm
from google.adk.models.registry import LLMRegistry
from google.adk.plugins.base_plugin import BasePlugin

from lab_ops_triage_agent.agents import build_root_agent
from lab_ops_triage_agent.config import APP_NAME, Settings, get_settings
from lab_ops_triage_agent.context.compaction import (
    ContextWindowPlugin,
    build_context_cache_config,
    build_events_compaction_config,
)
from lab_ops_triage_agent.context.memory import MemoryConsolidationPlugin
from lab_ops_triage_agent.observability.redaction import build_redactor
from lab_ops_triage_agent.observability.structured_logging import configure_logging
from lab_ops_triage_agent.observability.tracing import configure_tracing
from lab_ops_triage_agent.plugins.audit import AuditPlugin
from lab_ops_triage_agent.plugins.guardrails import GuardrailPlugin
from lab_ops_triage_agent.plugins.model_armor import ModelArmorHook
from lab_ops_triage_agent.plugins.telemetry import TelemetryPlugin
from lab_ops_triage_agent.secrets import hydrate_environment

_bootstrapped = False


def bootstrap(settings: Settings | None = None) -> None:
    """Configure logging, tracing and secrets once per process.

    Args:
        settings: Settings to use. Defaults to the process-wide settings.
    """
    global _bootstrapped
    if _bootstrapped:
        return
    resolved = settings or get_settings()
    configure_logging(resolved)
    configure_tracing(resolved)
    # The GenAI SDK reads GOOGLE_API_KEY from the environment. When Secret
    # Manager is enabled and the variable is unset, copy it in from there.
    hydrate_environment(["GOOGLE_API_KEY"], settings=resolved)
    _bootstrapped = True


def build_plugins(settings: Settings | None = None) -> list[BasePlugin]:
    """Build the app's plugins in the order their callbacks must run.

    Order matters because the first plugin to return a value short-circuits
    the rest for that callback:

    1. Telemetry opens the turn span.
    2. Guardrails may block a model or tool call before anything else sees it.
    3. Audit logs intent and outcome for calls the guardrails let through.
    4. Context window trims the request just before it is sent.
    5. Memory consolidation is scheduled after the run.

    Args:
        settings: Settings to use. Defaults to the process-wide settings.

    Returns:
        The ordered plugin list.
    """
    resolved = settings or get_settings()
    redactor = build_redactor(resolved)
    model_armor = (
        ModelArmorHook(resolved.model_armor_template) if resolved.model_armor_template else None
    )
    return [
        TelemetryPlugin(),
        GuardrailPlugin(
            redactor=redactor,
            model_armor=model_armor,
            model_armor_fail_closed=resolved.model_armor_fail_closed,
        ),
        AuditPlugin(redactor=redactor),
        ContextWindowPlugin(max_tokens=resolved.context_token_budget),
        MemoryConsolidationPlugin(redactor=redactor),
    ]


def build_app(
    settings: Settings | None = None,
    *,
    fast_model: str | BaseLlm | None = None,
    reasoning_model: str | BaseLlm | None = None,
    plugins: list[BasePlugin] | None = None,
) -> App:
    """Build the ADK app: agent tree, plugins and context configs.

    Args:
        settings: Settings to use. Defaults to the process-wide settings.
        fast_model: Overrides the fast model, for example with a scripted
            model in offline tests.
        reasoning_model: Overrides the reasoning model.
        plugins: Overrides the plugin list.

    Returns:
        A resumable app with event compaction and context caching enabled.
    """
    resolved = settings or get_settings()
    root = build_root_agent(resolved, fast_model=fast_model, reasoning_model=reasoning_model)
    summarizer_llm = (
        root.model if isinstance(root.model, BaseLlm) else LLMRegistry.new_llm(root.model)
    )
    return App(
        name=APP_NAME,
        root_agent=root,
        plugins=plugins if plugins is not None else build_plugins(resolved),
        events_compaction_config=build_events_compaction_config(resolved, summarizer_llm),
        context_cache_config=build_context_cache_config(resolved),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


bootstrap()
app = build_app()
root_agent = app.root_agent
