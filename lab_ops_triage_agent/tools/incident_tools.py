"""Incident tools: lookup, runbook search, critical incident creation, escalation.

All data is synthetic. The mutating tools change in-memory fixtures only.
"""

import re
from datetime import UTC, datetime
from typing import Any

from lab_ops_triage_agent.policy import ACKNOWLEDGEMENT_SLA_MINUTES, PAGING_POLICY, SERVICE_OWNERS
from lab_ops_triage_agent.tools.errors import ToolFailure, guided_tool
from lab_ops_triage_agent.tools.schemas import (
    CreateCriticalIncidentInput,
    CreateCriticalIncidentOutput,
    CriticalSeverity,
    EscalateIncidentToOncallInput,
    EscalateIncidentToOncallOutput,
    IncidentRecord,
    LookupIncidentByIdInput,
    LookupIncidentByIdOutput,
    OncallTeam,
    RunbookArticle,
    SearchRunbookArticlesInput,
    SearchRunbookArticlesOutput,
    ServiceName,
)
from lab_ops_triage_agent.tools.store import get_store

_STOPWORDS = frozenset(
    {"the", "and", "for", "with", "from", "that", "this", "are", "was", "how", "what", "why"}
)


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) >= 3 and token not in _STOPWORDS
    }


def _known_incident_examples(limit: int = 3) -> list[dict[str, Any]]:
    return [{"incident_id": incident_id} for incident_id in sorted(get_store().incidents)[:limit]]


def _get_incident(incident_id: str) -> dict[str, Any]:
    incident = get_store().incidents.get(incident_id)
    if incident is None:
        raise ToolFailure(
            error_code="INCIDENT_NOT_FOUND",
            message=f"No incident exists with ID {incident_id}.",
            recovery_hint=(
                "Ask the user to confirm the incident ID. Do not guess an ID. "
                "valid_examples lists IDs that exist."
            ),
            valid_examples=_known_incident_examples(),
        )
    return incident


@guided_tool(
    input_model=LookupIncidentByIdInput,
    output_model=LookupIncidentByIdOutput,
    examples=[{"incident_id": "INC-1001"}],
)
def lookup_incident_by_id(incident_id: str) -> dict[str, Any]:
    """Look up one incident record by its exact incident ID.

    Use this first whenever the user mentions an incident ID. It is read-only
    and safe to call without approval.

    Args:
        incident_id: Incident identifier in the form ``INC-`` followed by four
            digits, for example ``INC-1001``.

    Returns:
        On success, ``{"status": "success", "incident": {...}}`` where the
        incident carries its title, severity, status, affected service, owning
        team, escalation level and linked runbook IDs. On failure, a guided
        error dict with ``status`` set to ``"error"`` plus ``error_code``
        (``INVALID_ARGUMENTS`` or ``INCIDENT_NOT_FOUND``), ``message``,
        ``recovery_hint`` and ``valid_examples``.
    """
    incident = _get_incident(incident_id)
    return LookupIncidentByIdOutput(incident=IncidentRecord(**incident)).model_dump(mode="json")


@guided_tool(
    input_model=SearchRunbookArticlesInput,
    output_model=SearchRunbookArticlesOutput,
    examples=[
        {"query": "checkout 5xx connection pool exhaustion", "max_results": 3},
        {"query": "duplicate charge reconciliation"},
    ],
)
def search_runbook_articles(query: str, max_results: int = 3) -> dict[str, Any]:
    """Search the runbook library for articles relevant to a symptom or service.

    Use this to ground a diagnosis or remediation plan in documented steps.
    It is read-only. An empty result is a valid outcome: it means no runbook
    covers the query, so say that rather than inventing steps.

    Args:
        query: Symptom, service name or keywords, between 3 and 200
            characters, for example ``"checkout 5xx connection pool"``.
        max_results: Maximum number of articles to return, from 1 to 5.

    Returns:
        On success, ``{"status": "success", "query": ..., "total_matches": N,
        "articles": [...]}`` with articles ordered by relevance, each carrying
        an article ID, title, service, summary and ordered steps. On failure,
        a guided error dict with ``status`` set to ``"error"`` plus
        ``error_code`` (``INVALID_ARGUMENTS``), ``message``, ``recovery_hint``
        and ``valid_examples``.
    """
    query_tokens = _tokens(query)
    scored: list[tuple[float, dict[str, Any]]] = []
    for article in get_store().runbooks:
        score = (
            3.0 * len(query_tokens & set(article["keywords"]))
            + 2.0 * len(query_tokens & _tokens(article["title"]))
            + 2.0 * len(query_tokens & _tokens(article["service"]))
            + 1.0 * len(query_tokens & _tokens(article["summary"]))
        )
        if score > 0:
            scored.append((score, article))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["article_id"]))

    articles = [
        RunbookArticle(
            article_id=article["article_id"],
            title=article["title"],
            service=article["service"],
            summary=article["summary"],
            steps=article["steps"],
            relevance_score=score,
        )
        for score, article in scored[:max_results]
    ]
    return SearchRunbookArticlesOutput(
        query=query, total_matches=len(scored), articles=articles
    ).model_dump(mode="json")


@guided_tool(
    input_model=CreateCriticalIncidentInput,
    output_model=CreateCriticalIncidentOutput,
    examples=[
        {
            "title": "Checkout API returning 5xx for all regions",
            "affected_service": "checkout-api",
            "severity": "SEV1",
            "summary": "All checkout requests fail with HTTP 503 since 10:02 UTC after a deploy.",
        }
    ],
)
def create_critical_incident(
    title: str,
    affected_service: ServiceName,
    severity: CriticalSeverity,
    summary: str,
) -> dict[str, Any]:
    """Create a new SEV1 or SEV2 incident and apply the paging policy.

    This changes state and pages people, so it always requires human approval
    before it runs. Only use it when no active critical incident already
    covers the affected service; otherwise escalate the existing incident.

    Args:
        title: Short incident title, between 10 and 120 characters.
        affected_service: The impacted service. One of ``checkout-api``,
            ``identity-gateway``, ``billing-ledger``, ``data-pipeline`` or
            ``notification-hub``.
        severity: ``SEV1`` for a full outage or data loss, ``SEV2`` for a
            major degradation. Lower severities are not created by this tool.
        summary: Factual description of impact and evidence, between 20 and
            1000 characters.

    Returns:
        On success, ``{"status": "success", "incident": {...},
        "paging_policy": ...}`` with the new incident record. On failure, a
        guided error dict with ``status`` set to ``"error"`` plus
        ``error_code`` (``INVALID_ARGUMENTS`` or ``DUPLICATE_ACTIVE_INCIDENT``),
        ``message``, ``recovery_hint`` and ``valid_examples``.
    """
    store = get_store()
    for existing in store.incidents.values():
        if (
            existing["affected_service"] == affected_service
            and existing["severity"] in ("SEV1", "SEV2")
            and existing["status"] != "resolved"
        ):
            raise ToolFailure(
                error_code="DUPLICATE_ACTIVE_INCIDENT",
                message=(
                    f"{existing['incident_id']} is already an active {existing['severity']} "
                    f"incident for {affected_service}."
                ),
                recovery_hint=(
                    "Do not create a second incident. Use escalate_incident_to_oncall with the "
                    "existing incident ID shown in valid_examples if more help is needed."
                ),
                valid_examples=[{"incident_id": existing["incident_id"]}],
            )

    incident_id = store.next_incident_id()
    record = {
        "incident_id": incident_id,
        "title": title,
        "severity": severity,
        "status": "open",
        "affected_service": affected_service,
        "opened_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": summary,
        "assigned_team": SERVICE_OWNERS[affected_service],
        "escalation_level": 0,
        "runbook_ids": [
            article["article_id"]
            for article in store.runbooks
            if article["service"] == affected_service
        ],
    }
    store.incidents[incident_id] = record
    return CreateCriticalIncidentOutput(
        incident=IncidentRecord(**record), paging_policy=PAGING_POLICY[severity]
    ).model_dump(mode="json")


@guided_tool(
    input_model=EscalateIncidentToOncallInput,
    output_model=EscalateIncidentToOncallOutput,
    examples=[
        {
            "incident_id": "INC-1001",
            "oncall_team": "payments",
            "justification": "Error rate has stayed above 2 percent for 15 minutes.",
        }
    ],
)
def escalate_incident_to_oncall(
    incident_id: str,
    oncall_team: OncallTeam,
    justification: str,
) -> dict[str, Any]:
    """Page an on-call team for an existing, unresolved incident.

    This pages people, so it always requires human approval before it runs.
    Look the incident up first to confirm it exists and is not resolved.

    Args:
        incident_id: Incident identifier in the form ``INC-`` followed by four
            digits, for example ``INC-1001``.
        oncall_team: Team to page. One of ``platform``, ``network``,
            ``database``, ``payments`` or ``identity``.
        justification: Why escalation is needed now, between 15 and 500
            characters. It is recorded on the page.

    Returns:
        On success, ``{"status": "success", "incident_id": ..., "oncall_team":
        ..., "page_id": ..., "escalation_level": N, "paged_rotation": ...,
        "acknowledgement_sla_minutes": N}``. On failure, a guided error dict
        with ``status`` set to ``"error"`` plus ``error_code``
        (``INVALID_ARGUMENTS``, ``INCIDENT_NOT_FOUND`` or
        ``INCIDENT_ALREADY_RESOLVED``), ``message``, ``recovery_hint`` and
        ``valid_examples``.
    """
    store = get_store()
    incident = _get_incident(incident_id)
    if incident["status"] == "resolved":
        raise ToolFailure(
            error_code="INCIDENT_ALREADY_RESOLVED",
            message=f"{incident_id} is resolved, so it cannot be escalated.",
            recovery_hint=(
                "Tell the user the incident is resolved. If the problem has returned, propose "
                "creating a new critical incident instead."
            ),
            valid_examples=[
                {"incident_id": key}
                for key, value in sorted(store.incidents.items())
                if value["status"] != "resolved"
            ][:3],
        )

    incident["escalation_level"] += 1
    if incident["status"] == "open":
        incident["status"] = "investigating"
    level = incident["escalation_level"]
    page_id = store.next_reference("page", "PG")
    rotation = f"{oncall_team}-{'primary' if level == 1 else 'secondary'}"
    store.pages.append(
        {
            "page_id": page_id,
            "incident_id": incident_id,
            "oncall_team": oncall_team,
            "justification": justification,
        }
    )
    return EscalateIncidentToOncallOutput(
        incident_id=incident_id,
        oncall_team=oncall_team,
        page_id=page_id,
        escalation_level=level,
        paged_rotation=rotation,
        acknowledgement_sla_minutes=ACKNOWLEDGEMENT_SLA_MINUTES[incident["severity"]],
    ).model_dump(mode="json")
