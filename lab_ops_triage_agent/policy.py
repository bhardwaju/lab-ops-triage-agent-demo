"""Business policy constants shared by tools and guardrails.

These values are synthetic demo policy, not real operating procedure.
"""

from typing import Final

REFUND_HARD_LIMIT_USD: Final[float] = 5000.0
"""Refunds above this are blocked outright, regardless of human approval."""

MAX_TOOL_STRING_ARG_LENGTH: Final[int] = 2000
"""Longest string argument a tool call may carry."""

REFUND_WINDOW_DAYS: Final[dict[str, int]] = {
    "customer_request": 30,
    "service_outage": 90,
    "duplicate_charge": 90,
    "billing_error": 90,
}
"""Days after purchase during which each refund reason is accepted."""

SERVICE_OUTAGE_CREDIT_RATIO: Final[float] = 0.5
"""Share of the order amount credited for a service outage."""

SERVICE_OWNERS: Final[dict[str, str]] = {
    "checkout-api": "payments",
    "identity-gateway": "identity",
    "billing-ledger": "payments",
    "data-pipeline": "platform",
    "notification-hub": "platform",
}
"""Owning on-call team for each service."""

ACKNOWLEDGEMENT_SLA_MINUTES: Final[dict[str, int]] = {
    "SEV1": 5,
    "SEV2": 15,
    "SEV3": 30,
    "SEV4": 60,
}
"""On-call acknowledgement target per severity."""

PAGING_POLICY: Final[dict[str, str]] = {
    "SEV1": "Page the primary and secondary on-call immediately and open a bridge.",
    "SEV2": "Page the primary on-call immediately.",
}
"""Paging policy applied when a critical incident is created."""

TOOL_ALLOWLIST: Final[dict[str, frozenset[str]]] = {
    "lookup_incident_by_id": frozenset({"incident_triage_agent", "incident_executor_agent"}),
    "search_runbook_articles": frozenset({"incident_triage_agent", "root_cause_planner_agent"}),
    "create_critical_incident": frozenset({"incident_executor_agent"}),
    "escalate_incident_to_oncall": frozenset({"incident_executor_agent"}),
    "lookup_customer_order": frozenset({"refund_specialist"}),
    "calculate_refund_eligibility": frozenset({"refund_specialist"}),
    "issue_customer_refund": frozenset({"refund_specialist"}),
    "suspend_billing_account": frozenset({"refund_specialist"}),
}
"""Least-privilege policy: which agents may call each desk tool.

This is declared independently of the agent definitions on purpose, so that a
tool accidentally attached to the wrong agent is still blocked at call time.
"""
