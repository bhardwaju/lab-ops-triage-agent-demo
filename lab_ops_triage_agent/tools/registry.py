"""Tool registry: ``FunctionTool`` wrappers with human-in-the-loop confirmation.

Confirmation policy:

* Static (always): ``create_critical_incident``, ``escalate_incident_to_oncall``
  and ``suspend_billing_account``.
* Dynamic: ``issue_customer_refund`` only when the amount is above the
  configured threshold (250 USD by default).
* None: the read-only lookup, search and eligibility tools.
"""

import math
from collections.abc import Callable
from typing import Any

from google.adk.tools.function_tool import FunctionTool

from lab_ops_triage_agent.config import get_settings
from lab_ops_triage_agent.tools.incident_tools import (
    create_critical_incident,
    escalate_incident_to_oncall,
    lookup_incident_by_id,
    search_runbook_articles,
)
from lab_ops_triage_agent.tools.refund_tools import (
    calculate_refund_eligibility,
    issue_customer_refund,
    lookup_customer_order,
    suspend_billing_account,
)


def refund_requires_confirmation(amount_usd: Any = None, **_other_arguments: Any) -> bool:
    """Decide whether a refund call must pause for human approval.

    ADK calls this with the tool call's arguments before the tool body runs,
    so the value has not yet been validated. Anything that cannot be read as
    a finite number fails closed and asks for approval.

    Args:
        amount_usd: Requested refund amount as sent by the model.
        **_other_arguments: The remaining tool arguments, which are ignored.

    Returns:
        ``True`` when the amount is above the approval threshold or cannot be
        interpreted, ``False`` otherwise.
    """
    try:
        amount = float(amount_usd)
    except (TypeError, ValueError):
        return True
    if not math.isfinite(amount):
        return True
    return amount > get_settings().refund_confirmation_threshold_usd


lookup_incident_by_id_tool = FunctionTool(lookup_incident_by_id)
search_runbook_articles_tool = FunctionTool(search_runbook_articles)
create_critical_incident_tool = FunctionTool(create_critical_incident, require_confirmation=True)
escalate_incident_to_oncall_tool = FunctionTool(
    escalate_incident_to_oncall, require_confirmation=True
)
lookup_customer_order_tool = FunctionTool(lookup_customer_order)
calculate_refund_eligibility_tool = FunctionTool(calculate_refund_eligibility)
issue_customer_refund_tool = FunctionTool(
    issue_customer_refund, require_confirmation=refund_requires_confirmation
)
suspend_billing_account_tool = FunctionTool(suspend_billing_account, require_confirmation=True)

TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_incident_by_id": lookup_incident_by_id,
    "search_runbook_articles": search_runbook_articles,
    "create_critical_incident": create_critical_incident,
    "escalate_incident_to_oncall": escalate_incident_to_oncall,
    "lookup_customer_order": lookup_customer_order,
    "calculate_refund_eligibility": calculate_refund_eligibility,
    "issue_customer_refund": issue_customer_refund,
    "suspend_billing_account": suspend_billing_account,
}
"""The undecorated-name view of every desk tool function."""

ALL_TOOLS: dict[str, FunctionTool] = {
    "lookup_incident_by_id": lookup_incident_by_id_tool,
    "search_runbook_articles": search_runbook_articles_tool,
    "create_critical_incident": create_critical_incident_tool,
    "escalate_incident_to_oncall": escalate_incident_to_oncall_tool,
    "lookup_customer_order": lookup_customer_order_tool,
    "calculate_refund_eligibility": calculate_refund_eligibility_tool,
    "issue_customer_refund": issue_customer_refund_tool,
    "suspend_billing_account": suspend_billing_account_tool,
}
"""Every desk tool, keyed by the name the model sees."""

STATIC_CONFIRMATION_TOOLS = frozenset(
    {"create_critical_incident", "escalate_incident_to_oncall", "suspend_billing_account"}
)
"""Tools that always pause for human approval."""

DYNAMIC_CONFIRMATION_TOOLS = frozenset({"issue_customer_refund"})
"""Tools that pause for human approval depending on their arguments."""

SUCCESS_ACTION_TOOLS = STATIC_CONFIRMATION_TOOLS | DYNAMIC_CONFIRMATION_TOOLS
"""Tools whose success means a state-changing action was really performed."""
