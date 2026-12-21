"""Strict Pydantic v2 input and output schemas for every desk tool.

Every model forbids unknown fields (``extra="forbid"``). Input models are
enforced by :func:`lab_ops_triage_agent.tools.errors.guided_tool` before a
tool body runs, and output models are enforced on the value it returns.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

INCIDENT_ID_PATTERN = r"^INC-\d{4}$"
ORDER_ID_PATTERN = r"^ORD-\d{5}$"
ACCOUNT_ID_PATTERN = r"^ACC-\d{4}$"

Severity = Literal["SEV1", "SEV2", "SEV3", "SEV4"]
CriticalSeverity = Literal["SEV1", "SEV2"]
IncidentStatus = Literal["open", "investigating", "mitigated", "resolved"]
ServiceName = Literal[
    "checkout-api",
    "identity-gateway",
    "billing-ledger",
    "data-pipeline",
    "notification-hub",
]
OncallTeam = Literal["platform", "network", "database", "payments", "identity"]
RefundReason = Literal["service_outage", "duplicate_charge", "billing_error", "customer_request"]
SuspensionReason = Literal["suspected_fraud", "chargeback_dispute", "payment_delinquency"]
OrderStatus = Literal["paid", "partially_refunded", "refunded", "chargeback"]
AccountStatus = Literal["active", "suspended", "closed"]
ApprovalMode = Literal["auto", "human_approved"]


def _normalize_identifier(value: Any) -> Any:
    """Trim and upper-case identifier strings so ``inc-1001`` is accepted."""
    return value.strip().upper() if isinstance(value, str) else value


IncidentId = Annotated[
    str,
    BeforeValidator(_normalize_identifier),
    Field(pattern=INCIDENT_ID_PATTERN, description="Incident ID such as INC-1001."),
]
OrderId = Annotated[
    str,
    BeforeValidator(_normalize_identifier),
    Field(pattern=ORDER_ID_PATTERN, description="Order ID such as ORD-20001."),
]
AccountId = Annotated[
    str,
    BeforeValidator(_normalize_identifier),
    Field(pattern=ACCOUNT_ID_PATTERN, description="Billing account ID such as ACC-3001."),
]


class StrictModel(BaseModel):
    """Base model: unknown fields are rejected and strings are trimmed."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --------------------------------------------------------------------------
# Guided error payload
# --------------------------------------------------------------------------


class ToolError(StrictModel):
    """Guided error payload returned by tools instead of raising.

    Attributes:
        status: Always ``"error"``.
        error_code: Stable, machine-readable code such as ``INCIDENT_NOT_FOUND``.
        message: What went wrong, in plain language.
        recovery_hint: The concrete next step that would fix the call.
        valid_examples: Example argument sets that are known to be valid.
    """

    status: Literal["error"] = "error"
    error_code: str = Field(pattern=r"^[A-Z][A-Z0-9_]+$")
    message: str = Field(min_length=1)
    recovery_hint: str = Field(min_length=1)
    valid_examples: list[dict[str, Any]] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Incident tools
# --------------------------------------------------------------------------


class IncidentRecord(StrictModel):
    """An incident as returned to the agent."""

    incident_id: IncidentId
    title: str
    severity: Severity
    status: IncidentStatus
    affected_service: ServiceName
    opened_at: str = Field(description="ISO 8601 UTC timestamp.")
    summary: str
    assigned_team: OncallTeam
    escalation_level: int = Field(ge=0)
    runbook_ids: list[str]


class LookupIncidentByIdInput(StrictModel):
    """Arguments for ``lookup_incident_by_id``."""

    incident_id: IncidentId


class LookupIncidentByIdOutput(StrictModel):
    """Result of ``lookup_incident_by_id``."""

    status: Literal["success"] = "success"
    incident: IncidentRecord


class SearchRunbookArticlesInput(StrictModel):
    """Arguments for ``search_runbook_articles``."""

    query: str = Field(min_length=3, max_length=200)
    max_results: int = Field(default=3, ge=1, le=5)


class RunbookArticle(StrictModel):
    """A runbook article matched by a search."""

    article_id: str
    title: str
    service: ServiceName
    summary: str
    steps: list[str]
    relevance_score: float = Field(ge=0)


class SearchRunbookArticlesOutput(StrictModel):
    """Result of ``search_runbook_articles``."""

    status: Literal["success"] = "success"
    query: str
    total_matches: int = Field(ge=0)
    articles: list[RunbookArticle]


class CreateCriticalIncidentInput(StrictModel):
    """Arguments for ``create_critical_incident``."""

    title: str = Field(min_length=10, max_length=120)
    affected_service: ServiceName
    severity: CriticalSeverity
    summary: str = Field(min_length=20, max_length=1000)


class CreateCriticalIncidentOutput(StrictModel):
    """Result of ``create_critical_incident``."""

    status: Literal["success"] = "success"
    incident: IncidentRecord
    paging_policy: str


class EscalateIncidentToOncallInput(StrictModel):
    """Arguments for ``escalate_incident_to_oncall``."""

    incident_id: IncidentId
    oncall_team: OncallTeam
    justification: str = Field(min_length=15, max_length=500)


class EscalateIncidentToOncallOutput(StrictModel):
    """Result of ``escalate_incident_to_oncall``."""

    status: Literal["success"] = "success"
    incident_id: IncidentId
    oncall_team: OncallTeam
    page_id: str
    escalation_level: int = Field(ge=1)
    paged_rotation: str
    acknowledgement_sla_minutes: int = Field(gt=0)


# --------------------------------------------------------------------------
# Refund and billing tools
# --------------------------------------------------------------------------


class OrderRecord(StrictModel):
    """A customer order with customer identity fields masked."""

    order_id: OrderId
    account_id: AccountId
    customer_display_name: str = Field(description="Given name and family initial only.")
    customer_email_masked: str
    product: str
    amount_usd: float = Field(ge=0)
    refunded_usd: float = Field(ge=0)
    remaining_refundable_usd: float = Field(ge=0)
    purchased_on: str = Field(description="ISO 8601 date.")
    status: OrderStatus


class LookupCustomerOrderInput(StrictModel):
    """Arguments for ``lookup_customer_order``."""

    order_id: OrderId


class LookupCustomerOrderOutput(StrictModel):
    """Result of ``lookup_customer_order``."""

    status: Literal["success"] = "success"
    order: OrderRecord


class CalculateRefundEligibilityInput(StrictModel):
    """Arguments for ``calculate_refund_eligibility``."""

    order_id: OrderId
    reason: RefundReason


class CalculateRefundEligibilityOutput(StrictModel):
    """Result of ``calculate_refund_eligibility``."""

    status: Literal["success"] = "success"
    order_id: OrderId
    reason: RefundReason
    eligible: bool
    eligible_amount_usd: float = Field(ge=0)
    policy_rule: str
    explanation: str
    requires_human_approval: bool


class IssueCustomerRefundInput(StrictModel):
    """Arguments for ``issue_customer_refund``."""

    order_id: OrderId
    amount_usd: float = Field(gt=0, le=100_000)
    reason: RefundReason


class IssueCustomerRefundOutput(StrictModel):
    """Result of ``issue_customer_refund``."""

    status: Literal["success"] = "success"
    refund_id: str
    order_id: OrderId
    amount_usd: float = Field(gt=0)
    reason: RefundReason
    remaining_refundable_usd: float = Field(ge=0)
    approval_mode: ApprovalMode


class SuspendBillingAccountInput(StrictModel):
    """Arguments for ``suspend_billing_account``."""

    account_id: AccountId
    reason: SuspensionReason
    justification: str = Field(min_length=15, max_length=500)


class SuspendBillingAccountOutput(StrictModel):
    """Result of ``suspend_billing_account``."""

    status: Literal["success"] = "success"
    account_id: AccountId
    previous_status: AccountStatus
    new_status: AccountStatus
    reason: SuspensionReason
    case_id: str
