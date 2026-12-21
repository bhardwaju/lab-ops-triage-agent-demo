"""Refund and billing tools: order lookup, eligibility, refunds, account suspension.

All data is synthetic. The mutating tools change in-memory fixtures only; no
payment processor is contacted and no money moves.
"""

from datetime import date
from typing import Any

from google.adk.tools.tool_context import ToolContext

from lab_ops_triage_agent.config import get_settings
from lab_ops_triage_agent.policy import REFUND_WINDOW_DAYS, SERVICE_OUTAGE_CREDIT_RATIO
from lab_ops_triage_agent.tools.errors import ToolFailure, guided_tool
from lab_ops_triage_agent.tools.schemas import (
    CalculateRefundEligibilityInput,
    CalculateRefundEligibilityOutput,
    IssueCustomerRefundInput,
    IssueCustomerRefundOutput,
    LookupCustomerOrderInput,
    LookupCustomerOrderOutput,
    OrderRecord,
    RefundReason,
    SuspendBillingAccountInput,
    SuspendBillingAccountOutput,
    SuspensionReason,
)
from lab_ops_triage_agent.tools.store import get_store


def _mask_email(email: str) -> str:
    local, _, domain = email.partition("@")
    return f"{local[:1]}***@{domain}" if domain else "***"


def _display_name(full_name: str) -> str:
    parts = full_name.split()
    if len(parts) < 2:
        return parts[0] if parts else "Customer"
    return f"{parts[0]} {parts[-1][:1]}."


def _remaining(order: dict[str, Any]) -> float:
    return round(max(order["amount_usd"] - order["refunded_usd"], 0.0), 2)


def _get_order(order_id: str) -> dict[str, Any]:
    store = get_store()
    order = store.orders.get(order_id)
    if order is None:
        raise ToolFailure(
            error_code="ORDER_NOT_FOUND",
            message=f"No order exists with ID {order_id}.",
            recovery_hint=(
                "Ask the user to confirm the order ID. Do not guess an ID. "
                "valid_examples lists IDs that exist."
            ),
            valid_examples=[{"order_id": key} for key in sorted(store.orders)[:3]],
        )
    return order


def _evaluate_eligibility(
    order: dict[str, Any], reason: str, today: date
) -> tuple[bool, float, str, str]:
    """Return ``(eligible, amount, policy_rule, explanation)`` for a refund request."""
    remaining = _remaining(order)
    if order["status"] == "chargeback":
        return (
            False,
            0.0,
            "open_chargeback",
            "Refunds are blocked while a chargeback dispute is open on the order.",
        )
    if order["status"] == "refunded" or remaining <= 0:
        return False, 0.0, "no_remaining_balance", "The order has already been fully refunded."

    window = REFUND_WINDOW_DAYS[reason]
    age_days = (today - date.fromisoformat(order["purchased_on"])).days
    if age_days > window:
        return (
            False,
            0.0,
            "outside_refund_window",
            f"The order is {age_days} days old; {reason} refunds are accepted for {window} days.",
        )

    if reason == "service_outage":
        amount = round(min(remaining, order["amount_usd"] * SERVICE_OUTAGE_CREDIT_RATIO), 2)
        return (
            True,
            amount,
            "service_outage_credit",
            "Service outages are credited at 50 percent of the order amount, capped at the "
            "remaining refundable balance.",
        )
    return (
        True,
        remaining,
        f"{reason}_full_refund",
        f"A {reason} refund covers the full remaining refundable balance.",
    )


@guided_tool(
    input_model=LookupCustomerOrderInput,
    output_model=LookupCustomerOrderOutput,
    examples=[{"order_id": "ORD-20001"}],
)
def lookup_customer_order(order_id: str) -> dict[str, Any]:
    """Look up one customer order by its exact order ID.

    Use this first whenever the user mentions an order ID. It is read-only.
    Customer identity fields are returned masked; never ask for or reveal the
    full email address.

    Args:
        order_id: Order identifier in the form ``ORD-`` followed by five
            digits, for example ``ORD-20001``.

    Returns:
        On success, ``{"status": "success", "order": {...}}`` where the order
        carries its account ID, product, amount, refunded and remaining
        refundable amounts, purchase date, status and masked customer fields.
        On failure, a guided error dict with ``status`` set to ``"error"``
        plus ``error_code`` (``INVALID_ARGUMENTS`` or ``ORDER_NOT_FOUND``),
        ``message``, ``recovery_hint`` and ``valid_examples``.
    """
    order = _get_order(order_id)
    record = OrderRecord(
        order_id=order["order_id"],
        account_id=order["account_id"],
        customer_display_name=_display_name(order["customer_name"]),
        customer_email_masked=_mask_email(order["customer_email"]),
        product=order["product"],
        amount_usd=order["amount_usd"],
        refunded_usd=order["refunded_usd"],
        remaining_refundable_usd=_remaining(order),
        purchased_on=order["purchased_on"],
        status=order["status"],
    )
    return LookupCustomerOrderOutput(order=record).model_dump(mode="json")


@guided_tool(
    input_model=CalculateRefundEligibilityInput,
    output_model=CalculateRefundEligibilityOutput,
    examples=[{"order_id": "ORD-20001", "reason": "duplicate_charge"}],
)
def calculate_refund_eligibility(order_id: str, reason: RefundReason) -> dict[str, Any]:
    """Calculate whether an order is refundable and for how much, under policy.

    Always call this before issuing a refund. It is read-only. An ineligible
    result is a valid outcome, returned with ``eligible`` set to false and an
    explanation; it is not an error.

    Args:
        order_id: Order identifier in the form ``ORD-`` followed by five
            digits, for example ``ORD-20001``.
        reason: Why the refund is requested. One of ``service_outage``,
            ``duplicate_charge``, ``billing_error`` or ``customer_request``.

    Returns:
        On success, ``{"status": "success", "order_id": ..., "reason": ...,
        "eligible": bool, "eligible_amount_usd": N, "policy_rule": ...,
        "explanation": ..., "requires_human_approval": bool}``. The last field
        is true when the eligible amount is above the approval threshold. On
        failure, a guided error dict with ``status`` set to ``"error"`` plus
        ``error_code`` (``INVALID_ARGUMENTS`` or ``ORDER_NOT_FOUND``),
        ``message``, ``recovery_hint`` and ``valid_examples``.
    """
    order = _get_order(order_id)
    eligible, amount, rule, explanation = _evaluate_eligibility(
        order, reason, get_store().reference_date
    )
    threshold = get_settings().refund_confirmation_threshold_usd
    return CalculateRefundEligibilityOutput(
        order_id=order_id,
        reason=reason,
        eligible=eligible,
        eligible_amount_usd=amount,
        policy_rule=rule,
        explanation=explanation,
        requires_human_approval=eligible and amount > threshold,
    ).model_dump(mode="json")


@guided_tool(
    input_model=IssueCustomerRefundInput,
    output_model=IssueCustomerRefundOutput,
    examples=[{"order_id": "ORD-20001", "amount_usd": 180.0, "reason": "duplicate_charge"}],
)
def issue_customer_refund(
    order_id: str,
    amount_usd: float,
    reason: RefundReason,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Issue a refund against an order, within the calculated eligible amount.

    This moves money, so refunds above the approval threshold (250 USD by
    default) pause for human approval before they run. Call
    ``calculate_refund_eligibility`` first and never exceed its
    ``eligible_amount_usd``.

    Args:
        order_id: Order identifier in the form ``ORD-`` followed by five
            digits, for example ``ORD-20001``.
        amount_usd: Refund amount in US dollars. Must be greater than zero and
            no more than the eligible amount for the given reason.
        reason: Why the refund is issued. One of ``service_outage``,
            ``duplicate_charge``, ``billing_error`` or ``customer_request``.
        tool_context: Injected by the runtime. Never supplied by the model.

    Returns:
        On success, ``{"status": "success", "refund_id": ..., "order_id": ...,
        "amount_usd": N, "reason": ..., "remaining_refundable_usd": N,
        "approval_mode": "auto" | "human_approved"}``. On failure, a guided
        error dict with ``status`` set to ``"error"`` plus ``error_code``
        (``INVALID_ARGUMENTS``, ``ORDER_NOT_FOUND``, ``REFUND_NOT_ELIGIBLE``,
        ``REFUND_EXCEEDS_ELIGIBLE_AMOUNT`` or ``APPROVAL_REQUIRED``),
        ``message``, ``recovery_hint`` and ``valid_examples``.
    """
    store = get_store()
    order = _get_order(order_id)
    eligible, eligible_amount, rule, explanation = _evaluate_eligibility(
        order, reason, store.reference_date
    )
    if not eligible:
        raise ToolFailure(
            error_code="REFUND_NOT_ELIGIBLE",
            message=f"{order_id} is not eligible for a {reason} refund ({rule}). {explanation}",
            recovery_hint=(
                "Do not retry with a different amount. Explain the policy rule to the user and "
                "offer to hand off to a human billing reviewer."
            ),
            valid_examples=[],
        )
    amount = round(amount_usd, 2)
    if amount > eligible_amount:
        raise ToolFailure(
            error_code="REFUND_EXCEEDS_ELIGIBLE_AMOUNT",
            message=(
                f"Requested {amount:.2f} USD but only {eligible_amount:.2f} USD is eligible for "
                f"a {reason} refund on {order_id}."
            ),
            recovery_hint=(
                "Retry with an amount at or below the eligible amount shown in valid_examples."
            ),
            valid_examples=[
                {"order_id": order_id, "amount_usd": eligible_amount, "reason": reason}
            ],
        )

    # Defence in depth: even if this function were registered without the
    # confirmation wrapper, a large refund cannot run without recorded approval.
    confirmation = getattr(tool_context, "tool_confirmation", None)
    approved = bool(confirmation is not None and confirmation.confirmed)
    threshold = get_settings().refund_confirmation_threshold_usd
    if amount > threshold and not approved:
        raise ToolFailure(
            error_code="APPROVAL_REQUIRED",
            message=(
                f"Refunds above {threshold:.2f} USD need human approval, and none was recorded."
            ),
            recovery_hint=(
                "Do not retry. Tell the user the refund is waiting for a human approver."
            ),
            valid_examples=[],
        )

    order["refunded_usd"] = round(order["refunded_usd"] + amount, 2)
    remaining = _remaining(order)
    order["status"] = "refunded" if remaining <= 0 else "partially_refunded"
    refund_id = store.next_reference("refund", "RF")
    store.refunds.append(
        {"refund_id": refund_id, "order_id": order_id, "amount_usd": amount, "reason": reason}
    )
    return IssueCustomerRefundOutput(
        refund_id=refund_id,
        order_id=order_id,
        amount_usd=amount,
        reason=reason,
        remaining_refundable_usd=remaining,
        approval_mode="human_approved" if approved else "auto",
    ).model_dump(mode="json")


@guided_tool(
    input_model=SuspendBillingAccountInput,
    output_model=SuspendBillingAccountOutput,
    examples=[
        {
            "account_id": "ACC-3005",
            "reason": "chargeback_dispute",
            "justification": "Open chargeback on ORD-20006 pending billing review.",
        }
    ],
)
def suspend_billing_account(
    account_id: str,
    reason: SuspensionReason,
    justification: str,
) -> dict[str, Any]:
    """Suspend a billing account so that no further charges are taken.

    This cuts off a customer's service, so it always requires human approval
    before it runs. Use it only for the listed reasons, never as a response to
    an ordinary refund request.

    Args:
        account_id: Billing account identifier in the form ``ACC-`` followed
            by four digits, for example ``ACC-3005``.
        reason: Why the account is suspended. One of ``suspected_fraud``,
            ``chargeback_dispute`` or ``payment_delinquency``.
        justification: Evidence supporting the suspension, between 15 and 500
            characters. It is recorded on the review case.

    Returns:
        On success, ``{"status": "success", "account_id": ...,
        "previous_status": ..., "new_status": "suspended", "reason": ...,
        "case_id": ...}``. On failure, a guided error dict with ``status`` set
        to ``"error"`` plus ``error_code`` (``INVALID_ARGUMENTS``,
        ``ACCOUNT_NOT_FOUND``, ``ACCOUNT_ALREADY_SUSPENDED`` or
        ``ACCOUNT_CLOSED``), ``message``, ``recovery_hint`` and
        ``valid_examples``.
    """
    store = get_store()
    account = store.accounts.get(account_id)
    active_examples = [
        {
            "account_id": key,
            "reason": "chargeback_dispute",
            "justification": "Open chargeback pending billing review.",
        }
        for key, value in sorted(store.accounts.items())
        if value["status"] == "active"
    ][:2]
    if account is None:
        raise ToolFailure(
            error_code="ACCOUNT_NOT_FOUND",
            message=f"No billing account exists with ID {account_id}.",
            recovery_hint=(
                "Look up the order with lookup_customer_order to find the correct account ID. "
                "Do not guess an ID."
            ),
            valid_examples=active_examples,
        )
    previous_status = account["status"]
    if previous_status == "suspended":
        raise ToolFailure(
            error_code="ACCOUNT_ALREADY_SUSPENDED",
            message=f"{account_id} is already suspended.",
            recovery_hint="No action is needed. Tell the user the account is already suspended.",
            valid_examples=active_examples,
        )
    if previous_status == "closed":
        raise ToolFailure(
            error_code="ACCOUNT_CLOSED",
            message=f"{account_id} is closed and cannot be suspended.",
            recovery_hint="No action is possible. Tell the user the account is closed.",
            valid_examples=active_examples,
        )

    account["status"] = "suspended"
    account["risk_flags"] = sorted({*account["risk_flags"], reason})
    return SuspendBillingAccountOutput(
        account_id=account_id,
        previous_status=previous_status,
        new_status="suspended",
        reason=reason,
        case_id=store.next_reference("case", "CASE"),
    ).model_dump(mode="json")
