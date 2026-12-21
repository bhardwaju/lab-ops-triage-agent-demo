"""Behaviour of the incident and refund tools against the synthetic fixtures."""

from types import SimpleNamespace

import pytest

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
from lab_ops_triage_agent.tools.registry import refund_requires_confirmation
from lab_ops_triage_agent.tools.store import get_store

APPROVED = SimpleNamespace(tool_confirmation=SimpleNamespace(confirmed=True))
REJECTED = SimpleNamespace(tool_confirmation=SimpleNamespace(confirmed=False))


# ---------------------------------------------------------------- incidents


def test_lookup_incident_returns_the_record():
    result = lookup_incident_by_id(incident_id="INC-1001")
    assert result["status"] == "success"
    assert result["incident"]["affected_service"] == "checkout-api"
    assert result["incident"]["severity"] == "SEV2"


def test_lookup_unknown_incident_guides_the_model_to_real_ids():
    result = lookup_incident_by_id(incident_id="INC-9999")
    assert result["error_code"] == "INCIDENT_NOT_FOUND"
    assert {"incident_id": "INC-1001"} in result["valid_examples"]
    assert "Do not guess" in result["recovery_hint"]


def test_runbook_search_ranks_the_matching_service_first():
    result = search_runbook_articles(query="checkout 5xx connection pool exhaustion")
    assert result["status"] == "success"
    assert result["articles"][0]["article_id"] == "RB-101"
    scores = [article["relevance_score"] for article in result["articles"]]
    assert scores == sorted(scores, reverse=True)


def test_runbook_search_respects_max_results():
    result = search_runbook_articles(query="queue delay pool batch", max_results=1)
    assert len(result["articles"]) == 1
    assert result["total_matches"] >= 1


def test_runbook_search_with_no_match_is_an_empty_success_not_an_error():
    result = search_runbook_articles(query="quantum teleportation flux")
    assert result == {
        "status": "success",
        "query": "quantum teleportation flux",
        "total_matches": 0,
        "articles": [],
    }


def test_runbook_search_rejects_out_of_range_max_results():
    assert search_runbook_articles(query="checkout", max_results=50)["error_code"] == (
        "INVALID_ARGUMENTS"
    )


def test_create_critical_incident_adds_a_record_owned_by_the_service_team():
    result = create_critical_incident(
        title="Identity gateway rejecting all logins",
        affected_service="identity-gateway",
        severity="SEV1",
        summary="Every login attempt has returned HTTP 500 since 10:02 UTC.",
    )
    assert result["status"] == "success"
    incident = result["incident"]
    assert incident["incident_id"] == "INC-1006"
    assert incident["assigned_team"] == "identity"
    assert incident["runbook_ids"] == ["RB-102"]
    assert "INC-1006" in get_store().incidents
    assert "primary and secondary" in result["paging_policy"]


def test_create_critical_incident_refuses_a_duplicate_and_points_to_the_existing_one():
    result = create_critical_incident(
        title="Checkout API failing for all users",
        affected_service="checkout-api",
        severity="SEV1",
        summary="All checkout requests fail with HTTP 503 since the last deploy.",
    )
    assert result["error_code"] == "DUPLICATE_ACTIVE_INCIDENT"
    assert result["valid_examples"] == [{"incident_id": "INC-1001"}]
    assert "escalate_incident_to_oncall" in result["recovery_hint"]
    assert len(get_store().incidents) == 5


def test_create_critical_incident_rejects_non_critical_severity():
    result = create_critical_incident(
        title="Minor notification delay observed",
        affected_service="notification-hub",
        severity="SEV3",
        summary="Some notification emails are a few minutes late this morning.",
    )
    assert result["error_code"] == "INVALID_ARGUMENTS"
    assert "severity" in result["message"]


def test_escalation_pages_the_team_and_raises_the_level():
    result = escalate_incident_to_oncall(
        incident_id="INC-1002",
        oncall_team="identity",
        justification="p95 latency has stayed above two seconds for 30 minutes.",
    )
    assert result["status"] == "success"
    assert result["escalation_level"] == 1
    assert result["paged_rotation"] == "identity-primary"
    assert result["acknowledgement_sla_minutes"] == 30
    store = get_store()
    assert store.incidents["INC-1002"]["status"] == "investigating"
    assert store.pages[0]["page_id"] == result["page_id"]


def test_second_escalation_pages_the_secondary_rotation():
    result = escalate_incident_to_oncall(
        incident_id="INC-1004",
        oncall_team="payments",
        justification="Duplicate charges are still being posted by the retry queue.",
    )
    assert result["escalation_level"] == 2
    assert result["paged_rotation"] == "payments-secondary"


def test_escalating_a_resolved_incident_is_refused():
    result = escalate_incident_to_oncall(
        incident_id="INC-1005",
        oncall_team="platform",
        justification="Customer reports that email is delayed again today.",
    )
    assert result["error_code"] == "INCIDENT_ALREADY_RESOLVED"
    assert {"incident_id": "INC-1005"} not in result["valid_examples"]
    assert get_store().pages == []


# ------------------------------------------------------------------ refunds


def test_order_lookup_masks_customer_identity():
    result = lookup_customer_order(order_id="ORD-20001")
    order = result["order"]
    assert order["customer_display_name"] == "Avery L."
    assert order["customer_email_masked"] == "a***@example.com"
    assert "avery.lindqvist@example.com" not in str(result)
    assert "Lindqvist" not in str(result)
    assert order["remaining_refundable_usd"] == 180.0


def test_unknown_order_guides_the_model_to_real_ids():
    result = lookup_customer_order(order_id="ORD-99999")
    assert result["error_code"] == "ORDER_NOT_FOUND"
    assert {"order_id": "ORD-20001"} in result["valid_examples"]


@pytest.mark.parametrize(
    ("order_id", "reason", "eligible", "amount", "rule", "needs_approval"),
    [
        ("ORD-20001", "duplicate_charge", True, 180.0, "duplicate_charge_full_refund", False),
        ("ORD-20002", "billing_error", True, 1200.0, "billing_error_full_refund", True),
        ("ORD-20003", "customer_request", False, 0.0, "outside_refund_window", False),
        ("ORD-20004", "customer_request", False, 0.0, "no_remaining_balance", False),
        ("ORD-20005", "service_outage", True, 240.0, "service_outage_credit", False),
        ("ORD-20006", "billing_error", False, 0.0, "open_chargeback", False),
    ],
)
def test_refund_eligibility_policy(order_id, reason, eligible, amount, rule, needs_approval):
    result = calculate_refund_eligibility(order_id=order_id, reason=reason)
    assert result["status"] == "success"
    assert result["eligible"] is eligible
    assert result["eligible_amount_usd"] == amount
    assert result["policy_rule"] == rule
    assert result["requires_human_approval"] is needs_approval
    assert result["explanation"]


def test_small_refund_is_issued_without_approval():
    result = issue_customer_refund(
        order_id="ORD-20001", amount_usd=180.0, reason="duplicate_charge"
    )
    assert result["status"] == "success"
    assert result["approval_mode"] == "auto"
    assert result["remaining_refundable_usd"] == 0.0
    store = get_store()
    assert store.orders["ORD-20001"]["status"] == "refunded"
    assert store.refunds == [
        {
            "refund_id": result["refund_id"],
            "order_id": "ORD-20001",
            "amount_usd": 180.0,
            "reason": "duplicate_charge",
        }
    ]


def test_partial_refund_leaves_a_balance():
    result = issue_customer_refund(order_id="ORD-20001", amount_usd=50, reason="duplicate_charge")
    assert result["remaining_refundable_usd"] == 130.0
    assert get_store().orders["ORD-20001"]["status"] == "partially_refunded"


@pytest.mark.parametrize("context", [None, REJECTED], ids=["no_context", "rejected"])
def test_large_refund_without_recorded_approval_is_refused_by_the_tool_itself(context):
    result = issue_customer_refund(
        order_id="ORD-20002", amount_usd=1200.0, reason="billing_error", tool_context=context
    )
    assert result["error_code"] == "APPROVAL_REQUIRED"
    assert get_store().refunds == []
    assert get_store().orders["ORD-20002"]["refunded_usd"] == 0.0


def test_large_refund_with_recorded_approval_is_issued():
    result = issue_customer_refund(
        order_id="ORD-20002", amount_usd=1200.0, reason="billing_error", tool_context=APPROVED
    )
    assert result["status"] == "success"
    assert result["approval_mode"] == "human_approved"
    assert get_store().orders["ORD-20002"]["status"] == "refunded"


def test_refund_above_the_eligible_amount_is_refused_with_the_correct_amount():
    result = issue_customer_refund(order_id="ORD-20005", amount_usd=300.0, reason="service_outage")
    assert result["error_code"] == "REFUND_EXCEEDS_ELIGIBLE_AMOUNT"
    assert result["valid_examples"] == [
        {"order_id": "ORD-20005", "amount_usd": 240.0, "reason": "service_outage"}
    ]
    assert get_store().refunds == []


def test_ineligible_refund_is_refused_and_tells_the_model_not_to_shop_for_a_reason():
    result = issue_customer_refund(order_id="ORD-20003", amount_usd=29.0, reason="customer_request")
    assert result["error_code"] == "REFUND_NOT_ELIGIBLE"
    assert "outside_refund_window" in result["message"]
    assert "Do not retry" in result["recovery_hint"]


def test_refund_cannot_be_issued_twice_beyond_the_balance():
    issue_customer_refund(order_id="ORD-20001", amount_usd=180.0, reason="duplicate_charge")
    second = issue_customer_refund(order_id="ORD-20001", amount_usd=1.0, reason="duplicate_charge")
    assert second["error_code"] == "REFUND_NOT_ELIGIBLE"
    assert len(get_store().refunds) == 1


@pytest.mark.parametrize("amount", [0, -5, "not-a-number"])
def test_refund_rejects_invalid_amounts(amount):
    result = issue_customer_refund(order_id="ORD-20001", amount_usd=amount, reason="billing_error")
    assert result["error_code"] == "INVALID_ARGUMENTS"
    assert get_store().refunds == []


def test_account_suspension_changes_status_and_opens_a_case():
    result = suspend_billing_account(
        account_id="ACC-3005",
        reason="chargeback_dispute",
        justification="Open chargeback on ORD-20006 pending billing review.",
    )
    assert result["status"] == "success"
    assert (result["previous_status"], result["new_status"]) == ("active", "suspended")
    assert result["case_id"].startswith("CASE-")
    assert get_store().accounts["ACC-3005"]["status"] == "suspended"


def test_suspending_an_already_suspended_account_is_refused():
    result = suspend_billing_account(
        account_id="ACC-3006",
        reason="payment_delinquency",
        justification="Three consecutive invoices are unpaid on this account.",
    )
    assert result["error_code"] == "ACCOUNT_ALREADY_SUSPENDED"


def test_suspending_an_unknown_account_is_refused():
    result = suspend_billing_account(
        account_id="ACC-9999",
        reason="suspected_fraud",
        justification="Card testing pattern seen across several small orders.",
    )
    assert result["error_code"] == "ACCOUNT_NOT_FOUND"
    assert result["valid_examples"]


def test_suspension_requires_a_real_justification():
    result = suspend_billing_account(
        account_id="ACC-3001", reason="suspected_fraud", justification="x"
    )
    assert result["error_code"] == "INVALID_ARGUMENTS"
    assert get_store().accounts["ACC-3001"]["status"] == "active"


# ------------------------------------------------- confirmation predicate


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (0.01, False),
        (100, False),
        (250, False),
        (250.0, False),
        (250.01, True),
        (400, True),
        ("400", True),
        ("100", False),
        ("not-a-number", True),
        (None, True),
        (float("nan"), True),
        (float("inf"), True),
    ],
)
def test_refund_confirmation_threshold_and_fail_closed_behaviour(amount, expected):
    assert refund_requires_confirmation(amount_usd=amount, order_id="ORD-20001") is expected


def test_refund_confirmation_threshold_is_configurable(monkeypatch):
    from lab_ops_triage_agent.config import get_settings

    monkeypatch.setenv("LAB_OPS_REFUND_CONFIRMATION_THRESHOLD_USD", "50")
    get_settings.cache_clear()
    assert refund_requires_confirmation(amount_usd=60) is True
    assert refund_requires_confirmation(amount_usd=40) is False
