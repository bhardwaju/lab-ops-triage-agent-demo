"""Agent tree: a coordinator, a three-stage incident pipeline and a refund specialist.

Model routing:

* Fast model (``gemini-2.5-flash`` by default): routing, triage, execution
  and refunds, where latency and cost matter more than depth.
* Reasoning model (``gemini-2.5-pro`` by default): root-cause planning only.
"""

import warnings

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import load_memory
from google.genai import types

from lab_ops_triage_agent.agents.prompts import (
    COORDINATOR,
    INCIDENT_EXECUTOR,
    INCIDENT_TRIAGE,
    ROOT_CAUSE_PLANNER,
    refund_specialist_constitution,
)
from lab_ops_triage_agent.config import Settings, get_settings
from lab_ops_triage_agent.tools.registry import (
    calculate_refund_eligibility_tool,
    create_critical_incident_tool,
    escalate_incident_to_oncall_tool,
    issue_customer_refund_tool,
    lookup_customer_order_tool,
    lookup_incident_by_id_tool,
    search_runbook_articles_tool,
    suspend_billing_account_tool,
)

ModelRef = str | BaseLlm

COORDINATOR_NAME = "lab_ops_coordinator"
PIPELINE_NAME = "incident_response_pipeline"
TRIAGE_NAME = "incident_triage_agent"
PLANNER_NAME = "root_cause_planner_agent"
EXECUTOR_NAME = "incident_executor_agent"
REFUND_NAME = "refund_specialist"

TRIAGE_OUTPUT_KEY = "triage_report"
PLAN_OUTPUT_KEY = "remediation_plan"

_PRECISE = types.GenerateContentConfig(temperature=0.1)
_DELIBERATE = types.GenerateContentConfig(temperature=0.2)


def build_incident_pipeline(fast_model: ModelRef, reasoning_model: ModelRef) -> SequentialAgent:
    """Build the triage, planner and executor pipeline.

    Each stage writes its output to session state so the next stage can read
    it. Stages cannot transfer control, so the pipeline always runs in order.

    Args:
        fast_model: Model for the triage and executor stages.
        reasoning_model: Model for the root-cause planner stage.

    Returns:
        The three-stage sequential agent.
    """
    triage = LlmAgent(
        name=TRIAGE_NAME,
        model=fast_model,
        description="Stage 1: gathers incident facts and runbooks and classifies severity.",
        instruction=INCIDENT_TRIAGE.render(),
        tools=[lookup_incident_by_id_tool, search_runbook_articles_tool],
        output_key=TRIAGE_OUTPUT_KEY,
        generate_content_config=_PRECISE,
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )
    planner = LlmAgent(
        name=PLANNER_NAME,
        model=reasoning_model,
        description="Stage 2: reasons from triage evidence to root cause and a remediation plan.",
        instruction=ROOT_CAUSE_PLANNER.render(),
        tools=[search_runbook_articles_tool],
        output_key=PLAN_OUTPUT_KEY,
        generate_content_config=_DELIBERATE,
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )
    executor = LlmAgent(
        name=EXECUTOR_NAME,
        model=fast_model,
        description="Stage 3: performs the approved desk action and reports to the user.",
        instruction=INCIDENT_EXECUTOR.render(),
        tools=[
            lookup_incident_by_id_tool,
            create_critical_incident_tool,
            escalate_incident_to_oncall_tool,
        ],
        generate_content_config=_PRECISE,
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )
    with warnings.catch_warnings():
        # ADK 2.x deprecates SequentialAgent in favour of Workflow, but states
        # that Workflow "cannot yet be used as an LlmAgent sub-agent". The
        # coordinator needs exactly that, so SequentialAgent is still correct.
        warnings.filterwarnings(
            "ignore", message="SequentialAgent is deprecated", category=DeprecationWarning
        )
        return SequentialAgent(
            name=PIPELINE_NAME,
            description=(
                "Handles IT incidents end to end: triage, root-cause planning, then an "
                "approved desk action. Use for outages, degradations, error reports, incident "
                "IDs and requests to create or escalate an incident."
            ),
            sub_agents=[triage, planner, executor],
        )


def build_refund_specialist(fast_model: ModelRef, approval_threshold_usd: float) -> LlmAgent:
    """Build the refund specialist agent.

    Args:
        fast_model: Model for the specialist.
        approval_threshold_usd: Refund amount above which human approval is required.

    Returns:
        The refund specialist agent.
    """
    return LlmAgent(
        name=REFUND_NAME,
        model=fast_model,
        description=(
            "Handles refunds and billing under policy: order lookup, eligibility, refunds and "
            "account suspension. Use for charges, refunds, order IDs and account IDs."
        ),
        instruction=refund_specialist_constitution(approval_threshold_usd).render(),
        tools=[
            lookup_customer_order_tool,
            calculate_refund_eligibility_tool,
            issue_customer_refund_tool,
            suspend_billing_account_tool,
        ],
        generate_content_config=_PRECISE,
    )


def build_root_agent(
    settings: Settings | None = None,
    *,
    fast_model: ModelRef | None = None,
    reasoning_model: ModelRef | None = None,
) -> LlmAgent:
    """Build the full agent tree rooted at the coordinator.

    Args:
        settings: Settings to use. Defaults to the process-wide settings.
        fast_model: Overrides the fast model, for example with a scripted
            model in offline tests.
        reasoning_model: Overrides the reasoning model.

    Returns:
        The coordinator agent with the incident pipeline and refund specialist
        as sub-agents and ``load_memory`` as its only tool.
    """
    resolved = settings or get_settings()
    fast = fast_model if fast_model is not None else resolved.fast_model
    reasoning = reasoning_model if reasoning_model is not None else resolved.reasoning_model
    return LlmAgent(
        name=COORDINATOR_NAME,
        model=fast,
        description="Front door of the Lab Ops desk. Routes requests to the right specialist.",
        instruction=COORDINATOR.render(),
        tools=[load_memory],
        sub_agents=[
            build_incident_pipeline(fast, reasoning),
            build_refund_specialist(fast, resolved.refund_confirmation_threshold_usd),
        ],
        generate_content_config=_PRECISE,
    )
