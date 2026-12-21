"""Orchestration: agent tree, model routing, constitutions and app configs."""

import re

import pytest
from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.tools.load_memory_tool import LoadMemoryTool

from lab_ops_triage_agent.agent import app, build_app, build_plugins, root_agent
from lab_ops_triage_agent.agents import (
    COORDINATOR_NAME,
    EXECUTOR_NAME,
    PIPELINE_NAME,
    PLANNER_NAME,
    REFUND_NAME,
    TRIAGE_NAME,
    build_root_agent,
)
from lab_ops_triage_agent.agents.prompts import SECTION_HEADERS
from lab_ops_triage_agent.config import APP_NAME, Settings
from lab_ops_triage_agent.policy import TOOL_ALLOWLIST
from lab_ops_triage_agent.tools.registry import (
    ALL_TOOLS,
    DYNAMIC_CONFIRMATION_TOOLS,
    STATIC_CONFIRMATION_TOOLS,
    refund_requires_confirmation,
)


def llm_agents(agent) -> dict[str, LlmAgent]:
    found = {agent.name: agent} if isinstance(agent, LlmAgent) else {}
    for sub_agent in agent.sub_agents:
        found.update(llm_agents(sub_agent))
    return found


AGENTS = llm_agents(root_agent)


def desk_tool_names(agent: LlmAgent) -> set[str]:
    return {tool.name for tool in agent.tools if getattr(tool, "name", None) in ALL_TOOLS}


def test_tree_is_coordinator_with_pipeline_and_refund_specialist():
    assert isinstance(root_agent, LlmAgent)
    assert root_agent.name == COORDINATOR_NAME
    assert [sub.name for sub in root_agent.sub_agents] == [PIPELINE_NAME, REFUND_NAME]

    pipeline = root_agent.sub_agents[0]
    assert isinstance(pipeline, SequentialAgent)
    assert [stage.name for stage in pipeline.sub_agents] == [
        TRIAGE_NAME,
        PLANNER_NAME,
        EXECUTOR_NAME,
    ]
    assert all(isinstance(stage, LlmAgent) for stage in pipeline.sub_agents)
    assert isinstance(root_agent.sub_agents[1], LlmAgent)
    assert pipeline.description and root_agent.sub_agents[1].description


def test_model_routing_uses_the_reasoning_model_only_for_root_cause_planning():
    assert {name: agent.model for name, agent in AGENTS.items()} == {
        COORDINATOR_NAME: "gemini-2.5-flash",
        TRIAGE_NAME: "gemini-2.5-flash",
        PLANNER_NAME: "gemini-2.5-pro",
        EXECUTOR_NAME: "gemini-2.5-flash",
        REFUND_NAME: "gemini-2.5-flash",
    }


def test_model_routing_is_configurable():
    custom = llm_agents(build_root_agent(Settings(fast_model="fast-x", reasoning_model="deep-y")))
    assert custom[PLANNER_NAME].model == "deep-y"
    assert {custom[name].model for name in custom if name != PLANNER_NAME} == {"fast-x"}


@pytest.mark.parametrize("name", sorted(AGENTS))
def test_every_agent_has_a_four_part_constitution_in_order(name):
    instruction = AGENTS[name].instruction
    positions = [instruction.index(header) for header in SECTION_HEADERS]
    assert positions == sorted(positions)
    for header in SECTION_HEADERS:
        assert instruction.count(header) == 1
        body = instruction.split(header, 1)[1].split("\n## ", 1)[0].strip()
        assert len(body) > 40, f"{header} is empty for {name}"


@pytest.mark.parametrize("name", sorted(AGENTS))
def test_instructions_only_contain_the_intended_state_placeholders(name):
    placeholders = set(re.findall(r"\{[^{}]*\}", AGENTS[name].instruction))
    allowed = {
        PLANNER_NAME: {"{triage_report?}"},
        EXECUTOR_NAME: {"{triage_report?}", "{remediation_plan?}"},
    }.get(name, set())
    assert placeholders == allowed


def test_pipeline_stages_hand_off_through_state_and_cannot_transfer():
    assert AGENTS[TRIAGE_NAME].output_key == "triage_report"
    assert AGENTS[PLANNER_NAME].output_key == "remediation_plan"
    for name in (TRIAGE_NAME, PLANNER_NAME, EXECUTOR_NAME):
        assert AGENTS[name].disallow_transfer_to_parent is True
        assert AGENTS[name].disallow_transfer_to_peers is True


def test_coordinator_reads_memory_and_has_no_desk_tools():
    tools = root_agent.tools
    assert any(isinstance(tool, LoadMemoryTool) for tool in tools)
    assert desk_tool_names(root_agent) == set()


def test_agent_tools_match_the_least_privilege_allowlist():
    for name, agent in AGENTS.items():
        expected = {tool for tool, agents in TOOL_ALLOWLIST.items() if name in agents}
        assert desk_tool_names(agent) == expected, name
    assert set(TOOL_ALLOWLIST) == set(ALL_TOOLS)


def test_only_the_executor_and_refund_specialist_hold_state_changing_tools():
    changing = STATIC_CONFIRMATION_TOOLS | DYNAMIC_CONFIRMATION_TOOLS
    holders = {name for name, agent in AGENTS.items() if desk_tool_names(agent) & changing}
    assert holders == {EXECUTOR_NAME, REFUND_NAME}


def test_confirmation_policy_static_dynamic_and_none():
    for name in STATIC_CONFIRMATION_TOOLS:
        assert ALL_TOOLS[name]._require_confirmation is True, name
    assert ALL_TOOLS["issue_customer_refund"]._require_confirmation is refund_requires_confirmation
    read_only = set(ALL_TOOLS) - STATIC_CONFIRMATION_TOOLS - DYNAMIC_CONFIRMATION_TOOLS
    assert read_only == {
        "lookup_incident_by_id",
        "search_runbook_articles",
        "lookup_customer_order",
        "calculate_refund_eligibility",
    }
    for name in read_only:
        assert ALL_TOOLS[name]._require_confirmation is False, name


def test_refund_prompt_states_the_configured_threshold():
    custom = llm_agents(build_root_agent(Settings(refund_confirmation_threshold_usd=75)))
    assert "75.00 USD" in custom[REFUND_NAME].instruction
    assert "250.00 USD" in AGENTS[REFUND_NAME].instruction


def test_app_enables_compaction_caching_and_resumability():
    assert app.name == APP_NAME
    assert app.root_agent is root_agent
    assert app.resumability_config.is_resumable is True

    compaction = app.events_compaction_config
    assert isinstance(compaction.summarizer, LlmEventSummarizer)
    assert (compaction.compaction_interval, compaction.overlap_size) == (5, 1)
    assert (compaction.token_threshold, compaction.event_retention_size) == (60_000, 12)

    cache = app.context_cache_config
    assert (cache.min_tokens, cache.ttl_seconds, cache.cache_intervals) == (4096, 1800, 10)


def test_plugins_are_registered_in_the_required_order():
    assert [plugin.name for plugin in app.plugins] == [
        "lab_ops_telemetry",
        "lab_ops_guardrails",
        "lab_ops_audit",
        "lab_ops_context_window",
        "lab_ops_memory_consolidation",
    ]


def test_model_armor_is_only_wired_when_a_template_is_configured():
    default_guardrails = build_plugins(Settings())[1]
    assert default_guardrails._model_armor is None
    template = "projects/demo-project/locations/us-central1/templates/demo-template"
    configured = build_plugins(Settings(model_armor_template=template))[1]
    assert configured._model_armor is not None


def test_build_app_accepts_model_overrides_for_offline_runs():
    from tests.helpers import ScriptedLlm

    fast, deep = ScriptedLlm(model="scripted-fast"), ScriptedLlm(model="scripted-deep")
    custom = llm_agents(build_app(fast_model=fast, reasoning_model=deep).root_agent)
    assert custom[PLANNER_NAME].model is deep
    assert custom[COORDINATOR_NAME].model is fast
