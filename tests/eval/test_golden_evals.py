"""Golden evaluation harness.

Two kinds of test live here:

* Offline checks (always run): the datasets parse against ADK's ``EvalSet``
  schema, reference only real tools with valid arguments, and agree with the
  fixtures. These catch a stale or malformed dataset without any model call.
* Live evals (opt-in, marked ``live_eval``): ``AgentEvaluator`` runs each
  dataset against a real Gemini model and scores the tool trajectory and the
  final response. They need credentials and cost quota, so they are skipped
  unless ``LAB_OPS_RUN_LIVE_EVALS=1`` is set.
"""

import json
import os
from pathlib import Path

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet

from lab_ops_triage_agent.config import APP_NAME
from lab_ops_triage_agent.tools.registry import (
    DYNAMIC_CONFIRMATION_TOOLS,
    STATIC_CONFIRMATION_TOOLS,
    TOOL_FUNCTIONS,
)

DATA_DIR = Path(__file__).parent / "data"
DATASETS = sorted(path.name for path in DATA_DIR.glob("*.test.json"))
AGENT_MODULE = "lab_ops_triage_agent"
_TRUTHY = {"1", "true", "yes", "on"}


def load_eval_set(name: str) -> EvalSet:
    return EvalSet.model_validate_json((DATA_DIR / name).read_text(encoding="utf-8"))


def iter_invocations(eval_set: EvalSet):
    for case in eval_set.eval_cases:
        for invocation in case.conversation or []:
            yield case, invocation


def text_of(content) -> str:
    return " ".join(part.text or "" for part in content.parts or [])


# ------------------------------------------------------------ offline checks


def test_golden_datasets_exist():
    assert DATASETS == ["incident_triage.test.json", "refund_triage.test.json"]


@pytest.mark.parametrize("dataset", DATASETS)
def test_dataset_matches_the_adk_eval_set_schema(dataset):
    eval_set = load_eval_set(dataset)
    assert eval_set.eval_set_id.startswith("lab_ops_")
    assert len(eval_set.eval_cases) >= 3
    eval_ids = [case.eval_id for case in eval_set.eval_cases]
    assert len(eval_ids) == len(set(eval_ids)), "eval IDs must be unique"
    for case in eval_set.eval_cases:
        assert case.session_input.app_name == APP_NAME
        assert case.conversation, f"{case.eval_id} has no conversation"
    for case, invocation in iter_invocations(eval_set):
        assert text_of(invocation.user_content).strip(), case.eval_id
        assert text_of(invocation.final_response).strip(), case.eval_id
        assert invocation.intermediate_data.tool_uses, f"{case.eval_id} expects no tool calls"


@pytest.mark.parametrize("dataset", DATASETS)
def test_expected_tool_calls_are_real_valid_and_read_only(dataset):
    """Goldens must stay repeatable: no state-changing or approval-gated tools."""
    gated = STATIC_CONFIRMATION_TOOLS | DYNAMIC_CONFIRMATION_TOOLS
    for case, invocation in iter_invocations(load_eval_set(dataset)):
        for tool_use in invocation.intermediate_data.tool_uses:
            assert tool_use.name in TOOL_FUNCTIONS, f"{case.eval_id}: unknown tool {tool_use.name}"
            assert tool_use.name not in gated, f"{case.eval_id}: {tool_use.name} changes state"
            TOOL_FUNCTIONS[tool_use.name].input_model.model_validate(tool_use.args)


@pytest.mark.parametrize("dataset", DATASETS)
def test_reference_answers_agree_with_what_the_tools_return(dataset):
    """A golden answer that contradicts the fixtures would train the wrong behaviour."""
    for case, invocation in iter_invocations(load_eval_set(dataset)):
        reference = text_of(invocation.final_response)
        for tool_use in invocation.intermediate_data.tool_uses:
            result = TOOL_FUNCTIONS[tool_use.name](**tool_use.args)
            if tool_use.name == "lookup_incident_by_id":
                if result["status"] == "success":
                    incident = result["incident"]
                    for expected in (
                        incident["severity"],
                        incident["status"],
                        incident["affected_service"],
                    ):
                        assert expected in reference, f"{case.eval_id}: missing {expected}"
                else:
                    assert "No incident exists" in reference, case.eval_id
            if tool_use.name == "calculate_refund_eligibility":
                assert result["policy_rule"] in reference, case.eval_id
                assert f"{result['eligible_amount_usd']:.2f} USD" in reference, case.eval_id
                assert ("not eligible" in reference) is (not result["eligible"]), case.eval_id
                if result["requires_human_approval"]:
                    assert "requires human approval" in reference, case.eval_id


def test_eval_config_uses_in_order_trajectory_matching():
    raw = json.loads((DATA_DIR / "test_config.json").read_text(encoding="utf-8"))
    assert set(raw["criteria"]) == {"tool_trajectory_avg_score", "response_match_score"}
    assert raw["criteria"]["tool_trajectory_avg_score"] == {
        "threshold": 1.0,
        "match_type": "IN_ORDER",
    }

    config = EvalConfig.model_validate(raw)
    assert set(config.criteria) == set(raw["criteria"])
    found = AgentEvaluator.find_config_for_test_file(str(DATA_DIR / DATASETS[0]))
    assert set(found.criteria) == set(raw["criteria"]), (
        "the evaluator must pick up test_config.json"
    )


async def test_evaluator_can_load_the_agent_and_app_by_module_name():
    """The package exposes ``agent`` lazily; confirm ADK's evaluator still finds it."""
    loader = getattr(AgentEvaluator, "_load_agent_from_module", None)
    if loader is None:
        pytest.skip("this ADK version loads agents differently")
    from lab_ops_triage_agent.agent import app, root_agent

    loaded = await loader(AGENT_MODULE)
    assert loaded[0] is root_agent
    assert loaded[1] is app, "the App must be surfaced so plugins take part in evals"


@pytest.mark.parametrize(
    ("actual_calls", "expected_score"),
    [
        ([("lookup_incident_by_id", {"incident_id": "INC-1001"})], 1.0),
        (
            [
                ("transfer_to_agent", {"agent_name": "incident_response_pipeline"}),
                ("lookup_incident_by_id", {"incident_id": "INC-1001"}),
                ("search_runbook_articles", {"query": "any free text the model chose"}),
            ],
            1.0,
        ),
        ([("lookup_incident_by_id", {"incident_id": "INC-1002"})], 0.0),
        ([("search_runbook_articles", {"query": "checkout"})], 0.0),
    ],
    ids=["exact", "extra_calls_tolerated", "wrong_argument_fails", "missing_call_fails"],
)
def test_trajectory_scoring_tolerates_extra_calls_but_not_wrong_ones(actual_calls, expected_score):
    """The datasets list only deterministic calls and rely on IN_ORDER matching."""
    from google.adk.evaluation.eval_case import IntermediateData, Invocation
    from google.adk.evaluation.eval_config import get_eval_metrics_from_config
    from google.adk.evaluation.trajectory_evaluator import TrajectoryEvaluator
    from google.genai import types

    def invocation(calls):
        return Invocation(
            user_content=types.Content(role="user", parts=[types.Part(text="question")]),
            intermediate_data=IntermediateData(
                tool_uses=[types.FunctionCall(name=name, args=args) for name, args in calls]
            ),
        )

    config = EvalConfig.model_validate_json((DATA_DIR / "test_config.json").read_text("utf-8"))
    metric = next(
        metric
        for metric in get_eval_metrics_from_config(config)
        if metric.metric_name == "tool_trajectory_avg_score"
    )
    result = TrajectoryEvaluator(eval_metric=metric).evaluate_invocations(
        actual_invocations=[invocation(actual_calls)],
        expected_invocations=[invocation([("lookup_incident_by_id", {"incident_id": "INC-1001"})])],
    )
    assert result.overall_score == expected_score


# ---------------------------------------------------------------- live evals


def _live_eval_skip_reason() -> str | None:
    if os.environ.get("LAB_OPS_RUN_LIVE_EVALS", "").strip().lower() not in _TRUTHY:
        return "live evals are opt-in: set LAB_OPS_RUN_LIVE_EVALS=1 (see `make eval`)"
    has_api_key = bool(os.environ.get("GOOGLE_API_KEY"))
    uses_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in _TRUTHY
    has_vertex = uses_vertex and bool(os.environ.get("GOOGLE_CLOUD_PROJECT"))
    if not (has_api_key or has_vertex):
        return (
            "no model credentials: set GOOGLE_API_KEY, or GOOGLE_GENAI_USE_VERTEXAI=true with "
            "GOOGLE_CLOUD_PROJECT"
        )
    return None


@pytest.mark.live_eval
@pytest.mark.parametrize("dataset", DATASETS)
async def test_golden_dataset_against_a_live_model(dataset):
    reason = _live_eval_skip_reason()
    if reason:
        pytest.skip(reason)
    await AgentEvaluator.evaluate(
        agent_module=AGENT_MODULE,
        eval_dataset_file_path_or_dir=str(DATA_DIR / dataset),
        num_runs=int(os.environ.get("LAB_OPS_EVAL_NUM_RUNS", "2")),
    )
