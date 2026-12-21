"""Tool and interface design: names, docstrings, schemas and guided errors."""

import inspect
import re
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from lab_ops_triage_agent.tools import schemas
from lab_ops_triage_agent.tools.errors import CONTEXT_PARAM, ToolFailure, guided_tool
from lab_ops_triage_agent.tools.registry import ALL_TOOLS, TOOL_FUNCTIONS
from lab_ops_triage_agent.tools.schemas import StrictModel, ToolError

EXPECTED_TOOL_NAMES = {
    "lookup_incident_by_id",
    "search_runbook_articles",
    "create_critical_incident",
    "escalate_incident_to_oncall",
    "lookup_customer_order",
    "calculate_refund_eligibility",
    "issue_customer_refund",
    "suspend_billing_account",
}
LEADING_VERBS = {"lookup", "search", "create", "escalate", "calculate", "issue", "suspend"}
ERROR_KEYS = {"status", "error_code", "message", "recovery_hint", "valid_examples"}

ALL_SCHEMA_MODELS = [
    model
    for _, model in inspect.getmembers(schemas, inspect.isclass)
    if issubclass(model, BaseModel) and model.__module__ == schemas.__name__
]


def model_facing_parameters(func: Any) -> dict[str, inspect.Parameter]:
    return {
        name: parameter
        for name, parameter in inspect.signature(func).parameters.items()
        if name != CONTEXT_PARAM
    }


def assert_guided_error(payload: dict[str, Any], error_code: str) -> None:
    assert set(payload) == ERROR_KEYS
    assert payload["status"] == "error"
    assert payload["error_code"] == error_code
    assert payload["message"]
    assert payload["recovery_hint"]
    assert isinstance(payload["valid_examples"], list)
    ToolError.model_validate(payload)


def test_tool_names_are_the_specified_verb_first_names():
    assert set(ALL_TOOLS) == EXPECTED_TOOL_NAMES
    assert set(TOOL_FUNCTIONS) == EXPECTED_TOOL_NAMES
    for name, tool in ALL_TOOLS.items():
        assert tool.name == name
        assert name.split("_")[0] in LEADING_VERBS
        assert len(name.split("_")) >= 3, "names must be specific, not just verb_noun"


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOL_NAMES))
def test_docstrings_are_google_style_and_document_every_parameter(name):
    doc = inspect.getdoc(TOOL_FUNCTIONS[name])
    assert doc, "tool must have a docstring"
    summary = doc.splitlines()[0]
    assert summary.endswith(".")
    assert "\nArgs:\n" in doc
    assert "\nReturns:\n" in doc
    args_section = doc.split("\nArgs:\n", 1)[1].split("\nReturns:\n", 1)[0]
    for parameter in inspect.signature(TOOL_FUNCTIONS[name]).parameters:
        assert re.search(rf"^\s+{parameter}: \S", args_section, re.MULTILINE), parameter
    returns_section = doc.split("\nReturns:\n", 1)[1]
    for key in ("error_code", "recovery_hint", "valid_examples"):
        assert key in returns_section, f"Returns must describe the {key} error field"


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOL_NAMES))
def test_function_tool_exposes_full_schema_and_docstring_through_the_decorator(name):
    """functools.wraps must keep the signature visible to ADK's FunctionTool."""
    func = TOOL_FUNCTIONS[name]
    assert func.__name__ == name
    assert hasattr(func, "__wrapped__"), "decorator must use functools.wraps"
    assert func.__doc__ == func.__wrapped__.__doc__

    declaration = ALL_TOOLS[name]._get_declaration()
    assert declaration.name == name
    assert declaration.description == inspect.getdoc(func)

    if declaration.parameters_json_schema is not None:
        schema = declaration.parameters_json_schema
        properties, required = schema["properties"], set(schema.get("required", []))
    else:
        properties = declaration.parameters.properties
        required = set(declaration.parameters.required or [])

    expected = model_facing_parameters(func)
    assert set(properties) == set(expected), "schema must list every model-facing parameter"
    assert CONTEXT_PARAM not in properties, "the injected context must be hidden from the model"
    assert required == {
        name for name, parameter in expected.items() if parameter.default is inspect.Parameter.empty
    }
    for parameter_name, parameter in expected.items():
        assert parameter.annotation is not inspect.Parameter.empty, parameter_name


def test_literal_parameters_are_exposed_as_enums():
    schema = ALL_TOOLS["create_critical_incident"]._get_declaration().parameters_json_schema
    if schema is None:
        pytest.skip("this ADK version does not emit JSON schema declarations")
    assert schema["properties"]["severity"]["enum"] == ["SEV1", "SEV2"]
    assert "checkout-api" in schema["properties"]["affected_service"]["enum"]
    refund = ALL_TOOLS["issue_customer_refund"]._get_declaration().parameters_json_schema
    assert refund["properties"]["amount_usd"]["type"] == "number"
    assert set(refund["properties"]["reason"]["enum"]) == {
        "service_outage",
        "duplicate_charge",
        "billing_error",
        "customer_request",
    }


@pytest.mark.parametrize("model", ALL_SCHEMA_MODELS, ids=lambda model: model.__name__)
def test_every_schema_forbids_unknown_fields(model):
    assert issubclass(model, StrictModel)
    assert model.model_config["extra"] == "forbid"


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOL_NAMES))
def test_input_models_mirror_signatures_and_reject_extra_fields(name):
    func = TOOL_FUNCTIONS[name]
    assert set(func.input_model.model_fields) == set(model_facing_parameters(func))
    example = dict(func.examples[0])
    func.input_model.model_validate(example)
    with pytest.raises(ValidationError):
        func.input_model.model_validate({**example, "unexpected_field": 1})


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOL_NAMES))
def test_documented_examples_are_valid_arguments(name):
    func = TOOL_FUNCTIONS[name]
    assert func.examples, "every tool must ship at least one valid example"
    for example in func.examples:
        func.input_model.model_validate(example)


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOL_NAMES))
def test_unknown_argument_returns_guided_error_instead_of_raising(name):
    payload = TOOL_FUNCTIONS[name](**dict(TOOL_FUNCTIONS[name].examples[0]), not_a_parameter=1)
    assert_guided_error(payload, "INVALID_ARGUMENTS")
    assert payload["valid_examples"] == [dict(e) for e in TOOL_FUNCTIONS[name].examples]


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOL_NAMES))
def test_missing_arguments_return_guided_error_instead_of_raising(name):
    assert_guided_error(TOOL_FUNCTIONS[name](), "INVALID_ARGUMENTS")


def test_invalid_argument_message_names_the_field_but_not_the_rejected_value():
    payload = TOOL_FUNCTIONS["lookup_incident_by_id"](incident_id="totally-wrong-value-123")
    assert_guided_error(payload, "INVALID_ARGUMENTS")
    assert "incident_id" in payload["message"]
    assert "totally-wrong-value-123" not in payload["message"]


def test_identifiers_are_normalised_before_validation():
    payload = TOOL_FUNCTIONS["lookup_incident_by_id"](incident_id="  inc-1001 ")
    assert payload["status"] == "success"
    assert payload["incident"]["incident_id"] == "INC-1001"


def _make_tool(body):
    class Input(StrictModel):
        value: int

    class Output(StrictModel):
        status: str = "success"
        doubled: int

    @guided_tool(input_model=Input, output_model=Output, examples=[{"value": 2}])
    def double_value(value: int) -> dict[str, Any]:
        """Double a value.

        Args:
            value: Number to double.

        Returns:
            The doubled value.
        """
        return body(value)

    return double_value


def test_unexpected_exception_becomes_internal_error_and_is_not_leaked():
    def explode(_value):
        raise RuntimeError("database password is hunter2")

    payload = _make_tool(explode)(value=2)
    assert_guided_error(payload, "INTERNAL_TOOL_ERROR")
    assert "hunter2" not in str(payload)


def test_tool_failure_becomes_guided_error_with_default_examples():
    def fail(_value):
        raise ToolFailure(error_code="VALUE_REJECTED", message="No.", recovery_hint="Try 2.")

    payload = _make_tool(fail)(value=3)
    assert_guided_error(payload, "VALUE_REJECTED")
    assert payload["valid_examples"] == [{"value": 2}]


def test_result_violating_output_schema_becomes_internal_error():
    payload = _make_tool(lambda value: {"status": "success", "doubled": value * 2, "extra": 1})(
        value=2
    )
    assert_guided_error(payload, "INTERNAL_TOOL_ERROR")


def test_successful_result_is_validated_and_returned():
    assert _make_tool(lambda value: {"doubled": value * 2})(value=4) == {
        "status": "success",
        "doubled": 8,
    }


def test_decorator_rejects_a_signature_that_does_not_match_its_input_model():
    class Input(StrictModel):
        value: int

    with pytest.raises(TypeError, match="do not match"):

        @guided_tool(input_model=Input, output_model=Input, examples=[])
        def mismatched(other: int) -> dict[str, Any]:
            return {"value": other}
