"""Context and memory: compaction, persistent sessions and async consolidation."""

import asyncio

import pytest
from google.adk.events import Event
from google.adk.memory import InMemoryMemoryService
from google.adk.models.llm_request import LlmRequest
from google.adk.sessions import DatabaseSessionService, InMemorySessionService, Session
from google.genai import types

from lab_ops_triage_agent.config import APP_NAME, Settings
from lab_ops_triage_agent.context import memory as memory_module
from lab_ops_triage_agent.context import sessions as sessions_module
from lab_ops_triage_agent.context.compaction import (
    TRIM_NOTICE,
    ContextWindowPlugin,
    compact_contents_to_token_window,
    estimate_content_tokens,
    estimate_tokens,
)
from lab_ops_triage_agent.context.memory import (
    MemoryConfigurationError,
    MemoryConsolidationPlugin,
    build_memory_service,
    consolidate_session_memory,
    redact_session_for_memory,
)
from lab_ops_triage_agent.context.sessions import (
    SessionConfigurationError,
    build_postgres_url,
    build_session_service,
)
from lab_ops_triage_agent.observability.redaction import SENSITIVE_VALUE_PLACEHOLDER, PiiRedactor
from lab_ops_triage_agent.observability.tracing import traced_span
from tests.helpers import fake_callback_context

EMAIL = "jane.doe@example.com"
PHONE = "+1 415-555-0134"


def user(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])


def model(text: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=text)])


def tool_call(name: str) -> types.Content:
    part = types.Part(function_call=types.FunctionCall(name=name, args={"order_id": "ORD-20001"}))
    return types.Content(role="model", parts=[part])


def tool_result(name: str, size: int = 10) -> types.Content:
    response = types.FunctionResponse(name=name, response={"status": "success", "data": "x" * size})
    return types.Content(role="user", parts=[types.Part(function_response=response)])


def texts(contents) -> list[str]:
    return [
        "+".join(
            part.text
            or (part.function_call and f"call:{part.function_call.name}")
            or (part.function_response and f"result:{part.function_response.name}")
            for part in content.parts
        )
        for content in contents
    ]


# ----------------------------------------------------- token-window helper


def test_token_estimates():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_content_tokens(user("a" * 40)) == 10
    assert estimate_content_tokens(tool_result("lookup", size=400)) > 100
    blob = types.Content(
        role="user", parts=[types.Part(inline_data=types.Blob(data=b"x", mime_type="image/png"))]
    )
    assert estimate_content_tokens(blob) == 258


def test_contents_within_budget_are_returned_unchanged():
    contents = [user("hello"), model("hi")]
    result = compact_contents_to_token_window(contents, max_tokens=1000)
    assert not result.trimmed
    assert result.contents == contents
    assert result.tokens_before == result.tokens_after


def test_oldest_turns_are_dropped_and_a_notice_is_added():
    contents = [
        user("first question " + "a" * 400),
        model("first answer " + "b" * 400),
        user("second question " + "c" * 400),
        model("second answer " + "d" * 400),
        user("third question"),
        model("third answer"),
    ]
    result = compact_contents_to_token_window(contents, max_tokens=250)

    assert result.trimmed and result.dropped_turns == 1
    assert result.tokens_after < result.tokens_before
    kept = texts(result.contents)
    assert not any("first" in text for text in kept)
    assert kept[0].startswith(TRIM_NOTICE + "+second question")
    assert kept[-2:] == ["third question", "third answer"]
    assert result.contents[0].role == "user"


def test_a_function_call_is_never_separated_from_its_response():
    contents = [
        user("old question " + "a" * 800),
        tool_call("lookup_customer_order"),
        tool_result("lookup_customer_order", size=800),
        model("old answer"),
        user("new question"),
        tool_call("calculate_refund_eligibility"),
        tool_result("calculate_refund_eligibility"),
        model("new answer"),
    ]
    result = compact_contents_to_token_window(contents, max_tokens=120)
    kept = texts(result.contents)
    assert kept == [
        f"{TRIM_NOTICE}+new question",
        "call:calculate_refund_eligibility",
        "result:calculate_refund_eligibility",
        "new answer",
    ]


def test_the_latest_turn_is_kept_even_when_it_alone_exceeds_the_budget():
    contents = [user("old"), model("old answer"), user("huge " + "z" * 4000), model("answer")]
    result = compact_contents_to_token_window(contents, max_tokens=10)
    assert result.dropped_turns == 1
    assert texts(result.contents)[-1] == "answer"
    assert "huge" in texts(result.contents)[0]


def test_a_single_oversized_turn_cannot_be_trimmed():
    contents = [user("only " + "z" * 4000), model("answer")]
    result = compact_contents_to_token_window(contents, max_tokens=10)
    assert not result.trimmed and result.contents == contents


def test_compaction_does_not_mutate_its_input():
    first = user("first " + "a" * 400)
    latest = user("latest")
    contents = [first, model("b" * 400), latest, model("done")]
    compact_contents_to_token_window(contents, max_tokens=20)
    assert len(contents) == 4
    assert [part.text for part in latest.parts] == ["latest"]


async def test_context_window_plugin_trims_the_request_and_logs(log_events):
    plugin = ContextWindowPlugin(max_tokens=50)
    request = LlmRequest(
        contents=[user("old " + "a" * 800), model("old answer"), user("new question"), model("ok")]
    )
    result = await plugin.before_model_callback(
        callback_context=fake_callback_context(), llm_request=request
    )
    assert result is None, "the plugin edits the request; it never replaces the model call"
    assert texts(request.contents) == [f"{TRIM_NOTICE}+new question", "ok"]
    (event,) = log_events
    assert event["event"] == "context_window_trimmed"
    assert event["dropped_turns"] == 1 and event["max_tokens"] == 50


async def test_context_window_plugin_leaves_small_requests_alone(log_events):
    plugin = ContextWindowPlugin(max_tokens=10_000)
    contents = [user("hello"), model("hi")]
    request = LlmRequest(contents=list(contents))
    await plugin.before_model_callback(
        callback_context=fake_callback_context(), llm_request=request
    )
    assert request.contents == contents and log_events == []


# ------------------------------------------------------ persistent sessions


async def test_sqlite_sessions_persist_across_service_instances(tmp_path):
    db_path = tmp_path / "nested" / "sessions.db"
    settings = Settings(session_backend="sqlite", session_db_url=f"sqlite+aiosqlite:///{db_path}")

    first = build_session_service(settings)
    assert isinstance(first, DatabaseSessionService)
    assert db_path.parent.is_dir(), "the database directory must be created on demand"
    created = await first.create_session(
        app_name=APP_NAME, user_id="u1", session_id="s1", state={"triage_report": "SEV2"}
    )
    await first.append_event(
        created, Event(author="user", invocation_id="inv-1", content=user("What is INC-1001?"))
    )

    # A second service instance stands in for a new process after a restart.
    second = build_session_service(settings)
    restored = await second.get_session(app_name=APP_NAME, user_id="u1", session_id="s1")
    assert restored is not None
    assert restored.state["triage_report"] == "SEV2"
    assert [event.content.parts[0].text for event in restored.events] == ["What is INC-1001?"]
    assert db_path.is_file()


def test_default_backend_is_persistent_sqlite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    service = build_session_service(Settings())
    assert isinstance(service, DatabaseSessionService)
    assert (tmp_path / ".data").is_dir()


def test_memory_backend_is_available_for_throwaway_runs():
    assert isinstance(
        build_session_service(Settings(session_backend="memory")), InMemorySessionService
    )


def test_postgres_url_encodes_the_password_and_uses_asyncpg():
    settings = Settings(db_host="10.1.2.3", db_port=5433, db_name="ops", db_user="agent")
    url = build_postgres_url(settings, "p@ss/w:rd")
    assert url == "postgresql+asyncpg://agent:p%40ss%2Fw%3Ard@10.1.2.3:5433/ops"


def test_postgres_backend_resolves_the_password_as_a_secret(monkeypatch):
    captured = {}

    def fake_service(db_url):
        captured["db_url"] = db_url
        return "postgres-service"

    monkeypatch.setattr(sessions_module, "DatabaseSessionService", fake_service)
    monkeypatch.setenv("LAB_OPS_DB_PASSWORD", "from-env")
    settings = Settings(session_backend="postgres", db_host="127.0.0.1")
    assert build_session_service(settings) == "postgres-service"
    assert (
        captured["db_url"]
        == "postgresql+asyncpg://lab_ops_agent:from-env@127.0.0.1:5432/lab_ops_sessions"
    )


def test_postgres_backend_fails_clearly_when_misconfigured(monkeypatch):
    monkeypatch.delenv("LAB_OPS_DB_PASSWORD", raising=False)
    with pytest.raises(SessionConfigurationError, match="LAB_OPS_DB_PASSWORD"):
        build_session_service(Settings(session_backend="postgres", db_host="127.0.0.1"))
    monkeypatch.setenv("LAB_OPS_DB_PASSWORD", "from-env")
    with pytest.raises(SessionConfigurationError, match="LAB_OPS_DB_HOST"):
        build_session_service(Settings(session_backend="postgres"))


def test_vertex_session_backend(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        sessions_module,
        "VertexAiSessionService",
        lambda **kwargs: captured.update(kwargs) or "vertex",
    )
    with pytest.raises(SessionConfigurationError, match="LAB_OPS_AGENT_ENGINE_ID"):
        build_session_service(Settings(session_backend="vertex"))
    settings = Settings(
        session_backend="vertex", google_cloud_project="demo-project", agent_engine_id="1234567890"
    )
    assert build_session_service(settings) == "vertex"
    assert captured == {
        "project": "demo-project",
        "location": "us-central1",
        "agent_engine_id": "1234567890",
    }


# --------------------------------------------------- memory consolidation


def make_session(*messages: str, session_id: str = "s1") -> Session:
    events = [
        Event(author="user", invocation_id=f"inv-{index}", content=user(text))
        for index, text in enumerate(messages)
    ]
    return Session(id=session_id, app_name=APP_NAME, user_id="u1", events=events)


class SlowMemoryService(InMemoryMemoryService):
    """A memory service whose writes block until the test releases them."""

    def __init__(self):
        super().__init__()
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.completed = 0

    async def add_session_to_memory(self, session):
        self.started.set()
        await self.release.wait()
        await super().add_session_to_memory(session)
        self.completed += 1


class FailingMemoryService(InMemoryMemoryService):
    async def add_session_to_memory(self, session):
        raise ConnectionError("memory bank unreachable")


def invocation(memory_service, session):
    from types import SimpleNamespace

    return SimpleNamespace(memory_service=memory_service, session=session, invocation_id="inv-1")


def test_memory_service_selection(monkeypatch):
    assert isinstance(build_memory_service(Settings()), InMemoryMemoryService)
    with pytest.raises(MemoryConfigurationError, match="LAB_OPS_AGENT_ENGINE_ID"):
        build_memory_service(Settings(memory_backend="vertex"))

    captured = {}
    monkeypatch.setattr(
        memory_module,
        "VertexAiMemoryBankService",
        lambda **kwargs: captured.update(kwargs) or "bank",
    )
    settings = Settings(
        memory_backend="vertex",
        google_cloud_project="demo-project",
        google_cloud_location="europe-west1",
        agent_engine_id="1234567890",
    )
    assert build_memory_service(settings) == "bank"
    assert captured == {
        "project": "demo-project",
        "location": "europe-west1",
        "agent_engine_id": "1234567890",
    }


async def test_session_copy_is_redacted_and_the_live_session_is_untouched():
    session = make_session(f"My email is {EMAIL}, order ORD-20001 was charged twice.")
    response = types.FunctionResponse(name="lookup", response={"note": f"contact {EMAIL}"})
    session.events.append(
        Event(
            author="refund_specialist",
            invocation_id="inv-9",
            content=types.Content(role="user", parts=[types.Part(function_response=response)]),
        )
    )

    redacted = await redact_session_for_memory(session, PiiRedactor())

    assert redacted.events[0].content.parts[0].text == (
        "My email is [REDACTED_EMAIL], order ORD-20001 was charged twice."
    )
    assert redacted.events[1].content.parts[0].function_response.response == {
        "note": "contact [REDACTED_EMAIL]"
    }
    assert EMAIL in session.events[0].content.parts[0].text
    assert (redacted.id, redacted.user_id, redacted.app_name) == (session.id, "u1", APP_NAME)


class NameScrubbingRedactor(PiiRedactor):
    """Stands in for the DLP pass, which catches things regex cannot, such as names."""

    async def redact_text_deep(self, text: str) -> str:
        return (await super().redact_text_deep(text)).replace("Jane Doe", "[PERSON_NAME]")


async def test_session_state_is_redacted_and_the_live_state_is_untouched():
    session = make_session("Refund the duplicate charge on ORD-20001.")
    session.state.update(
        {
            "triage_report": f"Reporter Jane Doe ({EMAIL}) says checkout fails for INC-1001.",
            "handoff": {"contact": f"call {PHONE}", "attempts": 2, "notes": [f"cc {EMAIL}"]},
            "api_key": "abc123",
            "eligible": True,
            "amount_usd": 180.0,
        }
    )

    redacted = await redact_session_for_memory(session, NameScrubbingRedactor())

    assert redacted.state == {
        # Top-level text gets the full pass, including the DLP stand-in.
        "triage_report": (
            "Reporter [PERSON_NAME] ([REDACTED_EMAIL]) says checkout fails for INC-1001."
        ),
        # Nested values get the regex pass.
        "handoff": {
            "contact": "call [REDACTED_PHONE]",
            "attempts": 2,
            "notes": ["cc [REDACTED_EMAIL]"],
        },
        # Values under credential-like keys are replaced outright.
        "api_key": SENSITIVE_VALUE_PLACEHOLDER,
        "eligible": True,
        "amount_usd": 180.0,
    }
    assert EMAIL in session.state["triage_report"], "the live session must not be modified"
    assert session.state["api_key"] == "abc123"
    assert session.state["handoff"]["contact"] == f"call {PHONE}"


async def test_session_without_state_is_still_redacted():
    session = make_session(f"Reach me at {EMAIL}.")
    redacted = await redact_session_for_memory(session, PiiRedactor())
    assert redacted.state == {}
    assert redacted.events[0].content.parts[0].text == "Reach me at [REDACTED_EMAIL]."


async def test_consolidated_memory_is_searchable_and_free_of_pii(log_events):
    service = InMemoryMemoryService()
    session = make_session(f"Duplicate charge on ORD-20001, reach me at {EMAIL}.")

    assert await consolidate_session_memory(service, session, PiiRedactor()) is True

    found = await service.search_memory(app_name=APP_NAME, user_id="u1", query="duplicate charge")
    stored = " ".join(part.text for memory in found.memories for part in memory.content.parts)
    assert "ORD-20001" in stored and "[REDACTED_EMAIL]" in stored
    assert EMAIL not in stored
    assert log_events[-1]["event"] == "memory_consolidated"


async def test_consolidation_failure_is_logged_and_never_raised(log_events, span_exporter):
    session = make_session("Duplicate charge on ORD-20001.")
    assert await consolidate_session_memory(FailingMemoryService(), session, PiiRedactor()) is False
    (event,) = log_events
    assert event["event"] == "memory_consolidation_failed"
    assert event["error_type"] == "ConnectionError"
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "lab_ops.memory.consolidate"
    assert span.attributes["lab_ops.memory.stored"] is False


async def test_consolidation_runs_in_the_background_without_blocking_the_turn():
    service = SlowMemoryService()
    plugin = MemoryConsolidationPlugin()
    session = make_session("Duplicate charge on ORD-20001.")

    # The callback must return while the memory write is still in flight.
    await asyncio.wait_for(
        plugin.after_run_callback(invocation_context=invocation(service, session)), timeout=1
    )
    await asyncio.wait_for(service.started.wait(), timeout=1)
    assert plugin.pending_tasks == 1
    assert service.completed == 0, "the write has started but must not have finished yet"

    service.release.set()
    await asyncio.wait_for(plugin.drain(), timeout=1)
    assert service.completed == 1
    assert plugin.pending_tasks == 0


async def test_background_task_works_on_a_snapshot_not_the_live_session():
    service = SlowMemoryService()
    plugin = MemoryConsolidationPlugin()
    session = make_session("first message about checkout")

    await plugin.after_run_callback(invocation_context=invocation(service, session))
    session.events.append(
        Event(author="user", invocation_id="inv-late", content=user("later message about billing"))
    )
    service.release.set()
    await plugin.drain()

    found = await service.search_memory(app_name=APP_NAME, user_id="u1", query="billing")
    assert found.memories == [], "events added after scheduling must not leak into the snapshot"
    found = await service.search_memory(app_name=APP_NAME, user_id="u1", query="checkout")
    assert len(found.memories) == 1


async def test_runner_shutdown_flushes_pending_memory_writes():
    service = SlowMemoryService()
    plugin = MemoryConsolidationPlugin()
    await plugin.after_run_callback(
        invocation_context=invocation(service, make_session("hello there"))
    )
    service.release.set()
    await asyncio.wait_for(plugin.close(), timeout=1)
    assert service.completed == 1


async def test_a_failing_background_write_does_not_break_later_turns(log_events):
    plugin = MemoryConsolidationPlugin()
    await plugin.after_run_callback(
        invocation_context=invocation(FailingMemoryService(), make_session("hello there"))
    )
    await plugin.drain()
    assert plugin.pending_tasks == 0
    assert "memory_consolidation_failed" in [event["event"] for event in log_events]


async def test_nothing_is_scheduled_without_a_memory_service_or_events():
    plugin = MemoryConsolidationPlugin()
    await plugin.after_run_callback(invocation_context=invocation(None, make_session("hello")))
    await plugin.after_run_callback(
        invocation_context=invocation(InMemoryMemoryService(), make_session())
    )
    assert plugin.pending_tasks == 0


async def test_memory_span_joins_the_trace_of_the_turn_that_scheduled_it(span_exporter):
    plugin = MemoryConsolidationPlugin()
    service = InMemoryMemoryService()
    with traced_span("turn") as turn:
        await plugin.after_run_callback(
            invocation_context=invocation(service, make_session("Duplicate charge on ORD-20001."))
        )
    await plugin.drain()

    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    memory_span = spans["lab_ops.memory.consolidate"]
    assert memory_span.context.trace_id == turn.get_span_context().trace_id
    assert memory_span.parent.span_id == turn.get_span_context().span_id
    assert memory_span.attributes["lab_ops.memory.stored"] is True
