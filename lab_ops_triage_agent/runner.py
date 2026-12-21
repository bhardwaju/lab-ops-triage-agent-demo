"""Local runner and command-line interface for the triage desk.

This wires the ADK app to the persistent session service and the memory
service chosen in settings, and handles human-in-the-loop approvals from the
terminal. All user-facing output goes through ``sys.stdout.write``.
"""

import argparse
import asyncio
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import Session
from google.genai import types

CONFIRMATION_FUNCTION_NAME = "adk_request_confirmation"
EXIT_OK = 0
EXIT_APPROVAL_PENDING = 2


@dataclass(frozen=True)
class PendingApproval:
    """A tool call that is paused until a human approves or rejects it.

    Attributes:
        function_call_id: ID of the confirmation request to answer.
        invocation_id: Invocation to resume when answering.
        tool_name: Name of the tool awaiting approval.
        tool_args: Arguments the tool would run with.
        hint: Human-readable prompt supplied by the framework.
    """

    function_call_id: str
    invocation_id: str
    tool_name: str
    tool_args: dict[str, Any]
    hint: str


@dataclass
class TurnResult:
    """What one runner invocation produced.

    Attributes:
        messages: Final text messages as ``(author, text)`` pairs, in order.
        pending_approvals: Tool calls now waiting for a human decision.
    """

    messages: list[tuple[str, str]] = field(default_factory=list)
    pending_approvals: list[PendingApproval] = field(default_factory=list)


def _parse_confirmation_request(call: types.FunctionCall, invocation_id: str) -> PendingApproval:
    args = call.args or {}
    original = args.get("originalFunctionCall") or args.get("original_function_call") or {}
    confirmation = args.get("toolConfirmation") or args.get("tool_confirmation") or {}
    return PendingApproval(
        function_call_id=call.id or "",
        invocation_id=invocation_id,
        tool_name=str(original.get("name", "unknown_tool")),
        tool_args=dict(original.get("args") or {}),
        hint=str(confirmation.get("hint", "")),
    )


def find_pending_approvals(session: Session) -> list[PendingApproval]:
    """Find approval requests in a session that have not been answered yet.

    This is what lets an approval survive a restart: the request is stored in
    the persistent session, so a new process can find it and resume.

    Args:
        session: A session loaded from the session service.

    Returns:
        Unanswered approval requests, oldest first.
    """
    requested: dict[str, PendingApproval] = {}
    for event in session.events:
        for call in event.get_function_calls():
            if call.name == CONFIRMATION_FUNCTION_NAME and call.id:
                requested[call.id] = _parse_confirmation_request(call, event.invocation_id)
        for response in event.get_function_responses():
            if response.name == CONFIRMATION_FUNCTION_NAME and response.id:
                requested.pop(response.id, None)
    return list(requested.values())


def approval_message(approval: PendingApproval, *, approved: bool) -> types.Content:
    """Build the message that answers an approval request.

    Args:
        approval: The request being answered.
        approved: ``True`` to let the tool run, ``False`` to reject it.

    Returns:
        A user content item carrying the confirmation function response.
    """
    return types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=approval.function_call_id,
                    name=CONFIRMATION_FUNCTION_NAME,
                    response={"confirmed": approved},
                )
            )
        ],
    )


def build_runner() -> Runner:
    """Build a runner with the configured session and memory services.

    Returns:
        A runner for the triage desk app.
    """
    # Imported here so that `.env` is loaded before settings are first read.
    from lab_ops_triage_agent.agent import app
    from lab_ops_triage_agent.context.memory import build_memory_service
    from lab_ops_triage_agent.context.sessions import build_session_service

    return Runner(
        app=app,
        session_service=build_session_service(),
        memory_service=build_memory_service(),
    )


async def ensure_session(runner: Runner, *, user_id: str, session_id: str) -> Session:
    """Load a session, creating it if it does not exist yet.

    Args:
        runner: The runner whose session service is used.
        user_id: User the session belongs to.
        session_id: Session identifier.

    Returns:
        The existing or newly created session.
    """
    service = runner.session_service
    session = await service.get_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    if session is None:
        session = await service.create_session(
            app_name=runner.app_name, user_id=user_id, session_id=session_id
        )
    return session


async def run_turn(
    runner: Runner,
    *,
    user_id: str,
    session_id: str,
    message: types.Content,
    invocation_id: str | None = None,
) -> TurnResult:
    """Run one invocation and collect its messages and approval requests.

    Args:
        runner: The runner to use.
        user_id: User the session belongs to.
        session_id: Session identifier.
        message: The user's message, or an approval response.
        invocation_id: Invocation to resume, when answering an approval.

    Returns:
        The final messages and any tool calls now awaiting approval.
    """
    result = TurnResult()
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        invocation_id=invocation_id,
        new_message=message,
    ):
        for call in event.get_function_calls():
            if call.name == CONFIRMATION_FUNCTION_NAME:
                result.pending_approvals.append(
                    _parse_confirmation_request(call, event.invocation_id)
                )
        if event.is_final_response() and event.content and event.content.parts:
            text = "".join(
                part.text for part in event.content.parts if part.text and not part.thought
            ).strip()
            if text:
                result.messages.append((event.author, text))
    return result


def _write(text: str = "") -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _show(result: TurnResult) -> None:
    for author, text in result.messages:
        _write(f"\n[{author}]\n{text}")


def _describe(approval: PendingApproval) -> str:
    arguments = ", ".join(f"{key}={value!r}" for key, value in approval.tool_args.items())
    return f"{approval.tool_name}({arguments})"


async def _decide(approval: PendingApproval, preset: bool | None) -> bool | None:
    if preset is not None:
        return preset
    if not sys.stdin.isatty():
        return None
    answer = await asyncio.to_thread(
        input, f"\nAPPROVAL NEEDED: {_describe(approval)}\nApprove? [y/N] "
    )
    return answer.strip().lower() in {"y", "yes"}


async def _resolve_approvals(
    runner: Runner,
    *,
    user_id: str,
    session_id: str,
    approvals: Sequence[PendingApproval],
    preset: bool | None,
) -> int:
    """Answer approval requests until none remain or one cannot be decided."""
    queue = list(approvals)
    while queue:
        approval = queue.pop(0)
        decision = await _decide(approval, preset)
        if decision is None:
            _write(f"\nAWAITING APPROVAL: {_describe(approval)}")
            _write(
                "Re-run with the same --session-id and --approve or --reject to decide. "
                "The request is stored in the session."
            )
            return EXIT_APPROVAL_PENDING
        _write(f"\n{'Approved' if decision else 'Rejected'}: {_describe(approval)}")
        result = await run_turn(
            runner,
            user_id=user_id,
            session_id=session_id,
            message=approval_message(approval, approved=decision),
            invocation_id=approval.invocation_id,
        )
        _show(result)
        queue.extend(result.pending_approvals)
    return EXIT_OK


async def _chat(args: argparse.Namespace) -> int:
    runner = build_runner()
    session_id = args.session_id or f"session-{uuid.uuid4().hex[:12]}"
    preset: bool | None = True if args.approve else False if args.reject else None
    try:
        session = await ensure_session(runner, user_id=args.user_id, session_id=session_id)
        _write(f"Lab Ops Triage Desk (synthetic demo). Session: {session_id}")

        status = await _resolve_approvals(
            runner,
            user_id=args.user_id,
            session_id=session_id,
            approvals=find_pending_approvals(session),
            preset=preset,
        )
        if status != EXIT_OK:
            return status

        if args.message is not None:
            messages = [args.message]
        elif sys.stdin.isatty():
            _write("Type a request, or 'exit' to quit.")
            messages = None
        else:
            messages = [line.strip() for line in sys.stdin if line.strip()]

        while True:
            if messages is None:
                text = (await asyncio.to_thread(input, "\nyou> ")).strip()
                if text.lower() in {"exit", "quit"}:
                    return EXIT_OK
            elif messages:
                text = messages.pop(0)
            else:
                return EXIT_OK
            if not text:
                continue
            result = await run_turn(
                runner,
                user_id=args.user_id,
                session_id=session_id,
                message=types.Content(role="user", parts=[types.Part(text=text)]),
            )
            _show(result)
            status = await _resolve_approvals(
                runner,
                user_id=args.user_id,
                session_id=session_id,
                approvals=result.pending_approvals,
                preset=preset,
            )
            if status != EXIT_OK:
                return status
    finally:
        await runner.close()


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="lab-ops-triage",
        description="Synthetic IT incident and refund triage desk (Google ADK demo).",
    )
    parser.add_argument("--user-id", default="demo-user", help="User the session belongs to.")
    parser.add_argument(
        "--session-id",
        default=None,
        help="Session to create or resume. A new one is generated when omitted.",
    )
    parser.add_argument(
        "--message",
        default=None,
        help="Send one message and exit. Omit for an interactive chat.",
    )
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument(
        "--approve", action="store_true", help="Approve every tool call that asks for approval."
    )
    decision.add_argument(
        "--reject", action="store_true", help="Reject every tool call that asks for approval."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments to parse. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 2 when an approval is still pending.
    """
    load_dotenv()
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_chat(args))
    except (KeyboardInterrupt, EOFError):
        _write()
        return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
