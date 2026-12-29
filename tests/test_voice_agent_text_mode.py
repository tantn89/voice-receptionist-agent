"""The LiveKit agent in text mode with a scripted model: tools, refusals, timeouts and the turn log."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from pathlib import Path

import pytest
from livekit.agents import AgentSession
from livekit.agents.llm import ChatContext, ChatMessage

from receptionist.fault_switch import FaultSwitch
from receptionist.receptionist_tools import ReceptionistTools
from receptionist.scripted_llm import ScriptedLLM, ScriptStep
from receptionist.turn_log import TurnLog, read_call
from receptionist.voice_agent import TIMEOUT_REPLY, CallServices, Receptionist

BOOK = {"service": "checkup", "date": "2027-01-05", "time": "10:00", "patient_name": "Ana Silva", "phone": "5550101234"}


def services(tools: ReceptionistTools, tmp_path: Path, **extra: object) -> CallServices:
    return CallServices(tools=tools, turn_log=TurnLog(tmp_path / "turns.jsonl", tools.record.call_id), **extra)  # type: ignore[arg-type]


async def test_a_booking_runs_the_real_tool_and_logs_it(tools: ReceptionistTools, tmp_path: Path) -> None:
    llm = ScriptedLLM([ScriptStep(calls=[("book_appointment", BOOK)]), ScriptStep(say="You're booked, Ana.")])
    async with llm, AgentSession(llm=llm) as session:
        await session.start(Receptionist(services(tools, tmp_path), instructions="test"))
        result = await session.run(user_input="Yes, book it")
        result.expect.next_event().is_function_call(name="book_appointment")
        result.expect.next_event().is_function_call_output(is_error=False)
        result.expect.next_event().is_message(role="assistant")
    assert tools.record.outcome == "booked" and tools.record.appointment_ids == [1]
    assert "Booked appointment 1" in llm.seen[-1]
    kinds = [e["kind"] for e in read_call(tmp_path / "turns.jsonl", "call-1")]
    assert kinds == ["tool_call", "tool_result"]


async def test_a_refusal_reaches_the_model_as_a_tool_error(tools: ReceptionistTools, tmp_path: Path) -> None:
    sunday = dict(BOOK, date="2027-01-10")
    llm = ScriptedLLM([ScriptStep(calls=[("book_appointment", sunday)]), ScriptStep(say="We're closed Sundays.")])
    async with llm, AgentSession(llm=llm) as session:
        await session.start(Receptionist(services(tools, tmp_path), instructions="test"))
        result = await session.run(user_input="Sunday at ten")
        result.expect.next_event().is_function_call(name="book_appointment")
        result.expect.next_event().is_function_call_output(is_error=True)
    assert "is not available" in llm.seen[-1] and tools.record.tool_errors == 1


async def test_a_stalled_tool_times_out_and_changes_nothing(tools: ReceptionistTools, tmp_path: Path) -> None:
    llm = ScriptedLLM([ScriptStep(calls=[("book_appointment", BOOK)]), ScriptStep(say="Sorry, let me take a message.")])
    stalled = services(tools, tmp_path, faults=FaultSwitch(frozenset({"tool_timeout"}), stall_seconds=0.6), tool_timeout=0.2)
    async with llm, AgentSession(llm=llm) as session:
        await session.start(Receptionist(stalled, instructions="test"))
        result = await session.run(user_input="Book it")
        result.expect.next_event().is_function_call(name="book_appointment")
        result.expect.next_event().is_function_call_output(is_error=True)
    assert TIMEOUT_REPLY in llm.seen[-1]
    assert tools.calendar.upcoming_for("5550101234", tools.clock()) == []
    events = read_call(tmp_path / "turns.jsonl", "call-1")
    assert [e["kind"] for e in events] == ["tool_call", "fault", "tool_result"] and events[-1]["ok"] is False


async def test_a_write_stuck_behind_a_lock_never_commits_after_the_timeout(tools: ReceptionistTools, tmp_path: Path) -> None:
    """Another connection holds the write lock longer than the tool's budget. The caller is told
    nothing changed, and once the lock is released no booking appears behind their back."""
    llm = ScriptedLLM([ScriptStep(calls=[("book_appointment", BOOK)]), ScriptStep(say="Sorry, let me take a message.")])
    holder = sqlite3.connect(tools.calendar.path, isolation_level=None, check_same_thread=False)
    holder.execute("BEGIN IMMEDIATE")
    release = threading.Timer(1.0, lambda: (holder.execute("COMMIT"), holder.close()))
    release.start()
    async with llm, AgentSession(llm=llm) as session:
        await session.start(Receptionist(services(tools, tmp_path, tool_timeout=0.3), instructions="test"))
        result = await session.run(user_input="Book it")
        result.expect.next_event().is_function_call(name="book_appointment")
        result.expect.next_event().is_function_call_output(is_error=True)
    assert TIMEOUT_REPLY in llm.seen[-1]
    release.join()
    await asyncio.sleep(0.5)
    assert tools.calendar.all_booked() == [] and tools.record.outcome == "abandoned"


async def test_no_transfer_path_means_offer_a_message(tools: ReceptionistTools, tmp_path: Path) -> None:
    llm = ScriptedLLM([ScriptStep(calls=[("transfer_to_human", {"reason": "asked for a person"})]),
                       ScriptStep(say="Nobody is free; can I take a message?")])
    async with llm, AgentSession(llm=llm) as session:
        await session.start(Receptionist(services(tools, tmp_path), instructions="test"))
        result = await session.run(user_input="Let me talk to a person")
        result.expect.next_event().is_function_call(name="transfer_to_human")
        result.expect.next_event().is_function_call_output(is_error=True)
    assert tools.record.outcome == "abandoned" and not tools.transfers


async def test_a_working_transfer_is_recorded(tools: ReceptionistTools, tmp_path: Path) -> None:
    moved: list[str] = []

    async def transfer(reason: str) -> bool:
        moved.append(reason)
        return True

    llm = ScriptedLLM([ScriptStep(calls=[("transfer_to_human", {"reason": "billing"})]), ScriptStep(say="Transferring you now.")])
    async with llm, AgentSession(llm=llm) as session:
        await session.start(Receptionist(services(tools, tmp_path, transfer=transfer), instructions="test"))
        await session.run(user_input="It's about my bill")
    assert moved == ["billing"] and tools.record.outcome == "transferred"


@pytest.mark.parametrize("said, heard", [("the fifteenth please", "the fifth please"), ("Jan 15th", "Jan 5th")])
async def test_the_misheard_date_fault_rewrites_a_spoken_turn(tools: ReceptionistTools, tmp_path: Path,
                                                              said: str, heard: str) -> None:
    faulty = services(tools, tmp_path, faults=FaultSwitch(frozenset({"misheard_date"})))
    message = ChatMessage(role="user", content=[said])
    await Receptionist(faulty, instructions="test").on_user_turn_completed(ChatContext.empty(), message)
    assert message.text_content == heard
    assert read_call(tmp_path / "turns.jsonl", "call-1")[0]["fault"] == "misheard_date"


async def test_without_the_fault_a_spoken_turn_is_untouched(tools: ReceptionistTools, tmp_path: Path) -> None:
    message = ChatMessage(role="user", content=["the fifteenth please"])
    await Receptionist(services(tools, tmp_path), instructions="test").on_user_turn_completed(ChatContext.empty(), message)
    assert message.text_content == "the fifteenth please"


async def test_a_cancelled_tool_call_finishes_its_thread_before_the_call_is_saved(tools: ReceptionistTools,
                                                                                  tmp_path: Path) -> None:
    """The session closes while a booking runs in a thread. The cancellation waits for the thread,
    and idle() lets the call record be saved only after the booking has landed."""
    call = services(tools, tmp_path)
    agent = Receptionist(call, instructions="test")

    def slow_booking(**kwargs: str) -> str:
        time.sleep(0.4)
        return tools.book_appointment(**kwargs)

    running = asyncio.create_task(agent._run("book_appointment", slow_booking, **BOOK))
    await asyncio.sleep(0.1)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    await call.idle()
    assert tools.record.outcome == "booked" and len(tools.calendar.all_booked()) == 1
    last = read_call(tmp_path / "turns.jsonl", "call-1")[-1]
    assert last["kind"] == "tool_result" and last["ok"] and last["after_cancel"]
