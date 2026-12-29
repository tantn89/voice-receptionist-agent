"""The LiveKit agent: the receptionist's tools as LLM function tools, with timeouts and a turn log.

Each tool runs the framework-free method of ReceptionistTools in a worker thread. A refusal
becomes a ToolError the model can read back to the caller; a timeout or a crash becomes a
ToolError that tells the model to apologise and offer a message, and is counted on the call
record. Nothing here knows about audio, so the same agent runs in text-only tests.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from livekit.agents import Agent, RunContext, function_tool
from livekit.agents.beta.tools import EndCallTool
from livekit.agents.llm import ChatContext, ChatMessage, ToolError

from receptionist.fault_switch import FaultSwitch
from receptionist.receptionist_tools import ReceptionistTools, ToolRefusal
from receptionist.tool_deadline import DeadlineExceeded, tool_deadline
from receptionist.turn_log import TurnLog

# Each tool call's budget. The calendar enforces it itself (see tool_deadline), so a write either
# commits inside the budget and is reported, or is rolled back.
TOOL_TIMEOUT_SECONDS = 8.0
TRANSFER_TIMEOUT_SECONDS = 15.0
TIMEOUT_REPLY = ("The booking system did not answer in time. Apologise, say nothing was changed, "
                 "and offer to take a message so the front desk can call back.")
CRASH_REPLY = "Something went wrong on our side. Apologise and offer to take a message."
NO_TRANSFER_REPLY = ("Nobody can take a transferred call right now. Apologise and offer to take a message "
                     "so the front desk calls back.")


@dataclass
class CallServices:
    """What one call's agent needs; built by the session entrypoint, or by a test."""

    tools: ReceptionistTools
    turn_log: TurnLog
    faults: FaultSwitch = field(default_factory=FaultSwitch)
    tool_timeout: float = TOOL_TIMEOUT_SECONDS
    # Moves the caller to a human. Returns False when no transfer path exists (no SIP trunk or
    # number configured), and the agent then offers a message instead.
    transfer: Callable[[str], Awaitable[bool]] | None = None
    pending: set[asyncio.Future[Any]] = field(default_factory=set)

    def track(self, worker: asyncio.Future[Any]) -> None:
        self.pending.add(worker)
        worker.add_done_callback(self.pending.discard)

    async def idle(self) -> None:
        """Wait for tool work still running in threads, so the saved record matches the calendar."""
        if self.pending:
            await asyncio.wait(set(self.pending), timeout=self.tool_timeout + 2)


class Receptionist(Agent):
    def __init__(self, services: CallServices, instructions: str, greeting: str | None = None) -> None:
        end_call = EndCallTool(ignore_on_enter=True, end_instructions="say a short goodbye",
                               on_tool_called=self._log_end_call)
        super().__init__(instructions=instructions, tools=end_call.tools)
        self.services = services
        self.greeting = greeting
        self._one_tool_at_a_time = asyncio.Lock()  # tools update the shared call record

    async def on_enter(self) -> None:
        if self.greeting:
            self.session.say(self.greeting, allow_interruptions=False)

    async def on_user_turn_completed(self, turn_ctx: ChatContext, new_message: ChatMessage) -> None:
        """Runs on each spoken caller turn before the model sees it (not on typed test input)."""
        heard = new_message.text_content or ""
        misheard = self.services.faults.mishear(heard)
        if misheard != heard:
            self.services.turn_log.event("fault", fault="misheard_date", heard=heard, became=misheard)
            new_message.content = [misheard]

    async def _log_end_call(self, _event: Any) -> None:
        self.services.turn_log.event("tool_call", tool="end_call", args={})

    async def _run(self, name: str, method: Callable[..., str], **args: Any) -> str:
        """Run one tool in a worker thread under its deadline; one tool at a time per call."""
        services, log = self.services, self.services.turn_log
        async with self._one_tool_at_a_time:
            log.event("tool_call", tool=name, args=args)
            stall = services.faults.tool_delay(name)
            if stall:
                log.event("fault", fault="tool_timeout", tool=name, stall_s=stall)
            started = time.monotonic()
            with tool_deadline(services.tool_timeout, stall):  # the worker task copies this context
                worker = asyncio.ensure_future(asyncio.to_thread(method, **args))
            services.track(worker)
            try:
                try:
                    result = await asyncio.shield(worker)
                except asyncio.CancelledError:
                    # The session is closing. A thread cannot be stopped, so wait for it (its deadline
                    # bounds the wait), log how it ended, then let the cancellation through.
                    try:
                        finished = await worker
                        log.event("tool_result", tool=name, ok=True, result=finished, ms=_ms(started), after_cancel=True)
                    except Exception as error:
                        log.event("tool_result", tool=name, ok=False, refused=f"{type(error).__name__}: {error}",
                                  ms=_ms(started), after_cancel=True)
                    raise
            except DeadlineExceeded:
                services.tools.record.tool_errors += 1
                log.event("tool_result", tool=name, ok=False, timeout_s=services.tool_timeout, ms=_ms(started))
                raise ToolError(TIMEOUT_REPLY) from None
            except ToolRefusal as refusal:
                services.tools.record.tool_errors += 1
                log.event("tool_result", tool=name, ok=False, refused=str(refusal), ms=_ms(started))
                raise ToolError(str(refusal)) from None
            except Exception as error:
                services.tools.record.tool_errors += 1
                log.event("error", tool=name, error=f"{type(error).__name__}: {error}", ms=_ms(started))
                raise ToolError(CRASH_REPLY) from None
            log.event("tool_result", tool=name, ok=True, result=result, ms=_ms(started))
            return result

    @function_tool()
    async def lookup_clinic_info(self, context: RunContext, topic: str) -> str:
        """Look up the clinic's own answer on a topic such as insurance, parking, payment,
        the cancellation policy, emergencies or children.

        Args:
            topic: A few words naming what the caller asked about.
        """
        return await self._run("lookup_clinic_info", self.services.tools.lookup_clinic_info, topic=topic)

    @function_tool()
    async def check_availability(self, context: RunContext, service: str, date: str, time: str = "",
                                 moving_appointment_id: int = 0, phone: str = "") -> str:
        """Check free appointment times for a visit type on one day. Give a time to ask about one
        exact start time; leave it empty to get every free start time that day.

        Args:
            service: Visit key: checkup, consultation, whitening or emergency.
            date: Day as YYYY-MM-DD in the clinic's time zone.
            time: Optional start time as 24-hour HH:MM, when the caller asked for a specific time.
            moving_appointment_id: When rescheduling, the appointment being moved (its own slot then counts as free).
            phone: With moving_appointment_id, the phone number it is booked under.
        """
        return await self._run("check_availability", self.services.tools.check_availability, service=service,
                               date=date, time=time, moving_appointment_id=moving_appointment_id or None, phone=phone)

    @function_tool()
    async def book_appointment(self, context: RunContext, service: str, date: str, time: str,
                               patient_name: str, phone: str) -> str:
        """Book an appointment, after the caller confirmed every detail.

        Args:
            service: Visit key: checkup, consultation, whitening or emergency.
            date: Day as YYYY-MM-DD.
            time: Start time as 24-hour HH:MM, one the availability check offered.
            patient_name: The patient's full name.
            phone: The caller's phone number with area code.
        """
        context.disallow_interruptions()
        return await self._run("book_appointment", self.services.tools.book_appointment, service=service,
                                            date=date, time=time, patient_name=patient_name, phone=phone)

    @function_tool()
    async def find_appointments(self, context: RunContext, phone: str) -> str:
        """Find the caller's upcoming appointments by phone number.

        Args:
            phone: The phone number the appointments were booked under.
        """
        return await self._run("find_appointments", self.services.tools.find_appointments, phone=phone)

    @function_tool()
    async def reschedule_appointment(self, context: RunContext, appointment_id: int, phone: str, date: str,
                                     time: str) -> str:
        """Move an existing appointment, after the caller confirmed the new time.

        Args:
            appointment_id: The number find_appointments gave for the appointment.
            phone: The phone number the appointment is booked under.
            date: New day as YYYY-MM-DD.
            time: New start time as 24-hour HH:MM.
        """
        context.disallow_interruptions()
        return await self._run("reschedule_appointment", self.services.tools.reschedule_appointment,
                                            appointment_id=appointment_id, phone=phone, date=date, time=time)

    @function_tool()
    async def cancel_appointment(self, context: RunContext, appointment_id: int, phone: str) -> str:
        """Cancel an existing appointment, after the caller confirmed it.

        Args:
            appointment_id: The number find_appointments gave for the appointment.
            phone: The phone number the appointment is booked under.
        """
        context.disallow_interruptions()
        return await self._run("cancel_appointment", self.services.tools.cancel_appointment,
                                            appointment_id=appointment_id, phone=phone)

    @function_tool()
    async def take_message(self, context: RunContext, caller_name: str, phone: str, message: str) -> str:
        """Save a message for the front desk to call back.

        Args:
            caller_name: Who is calling.
            phone: The number to call back, with area code.
            message: What the caller wants, in one or two sentences.
        """
        return await self._run("take_message", self.services.tools.take_message,
                                            caller_name=caller_name, phone=phone, message=message)

    @function_tool()
    async def transfer_to_human(self, context: RunContext, reason: str) -> str:
        """Transfer the caller to a person at the front desk.

        Args:
            reason: Why, in a few words (asked for a person, billing, complaint, upset, not understood).
        """
        log = self.services.turn_log
        try:
            reason = self.services.tools.transfer_reason(reason)  # validated before anything leaves the building
        except ToolRefusal as refusal:
            raise ToolError(str(refusal)) from None
        log.event("tool_call", tool="transfer_to_human", args={"reason": reason})
        moved = False
        if self.services.transfer is not None:
            try:
                moved = await asyncio.wait_for(self.services.transfer(reason), TRANSFER_TIMEOUT_SECONDS)
            except TimeoutError:
                log.event("error", tool="transfer_to_human", error=f"no answer in {TRANSFER_TIMEOUT_SECONDS} s")
        if not moved:
            log.event("tool_result", tool="transfer_to_human", ok=False,
                      refused="no transfer path" if self.services.transfer is None else "transfer failed")
            raise ToolError(NO_TRANSFER_REPLY)
        said = self.services.tools.transfer_to_human(reason)  # recorded only once the caller has moved
        log.event("tool_result", tool="transfer_to_human", ok=True, result=said)
        return said


def _ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)
