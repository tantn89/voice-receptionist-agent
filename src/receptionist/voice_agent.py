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
from receptionist.turn_log import TurnLog

# Longer than SQLite's own 5-second lock wait, so a stuck write fails inside the thread first
# and never completes after the caller was told it failed.
TOOL_TIMEOUT_SECONDS = 8.0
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


class Receptionist(Agent):
    def __init__(self, services: CallServices, instructions: str, greeting: str | None = None) -> None:
        end_call = EndCallTool(ignore_on_enter=True, end_instructions="say a short goodbye",
                               on_tool_called=self._log_end_call)
        super().__init__(instructions=instructions, tools=end_call.tools)
        self.services = services
        self.greeting = greeting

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
        services, log = self.services, self.services.turn_log
        log.event("tool_call", tool=name, args=args)
        started = time.monotonic()
        try:
            delay = services.faults.tool_delay(name)
            if delay:
                log.event("fault", fault="tool_timeout", tool=name, delay_s=delay)
                await asyncio.sleep(delay)  # inside the timeout, so it is cancelled cleanly
            result = await asyncio.to_thread(method, **args)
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

    async def _run_with_timeout(self, name: str, method: Callable[..., str], **args: Any) -> str:
        try:
            return await asyncio.wait_for(self._run(name, method, **args), self.services.tool_timeout)
        except TimeoutError:
            self.services.tools.record.tool_errors += 1
            self.services.turn_log.event("tool_result", tool=name, ok=False, timeout_s=self.services.tool_timeout)
            raise ToolError(TIMEOUT_REPLY) from None

    @function_tool()
    async def lookup_clinic_info(self, context: RunContext, topic: str) -> str:
        """Look up the clinic's own answer on a topic such as insurance, parking, payment,
        the cancellation policy, emergencies or children.

        Args:
            topic: A few words naming what the caller asked about.
        """
        return await self._run_with_timeout("lookup_clinic_info", self.services.tools.lookup_clinic_info, topic=topic)

    @function_tool()
    async def check_availability(self, context: RunContext, service: str, date: str) -> str:
        """List free appointment times for a visit type on one day, or the nearest free times.

        Args:
            service: Visit key: checkup, consultation, whitening or emergency.
            date: Day as YYYY-MM-DD in the clinic's time zone.
        """
        return await self._run_with_timeout("check_availability", self.services.tools.check_availability,
                                            service=service, date=date)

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
        return await self._run_with_timeout("book_appointment", self.services.tools.book_appointment, service=service,
                                            date=date, time=time, patient_name=patient_name, phone=phone)

    @function_tool()
    async def find_appointments(self, context: RunContext, phone: str) -> str:
        """Find the caller's upcoming appointments by phone number.

        Args:
            phone: The phone number the appointments were booked under.
        """
        return await self._run_with_timeout("find_appointments", self.services.tools.find_appointments, phone=phone)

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
        return await self._run_with_timeout("reschedule_appointment", self.services.tools.reschedule_appointment,
                                            appointment_id=appointment_id, phone=phone, date=date, time=time)

    @function_tool()
    async def cancel_appointment(self, context: RunContext, appointment_id: int, phone: str) -> str:
        """Cancel an existing appointment, after the caller confirmed it.

        Args:
            appointment_id: The number find_appointments gave for the appointment.
            phone: The phone number the appointment is booked under.
        """
        context.disallow_interruptions()
        return await self._run_with_timeout("cancel_appointment", self.services.tools.cancel_appointment,
                                            appointment_id=appointment_id, phone=phone)

    @function_tool()
    async def take_message(self, context: RunContext, caller_name: str, phone: str, message: str) -> str:
        """Save a message for the front desk to call back.

        Args:
            caller_name: Who is calling.
            phone: The number to call back, with area code.
            message: What the caller wants, in one or two sentences.
        """
        return await self._run_with_timeout("take_message", self.services.tools.take_message,
                                            caller_name=caller_name, phone=phone, message=message)

    @function_tool()
    async def transfer_to_human(self, context: RunContext, reason: str) -> str:
        """Transfer the caller to a person at the front desk.

        Args:
            reason: Why, in a few words (asked for a person, billing, complaint, upset, not understood).
        """
        if self.services.transfer is None:
            self.services.turn_log.event("tool_result", tool="transfer_to_human", ok=False, refused="no transfer path")
            raise ToolError(NO_TRANSFER_REPLY)
        said = await self._run_with_timeout("transfer_to_human", self.services.tools.transfer_to_human, reason=reason)
        if not await self.services.transfer(reason):
            self.services.tools.record.set_outcome("failed")
            raise ToolError(NO_TRANSFER_REPLY)
        return said


def _ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)
