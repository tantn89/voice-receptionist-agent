"""Build one call's pieces (record, tools, log) and finish the call (save, webhook, summary).

Shared by the phone entrypoint, the offline demo and the scenario runner, so all three write
the same calendar, call records and turn log.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
from collections.abc import Awaitable, Callable

import httpx

from receptionist.appointment_calendar import AppointmentCalendar
from receptionist.call_record import CallRecord, CallRecordStore
from receptionist.clinic_profile import load_clinic
from receptionist.receptionist_tools import ReceptionistTools
from receptionist.settings import Settings
from receptionist.turn_log import TurnLog, mask_phone
from receptionist.voice_agent import CallServices

log = logging.getLogger(__name__)


def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def open_call(settings: Settings, call_id: str, caller_number: str | None,
              clock: Callable[[], dt.datetime] = now_utc,
              transfer: Callable[[str], Awaitable[bool]] | None = None) -> CallServices:
    clinic = load_clinic(settings.clinic_file)
    calendar = AppointmentCalendar(clinic, settings.calendar_db)
    record = CallRecord(call_id, clock(), caller_number=mask_phone(caller_number) if caller_number else None)
    turn_log = TurnLog(settings.turn_log, call_id)
    turn_log.event("call_start", caller=caller_number or "unknown", faults=sorted(settings.faults.enabled))
    return CallServices(tools=ReceptionistTools(clinic, calendar, record, clock), turn_log=turn_log,
                        faults=settings.faults, transfer=transfer)


def summarize(record: CallRecord) -> str:
    """A one-line summary from what the tools did; it never depends on a model being up."""
    parts = [f"intents: {', '.join(record.intents) or 'none'}", f"outcome: {record.outcome}"]
    if record.appointment_ids:
        parts.append("appointments: " + ", ".join(map(str, record.appointment_ids)))
    if record.message:
        parts.append(f"message: {record.message}")
    if record.tool_errors:
        parts.append(f"tool errors: {record.tool_errors}")
    return "; ".join(parts)


async def finish_call(settings: Settings, services: CallServices, clock: Callable[[], dt.datetime] = now_utc) -> None:
    await services.idle()  # a tool still finishing in a thread could change the outcome
    record = services.tools.record
    record.summary = summarize(record)
    store = await asyncio.to_thread(CallRecordStore, settings.calls_db, settings.webhook_url, settings.webhook_token)
    await asyncio.to_thread(store.save, record, clock())
    if store.webhook_url:
        client = None
        if settings.faults.webhook_down:  # planted fault: the CRM answers 503 to every attempt
            services.turn_log.event("fault", fault="webhook_down")
            client = httpx.Client(transport=httpx.MockTransport(lambda _request: httpx.Response(503)))
        try:
            delivered = await asyncio.to_thread(store.post_webhook, record, 3, client)
        finally:
            if client is not None:
                client.close()
        services.turn_log.event("tool_result", tool="crm_webhook", ok=delivered)
    log.info("call %s saved: %s", record.call_id, mask_phone(record.summary))
