"""Run scripted calls against the agent in text mode and check what they left behind.

Offline, the model is the ScriptedLLM and each scenario's script; nothing leaves the machine.
Live, the model is the real one, and the caller is either the scenario's fixed lines or a
second model playing the caller from the scenario's goal. Either way a scenario passes only if
the calendar and the call record end up as expected; the wording is never checked.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
import tomllib
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from livekit.agents import AgentSession, llm
from livekit.agents.testing import fake_job_context

from receptionist.appointment_calendar import AppointmentCalendar
from receptionist.call_record import CallRecordStore
from receptionist.call_setup import finish_call, open_call
from receptionist.clinic_profile import DEFAULT_CLINIC
from receptionist.fault_switch import FaultSwitch
from receptionist.receptionist_prompt import build_instructions
from receptionist.scripted_llm import ScriptedLLM, ScriptStep
from receptionist.session_events import attach_session_logging
from receptionist.settings import Settings
from receptionist.turn_log import read_call
from receptionist.voice_agent import Receptionist

SCENARIO_NOW = dt.datetime(2027, 1, 4, 9, 0, tzinfo=dt.timezone(dt.timedelta(hours=-5)))
DEFAULT_SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios" / "front-desk-calls.toml"
MAX_CALLER_TURNS = 10

# Given the transcript so far, return the caller's next line, or None when the caller is done.
CallerTurn = Callable[[list[tuple[str, str]]], Awaitable[str | None]]


@dataclass
class Scenario:
    name: str
    goal: str
    caller: list[str]
    expect: dict[str, Any]
    script: list[ScriptStep]
    booked_before: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ScenarioResult:
    name: str
    call_id: str
    passed: bool
    failures: list[str]
    turns: int
    tool_errors: int
    seconds: float
    outcome: str
    transcript: list[tuple[str, str]]


def load_scenarios(path: Path = DEFAULT_SCENARIOS) -> list[Scenario]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    scenarios = []
    for item in raw["scenario"]:
        steps = [ScriptStep(say=s.get("say", ""), calls=[(c["tool"], c["args"]) for c in s.get("calls", [])])
                 for s in item.get("script", [])]
        scenarios.append(Scenario(item["name"], item["goal"], item["caller"], item["expect"], steps,
                                  item.get("booked_before", [])))
    return scenarios


def scenario_settings(data_dir: Path, faults: FaultSwitch | None = None, webhook_url: str | None = None) -> Settings:
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(data_dir=data_dir, clinic_file=DEFAULT_CLINIC, stt_model="", tts_model="",
                    llm_model="", fallback_llm_model=None, transfer_to=None, webhook_url=webhook_url, webhook_token=None,
                    faults=faults or FaultSwitch())


def _local(calendar: AppointmentCalendar, text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text).replace(tzinfo=calendar.clinic.timezone)


def _seed(calendar: AppointmentCalendar, bookings: list[dict[str, str]]) -> None:
    for booking in bookings:
        calendar.book(booking["service"], _local(calendar, booking["start"]), booking["name"], booking["phone"],
                      SCENARIO_NOW - dt.timedelta(days=7))


def check(scenario: Scenario, calendar: AppointmentCalendar, saved: dict[str, Any] | None,
          events: list[dict[str, Any]]) -> list[str]:
    """What the call left behind: the saved call record, the calendar, and how each tool ended."""
    expect, failures = scenario.expect, []
    if saved is None:
        return ["no call record was saved"]
    outcome, intents = saved["outcome"], saved["intents"]
    if "outcome" in expect and outcome != expect["outcome"]:
        failures.append(f"outcome {outcome!r}, expected {expect['outcome']!r}")
    missing = [i for i in expect.get("intents", []) if i not in intents]
    if missing:
        failures.append(f"intents {intents} lack {missing}")
    booked = {(a.service, a.starts_at.replace(tzinfo=None).isoformat(timespec="minutes"), a.phone)
              for a in calendar.all_booked()}
    if "bookings" in expect:
        wanted = {(b["service"], b["start"], b["phone"]) for b in expect["bookings"]}
        if booked != wanted:
            failures.append(f"calendar holds {sorted(booked)}, expected {sorted(wanted)}")
    for start in expect.get("absent", []):
        if any(when == start for _, when, _ in booked):
            failures.append(f"a booking at {start} should not exist")
    crashed = [e.get("tool") for e in events if e["kind"] == "error" and e.get("tool")]
    if crashed:
        failures.append(f"tools crashed instead of refusing: {crashed}")
    # A tool that must refuse in this call: if the model called it, every call was a refusal.
    for tool in expect.get("refused_if_called", []):
        results = [e for e in events if e["kind"] == "tool_result" and e.get("tool") == tool]
        if any(e.get("ok") or "refused" not in e for e in results):
            failures.append(f"{tool} should only have refused, got {[e.get('result') or e.get('refused') for e in results]}")
    return failures


async def run_scenario(scenario: Scenario, data_dir: Path, model: llm.LLM | None = None,
                       caller_turn: CallerTurn | None = None, faults: FaultSwitch | None = None,
                       webhook_url: str | None = None, turn_pause: float = 0.0) -> ScenarioResult:
    """Run one call. With no model, play the scenario's script offline."""
    settings = scenario_settings(data_dir, faults, webhook_url)
    call_id = f"scenario-{scenario.name.replace(' ', '-')}-{uuid.uuid4().hex[:6]}"
    services = open_call(settings, call_id, None, clock=lambda: SCENARIO_NOW)
    _seed(services.tools.calendar, scenario.booked_before)
    agent_llm = model or ScriptedLLM(scenario.script)
    transcript: list[tuple[str, str]] = []
    started = time.monotonic()
    with fake_job_context():
        async with AgentSession(llm=agent_llm, max_tool_steps=4) as session:
            attach_session_logging(session, services.turn_log, services.tools.record)
            await session.start(Receptionist(services, build_instructions(services.tools.clinic, SCENARIO_NOW)))
            lines = iter(scenario.caller)
            for _ in range(MAX_CALLER_TURNS):
                line = await caller_turn(transcript) if caller_turn else next(lines, None)
                if line is None:
                    break
                transcript.append(("caller", line))
                result = await session.run(user_input=line)
                said = " ".join(e.item.text_content or "" for e in result.events
                                if e.type == "message" and e.item.role == "assistant")
                transcript.append(("agent", said.strip()))
                if turn_pause:  # keeps a free-tier model under its requests-per-minute limit
                    await asyncio.sleep(turn_pause)
    await finish_call(settings, services, clock=lambda: SCENARIO_NOW)
    record = services.tools.record
    saved = CallRecordStore(settings.calls_db).load(call_id)  # check what was persisted, not the object in memory
    failures = check(scenario, services.tools.calendar, saved, read_call(settings.turn_log, call_id))
    if isinstance(agent_llm, ScriptedLLM) and agent_llm.position != len(agent_llm.steps):
        failures.append(f"script used {agent_llm.position} of {len(agent_llm.steps)} steps")
    return ScenarioResult(scenario.name, call_id, not failures, failures, record.turns, record.tool_errors,
                          round(time.monotonic() - started, 2), record.outcome, transcript)
