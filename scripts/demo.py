"""Offline demo: no key, no phone, no network. About 15 seconds.

1. Runs the 12 scripted front-desk calls against the real agent, tools and calendar.
2. Prints one call as a timeline from the turn log.
3. Plants two faults and prints how each looks in the log:
   - the calendar stalls (the tool times out, nothing is booked, the agent takes a message);
   - the CRM webhook is down (the call record is still saved; three attempts are logged).

    uv run python scripts/demo.py
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path

from receptionist.call_record import CallRecordStore
from receptionist.call_timeline import timeline
from receptionist.fault_switch import FaultSwitch
from receptionist.scenario_runner import Scenario, load_scenarios, run_scenario
from receptionist.scripted_llm import ScriptStep

DEMO_DIR = Path("data") / "demo"

# The stand-in model plays a receptionist that handles the stall honestly: it says nothing was
# booked and takes a message. The check is that the calendar stays empty and a message is saved.
STALLED_CALENDAR = Scenario(
    name="calendar stalls",
    goal="Book a cleaning; if the system is down, leave a message.",
    caller=["I'd like a cleaning tomorrow morning.", "Okay. Ana Silva, 555 010 1234, please call me to book."],
    expect={"outcome": "message_taken", "bookings": []},
    script=[ScriptStep(calls=[("check_availability", {"service": "checkup", "date": "2027-01-05"})]),
            ScriptStep(say="Sorry, our booking system isn't answering and nothing was booked. "
                           "Can I take a message so the front desk calls you back?"),
            ScriptStep(calls=[("take_message", {"caller_name": "Ana Silva", "phone": "5550101234",
                                                "message": "Wants a cleaning tomorrow morning; booking system was down."})]),
            ScriptStep(say="Done. They'll call you back on the next working day.")],
)


async def main() -> int:
    shutil.rmtree(DEMO_DIR, ignore_errors=True)
    scenarios = {s.name: s for s in load_scenarios()}

    print("== 1. Scripted calls (offline stand-in model) ==")
    failed = 0
    for scenario in scenarios.values():
        result = await run_scenario(scenario, DEMO_DIR / "calls" / scenario.name.replace(" ", "-"))
        failed += not result.passed
        print(f"  {'PASS' if result.passed else 'FAIL'}  {scenario.name:<48} outcome={result.outcome}")
    print(f"  {len(scenarios) - failed}/{len(scenarios)} passed")

    print("\n== 2. One call as a timeline ==")
    sample = await run_scenario(scenarios["taken slot gets an alternative"], DEMO_DIR / "timeline")
    for line in timeline(DEMO_DIR / "timeline" / "turns.jsonl", sample.call_id):
        print("  " + line)

    print("\n== 3a. Planted fault: the calendar stalls ==")
    stalled_dir = DEMO_DIR / "fault-tool-timeout"
    stalled = await run_scenario(STALLED_CALENDAR, stalled_dir, faults=FaultSwitch(frozenset({"tool_timeout"})))
    for line in timeline(stalled_dir / "turns.jsonl", stalled.call_id):
        print("  " + line)
    print(f"  -> outcome={stalled.outcome}, tool errors={stalled.tool_errors}, nothing booked: {stalled.passed}")

    print("\n== 3b. Planted fault: the CRM webhook is down ==")
    down_dir = DEMO_DIR / "fault-webhook-down"
    down = await run_scenario(scenarios["insurance question"], down_dir, faults=FaultSwitch(frozenset({"webhook_down"})),
                              webhook_url="https://crm.example.invalid/calls")
    for line in timeline(down_dir / "turns.jsonl", down.call_id)[-3:]:
        print("  " + line)
    saved = CallRecordStore(down_dir / "calls.sqlite").load(down.call_id)
    print(f"  -> the call record is still in SQLite: outcome={saved['outcome'] if saved else None}")

    healthy = failed == 0 and stalled.passed and stalled.tool_errors >= 1 and down.passed and saved is not None
    print("\nDemo " + ("OK" if healthy else "FAILED"))
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
