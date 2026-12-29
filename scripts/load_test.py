"""Many calls at once against one worker process and one calendar, in text mode.

The stand-in model waits --think seconds per reply, like a real model's first token, so calls
overlap the way they do on a live line. Two runs per level:
- spread: every caller books a different slot, which measures tool latency as calls pile up;
- contention: every caller asks for the same slot, which must end in exactly one booking.
Speech-to-text, text-to-speech and the phone line are not part of this test.

    uv run python scripts/load_test.py --levels 1 5 10 25 50 --out results/load-test.json
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sys
import tempfile
import time
from pathlib import Path

from livekit.agents import AgentSession
from livekit.agents.testing import fake_job_context

from receptionist.appointment_calendar import AppointmentCalendar
from receptionist.call_setup import finish_call, open_call
from receptionist.call_timeline import percentile
from receptionist.clinic_profile import load_clinic
from receptionist.scenario_runner import SCENARIO_NOW, scenario_settings
from receptionist.scripted_llm import ScriptedLLM, ScriptStep
from receptionist.settings import Settings
from receptionist.voice_agent import Receptionist


def distinct_slots(settings: Settings, count: int) -> list[tuple[str, str]]:
    """The first free consultation slots from the clinic's real hours, one per caller."""
    calendar = AppointmentCalendar(load_clinic(settings.clinic_file), settings.calendar_db)
    found = calendar.next_free_slots("consultation", SCENARIO_NOW.date(), SCENARIO_NOW, limit=count)
    if len(found) < count:
        raise SystemExit(f"only {len(found)} free slots in the booking horizon for {count} callers")
    return [(s.date().isoformat(), f"{s:%H:%M}") for s in found]


async def one_call(settings: Settings, caller: int, slot: tuple[str, str], think: float) -> dict[str, object]:
    date, clock = slot
    booking = {"service": "consultation", "date": date, "time": clock, "patient_name": f"Caller {caller}",
               "phone": f"55501{caller:05d}"}
    script = [ScriptStep(calls=[("check_availability", {"service": "consultation", "date": date})]),
              ScriptStep(say="That time is free. Shall I book it?"),
              ScriptStep(calls=[("book_appointment", booking)]),
              ScriptStep(say="All set.")]
    services = open_call(settings, f"load-{caller}", None, clock=lambda: SCENARIO_NOW)
    model = ScriptedLLM(script, think_seconds=think)
    started = time.monotonic()
    async with AgentSession(llm=model, max_tool_steps=4) as session:
        await session.start(Receptionist(services, instructions="load test"))
        await session.run(user_input=f"A consultation on {date} at {clock}, please.")
        await session.run(user_input="Yes.")
    await finish_call(settings, services, clock=lambda: SCENARIO_NOW)
    return {"seconds": time.monotonic() - started, "booked": services.tools.record.outcome == "booked",
            "tool_errors": services.tools.record.tool_errors}


def tool_ms(log_path: Path, tool: str) -> list[float]:
    values = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["kind"] == "tool_result" and event.get("tool") == tool and "ms" in event:
            values.append(float(event["ms"]))
    return values


async def run_level(callers: int, contention: bool, think: float) -> dict[str, object]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data_dir:
        settings = scenario_settings(Path(data_dir))
        slots = [("2027-01-05", "10:00")] * callers if contention else distinct_slots(settings, callers)
        started = time.monotonic()
        with fake_job_context():
            calls = await asyncio.gather(*(one_call(settings, i, slots[i], think) for i in range(callers)),
                                         return_exceptions=True)
        wall = time.monotonic() - started
        crashed = [c for c in calls if isinstance(c, BaseException)]
        done = [c for c in calls if isinstance(c, dict)]
        booking_ms = tool_ms(settings.turn_log, "book_appointment")
        booked = AppointmentCalendar(load_clinic(settings.clinic_file), settings.calendar_db).all_booked()
    starts = [a.starts_at for a in booked]
    return {
        "callers": callers, "mode": "contention" if contention else "spread", "wall_seconds": round(wall, 2),
        "crashed_calls": len(crashed), "errors": sorted({f"{type(c).__name__}: {c}" for c in crashed})[:3],
        "calls_booked": sum(bool(c["booked"]) for c in done), "appointments_in_calendar": len(booked),
        "double_bookings": len(starts) - len(set(starts)),
        "call_seconds_p50": round(percentile([float(c["seconds"]) for c in done], 0.5), 2) if done else None,
        "call_seconds_p95": round(percentile([float(c["seconds"]) for c in done], 0.95), 2) if done else None,
        "book_tool_ms_p50": round(percentile(booking_ms, 0.5)) if booking_ms else None,
        "book_tool_ms_p95": round(percentile(booking_ms, 0.95)) if booking_ms else None,
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 5, 10, 25, 50])
    parser.add_argument("--think", type=float, default=0.6, help="stand-in model seconds per reply")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = []
    for callers in args.levels:
        for contention in (False, True):
            row = await run_level(callers, contention, args.think)
            rows.append(row)
            print(json.dumps(row))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {"generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "think_seconds": args.think,
                  "machine": "development PC (Windows 11), one worker process, text mode", "levels": rows}
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    def expected(row: dict[str, object]) -> int:
        return 1 if row["mode"] == "contention" else int(row["callers"])  # type: ignore[call-overload]

    # The calls that heard "booked" and the rows in the calendar must both match the expected count.
    broken = [r for r in rows if r["crashed_calls"] or r["double_bookings"]
              or r["calls_booked"] != expected(r) or r["appointments_in_calendar"] != expected(r)]
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
