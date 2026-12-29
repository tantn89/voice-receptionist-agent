from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import httpx

from receptionist.call_record import CallRecord, CallRecordStore
from receptionist.turn_log import TurnLog, mask_phone, read_call
from tests.conftest import NOW


def test_record_round_trips_through_sqlite(tmp_path: Path) -> None:
    store = CallRecordStore(tmp_path / "calls.sqlite")
    record = CallRecord("call-7", NOW, caller_number="***234")
    record.note_intent("book")
    record.set_outcome("booked")
    record.appointment_ids.append(3)
    store.save(record, NOW + dt.timedelta(minutes=2))
    saved = store.load("call-7")
    assert saved is not None and saved["outcome"] == "booked" and saved["appointment_ids"] == [3]


def test_webhook_is_retried_then_gives_up_without_raising(tmp_path: Path) -> None:
    answers = iter([503, 500, 200])
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(next(answers))

    store = CallRecordStore(tmp_path / "calls.sqlite", "https://crm.example/hook", "token")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert store.post_webhook(CallRecord("call-8", NOW), attempts=3, client=client)
    assert seen == ["Bearer token"] * 3
    failing = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    assert not store.post_webhook(CallRecord("call-9", NOW), attempts=2, client=failing)


def test_phone_numbers_are_masked_but_dates_are_not() -> None:
    assert mask_phone("call me on +1 (555) 010-1234 please") == "call me on ***234 please"
    assert mask_phone("book 2027-01-05 at 10:00") == "book 2027-01-05 at 10:00"
    assert mask_phone("local 555-0101") == "local ***101"
    assert mask_phone("2027-01-05 555 010 1234") == "2027-01-05 ***234"
    assert mask_phone("at 2027-01-05T10:00:00-05:00") == "at 2027-01-05T10:00:00-05:00"
    assert mask_phone("that's 5, 5, 5, 0, 1, 0, 1, 2, 3, 4, right?") == "that's ***234, right?"
    assert mask_phone("555, 010, 1234") == "***234"
    assert mask_phone("The phone number is five five five zero one zero one two three four.") == "The phone number is ***234."
    assert mask_phone("I need one or two appointments") == "I need one or two appointments"


def test_tool_arguments_are_masked_in_the_log(tmp_path: Path) -> None:
    path = tmp_path / "turns.jsonl"
    log = TurnLog(path, "c")
    log.event("tool_call", tool="book_appointment", args={"phone": "5550103333", "date": "2027-01-05", "time": "10:00"})
    log.event("tool_call", tool="take_message", args={"phone": "555 0101", "message": "call me on 555 010 9999"})
    text = path.read_text(encoding="utf-8")
    assert re.search(r"\d{7,}", re.sub(r"\d{4}-\d{2}-\d{2}", "", text)) is None
    event = read_call(path, "c")[0]
    assert event["args"] == {"phone": "***333", "date": "2027-01-05", "time": "10:00"}


def test_turn_log_reads_back_one_call_in_order(tmp_path: Path) -> None:
    path = tmp_path / "turns.jsonl"
    first, second = TurnLog(path, "a"), TurnLog(path, "b")
    first.event("call_start", caller="+15550101234")
    second.event("call_start")
    first.event("user_speech", text="I want a cleaning")
    events = read_call(path, "a")
    assert [e["kind"] for e in events] == ["call_start", "user_speech"]
    assert events[0]["caller"] == "***234"
